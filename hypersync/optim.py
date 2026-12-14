"""Hybrid Muon + AdamW optimizer and EMA Clean Teacher for HyperSync-420M.

Parameter routing (per DeepResearch #10):
  - Pretrained backbone layers (AuT unfrozen layers + Qwen3 text 2 layers): AdamW lr=8e-5
  - Newly initialized 2D linear projection matrices (fusion / metric heads): RMS-scaled Muon lr=0.012
  - Newly initialized ConvNeXt kernels, subband frontend, norms, biases, heads: AdamW lr=5e-4
"""
from __future__ import annotations

import copy
import math
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization in BF16 (Moonlight RMS-matched scaling)."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    # Moonlight RMS-matched scale factor: 0.2 * sqrt(max(A, B))
    rms_scale = 0.2 * math.sqrt(max(G.shape[0], G.shape[1]))
    return (X.float() * rms_scale).to(G.dtype)


class HybridMuonAdamW(torch.optim.Optimizer):
    """Single optimizer cleanly stepping Muon 2D matrices and AdamW parameter groups together."""

    def __init__(self, param_groups: List[dict]):
        defaults = dict(
            lr=3e-4,
            betas=(0.9, 0.98),
            eps=1e-8,
            weight_decay=0.01,
            momentum=0.95,
            ns_steps=5,
            use_muon=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            use_muon = group.get("use_muon", False)

            if use_muon:
                mom = group["momentum"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    # Nesterov lookahead
                    g_nest = g.add(buf, alpha=mom)
                    update = zeropower_via_newtonschulz5(g_nest, steps=ns_steps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    t = state["step"]
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m.to(p.dtype), denom.to(p.dtype), value=-step_size)

        return loss


def build_hypersync_optimizer(
    model: nn.Module,
    lr_pretrained: float = 8e-5,
    lr_new_adamw: float = 5e-4,
    lr_muon: float = 0.008,
    weight_decay: float = 0.01,
    v3_layerwise: bool = False,
    lr_aut_mid: float | None = None,
) -> HybridMuonAdamW:
    """Build Hybrid Muon + AdamW optimizer.
    In v3 (`v3_layerwise=True`), applies differential LRs across AuT depths to prevent
    catastrophic forgetting of pretrained European/Asian acoustic manifolds:
      - AuT layers 6..17: lr_aut_mid (default 0.35 * lr_pretrained)
      - AuT layers 18..23 + Qwen3 text layers: lr_pretrained
      - New v3 2D linear projections (global_xattn, fusion, metric heads): Muon lr_muon
      - ConvNeXt, stereo frontend, norms, biases, heads: AdamW lr_new_adamw
    """
    aut_mid_decay, aut_mid_nodecay = [], []
    pretrained_decay, pretrained_nodecay = [], []
    muon_2d = []
    new_decay, new_nodecay = [], []

    eff_mid_lr = float(lr_aut_mid) if lr_aut_mid is not None else (lr_pretrained * 0.35)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_aut_mid = False
        if v3_layerwise and name.startswith("aut_encoder.layers."):
            try:
                lyr_idx = int(name.split(".")[2])
                if lyr_idx < 18:
                    is_aut_mid = True
            except Exception:
                pass
        is_pretrained = name.startswith("aut_encoder.") or (
            name.startswith("text_encoder.") and (".layers." in name or ".norm." in name or "embed_tokens" in name)
        )
        is_no_decay = (
            (p.ndim <= 1)
            or name.endswith(".bias")
            or ("norm" in name.lower())
            or ("logit_scale" in name)
            or ("gate_" in name)
            or ("_gate" in name)
            or ("crf_trans" in name)
        )

        if is_aut_mid:
            (aut_mid_nodecay if is_no_decay else aut_mid_decay).append(p)
        elif is_pretrained:
            (pretrained_nodecay if is_no_decay else pretrained_decay).append(p)
        elif (
            p.ndim == 2
            and any(
                k in name
                for k in (
                    "fusion.",
                    "audio_proj_",
                    "text_proj_",
                    "branch1_proj",
                    "sub_proj",
                    "global_xattn_80ms.",
                )
            )
            and not any(z in name for z in ("film_100ms", "text_refine_out", "vocal_80_head"))
            and min(p.shape) >= 64
        ):
            muon_2d.append(p)
        else:
            (new_nodecay if is_no_decay else new_decay).append(p)

    groups = []
    if aut_mid_decay:
        groups.append({"params": aut_mid_decay, "lr": eff_mid_lr, "weight_decay": weight_decay, "use_muon": False})
    if aut_mid_nodecay:
        groups.append({"params": aut_mid_nodecay, "lr": eff_mid_lr, "weight_decay": 0.0, "use_muon": False})
    if pretrained_decay:
        groups.append({"params": pretrained_decay, "lr": lr_pretrained, "weight_decay": weight_decay, "use_muon": False})
    if pretrained_nodecay:
        groups.append({"params": pretrained_nodecay, "lr": lr_pretrained, "weight_decay": 0.0, "use_muon": False})
    if muon_2d:
        groups.append({"params": muon_2d, "lr": lr_muon, "weight_decay": weight_decay, "use_muon": True, "momentum": 0.95})
    if new_decay:
        groups.append({"params": new_decay, "lr": lr_new_adamw, "weight_decay": weight_decay, "use_muon": False})
    if new_nodecay:
        groups.append({"params": new_nodecay, "lr": lr_new_adamw, "weight_decay": 0.0, "use_muon": False})

    return HybridMuonAdamW(groups)


class L2SPAnchorRegularizer:
    """L2-SP regularization anchoring mid-depth AuT layers (6..17) to v2/pretrained initialization
    so extended training on synthetic mixes never causes catastrophic forgetting of European/Asian singing.
    """

    def __init__(self, model: nn.Module, lambda_sp: float = 1e-3, max_aut_layer: int = 18):
        self.lambda_sp = float(lambda_sp)
        self.anchors = {}
        if self.lambda_sp > 0.0:
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if name.startswith("aut_encoder.layers."):
                    try:
                        idx = int(name.split(".")[2])
                        if idx < max_aut_layer:
                            self.anchors[name] = p.detach().clone().float()
                    except Exception:
                        pass

    def penalty(self, model: nn.Module) -> torch.Tensor:
        if not self.anchors or self.lambda_sp <= 0.0:
            return torch.tensor(0.0, device=next(model.parameters()).device)
        acc = torch.tensor(0.0, device=next(model.parameters()).device, dtype=torch.float32)
        n_el = 0
        for name, p in model.named_parameters():
            if name in self.anchors:
                diff = p.float() - self.anchors[name].to(p.device)
                acc = acc + (diff * diff).sum()
                n_el += diff.numel()
        if n_el == 0:
            return acc
        # Scale by total elements to keep penalty magnitude independent of parameter count
        return (0.5 * self.lambda_sp) * (acc / float(n_el)) * 1e4


class EMACleanTeacher:
    """EMA snapshot of audio encoder (or full trainable model in v3) for Clean-to-Mix distillation
    and smooth Model-Soup weight evaluation.
    """

    def __init__(self, model: nn.Module, decay: float = 0.995, full_model: bool = False):
        self.decay = decay
        self.full_model = full_model
        prefixes = ("subband_frontend.", "acoustic_10ms.", "fusion.", "aut_encoder.")
        self.shadow = {
            name: p.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad and (full_model or name.startswith(prefixes))
        }

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

    def swap(self, model: nn.Module):
        """Context manager to temporarily evaluate model with EMA weights (zero extra VRAM)."""
        shadow = self.shadow

        class _SwapCtx:
            def __enter__(self_ctx):
                self_ctx.backup = {}
                for name, p in model.named_parameters():
                    if name in shadow:
                        self_ctx.backup[name] = p.data
                        p.data = shadow[name].to(dtype=p.dtype, device=p.device)

            def __exit__(self_ctx, exc_type, exc_val, exc_tb):
                for name, p in model.named_parameters():
                    if name in self_ctx.backup:
                        p.data = self_ctx.backup[name]

        return _SwapCtx()
