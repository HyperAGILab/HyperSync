"""HyperSync-420M complete end-to-end architecture.

Combines:
  - SubbandVocalMaskFrontend (~12M): 24kHz soft vocal magnitude mask + p_vocal
  - Pretrained AuT-1.7B audio_tower (316.4M, 13Hz exact -> 100Hz zero-drift interpolation)
  - Acoustic10msBranch (~22M): 24kHz 10ms ConvNeXt-UNet boundary branch
  - Cross-scale Gated Residual Fusion (~18M)
  - MultilingualLyricsEncoder (frozen pruned Qwen3 emb + 2 layers + Unicode/Jamo residual)
  - Three-state alignment heads (Onset / Sustain / Offset), boundary heads (b_on / b_off),
    sub-frame offset regression heads (Δ_on / Δ_off in [-0.5, +0.5] frames = [-5, +5] ms),
    vocal-garbage score head s_vg(t), and training-only auxiliary CTC head.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from safetensors.torch import load_file

from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRAudioEncoderConfig
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRAudioEncoder

from .audio_frontend import Acoustic10msBranch, RotaryEmbedding1D, SubbandVocalMaskFrontend, apply_rope_1d
from .text_encoder import MultilingualLyricsEncoder


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class GlobalRoPEBiBlock(nn.Module):
    """Full-song 80ms (~13Hz) bidirectional Transformer block with 1D RoPE."""

    def __init__(self, dim: int = 640, num_heads: int = 10, ff_dim: int = 1792, gate_init: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.rope = RotaryEmbedding1D(self.head_dim, base=10000.0)
        self.gate_sa = nn.Parameter(torch.full((1,), gate_init))

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, ff_dim)
        self.gate_ff = nn.Parameter(torch.full((1,), gate_init))
        # Inference-time zero-param length extrapolation controls (YaRN + Clamped LogN)
        self.enable_yarn: bool = False
        self.yarn_base_len: int = 1875
        self.yarn_alpha: float = 1.0
        self.yarn_beta: float = 32.0
        self.enable_logn: bool = True
        self.logn_ref_len: int = 1500
        self.logn_min_len: int = 375

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D], mask: [B, T] bool."""
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = self.rope(
            T,
            x.device,
            q.dtype,
            yarn_base_len=(self.yarn_base_len if self.enable_yarn else None),
            yarn_alpha=self.yarn_alpha,
            yarn_beta=self.yarn_beta,
        )
        q = apply_rope_1d(q, cos[None, None, :, :], sin[None, None, :, :])
        k = apply_rope_1d(k, cos[None, None, :, :], sin[None, None, :, :])

        # Safe boolean/additive attention mask (ensure at least key 0 is valid if row empty)
        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        attn_bias = torch.zeros((B, 1, 1, T), device=x.device, dtype=q.dtype)
        attn_bias.masked_fill_(~safe_mask[:, None, None, :], -1e4)

        attn_scale = 1.0 / math.sqrt(self.head_dim)
        if self.enable_yarn and T > self.yarn_base_len:
            m_yarn = 1.0 + 0.1 * math.log(float(T) / float(self.yarn_base_len))
            attn_scale *= (m_yarn * m_yarn)
        if self.enable_logn and T > self.logn_ref_len:
            kappa = math.log(float(max(T, self.logn_min_len))) / math.log(float(self.logn_ref_len))
            attn_scale *= max(1.0, kappa)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=attn_scale)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + torch.tanh(self.gate_sa) * self.out_proj(y)
        x = x + torch.tanh(self.gate_ff) * self.ffn(self.norm2(x))
        return x * mask.unsqueeze(-1).to(x.dtype)


class BidirectionalCrossAttnBlock(nn.Module):
    """Bidirectional gated Audio <-> Text Cross-Attention at 80ms bottleneck.
    1. Audio queries Text (audio listens with lyrical expectation)
    2. Text queries Audio (lyrics adapt to vocal delivery; weighted by log p_vocal so interludes don't pollute text)
    In v4 (`use_rpb=True`), injects zero-init Vocal-Progress Relative Bias (RPB) that naturally separates
    repeated choruses regardless of intro/interlude length with strict 0 length extrapolation degradation!
    """

    def __init__(self, dim: int = 640, num_heads: int = 10, ff_dim: int = 1792, gate_init: float = 0.1, use_rpb: bool = False):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_rpb = bool(use_rpb)

        # Audio -> Text cross-attention
        self.a_norm_q = RMSNorm(dim)
        self.u_norm_kv = RMSNorm(dim)
        self.a2u_q = nn.Linear(dim, dim, bias=False)
        self.a2u_kv = nn.Linear(dim, dim * 2, bias=False)
        self.a2u_out = nn.Linear(dim, dim, bias=False)
        self.gate_a2u = nn.Parameter(torch.full((1,), gate_init))
        self.a_ff_norm = RMSNorm(dim)
        self.a_ff = SwiGLUFFN(dim, ff_dim)
        self.gate_a_ff = nn.Parameter(torch.full((1,), gate_init))

        # Text -> Audio cross-attention
        self.u_norm_q = RMSNorm(dim)
        self.a_norm_kv = RMSNorm(dim)
        self.u2a_q = nn.Linear(dim, dim, bias=False)
        self.u2a_kv = nn.Linear(dim, dim * 2, bias=False)
        self.u2a_out = nn.Linear(dim, dim, bias=False)
        self.gate_u2a = nn.Parameter(torch.full((1,), gate_init))
        self.u_ff_norm = RMSNorm(dim)
        self.u_ff = SwiGLUFFN(dim, ff_dim)
        self.gate_u_ff = nn.Parameter(torch.full((1,), gate_init))

        self.enable_logn: bool = True
        self.logn_ref_audio: int = 1500
        self.logn_ref_text: int = 320

        # v4 zero-init Vocal-Progress RPB (Step-0 exact 0 -> 100% lossless hot-start from v3!)
        if self.use_rpb:
            self.rpb_gate_a2u = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
            self.rpb_gate_u2a = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
            sigmas = [0.08 * (1.31 ** h) for h in range(num_heads)]
            self.register_buffer("rpb_sigma", torch.tensor(sigmas, dtype=torch.float32), persistent=False)
        else:
            self.rpb_gate_a2u = None
            self.rpb_gate_u2a = None

    def _cross_attn(
        self,
        q_in: torch.Tensor,    # [B, Lq, D]
        kv_in: torch.Tensor,   # [B, Lk, D]
        q_proj: nn.Linear,
        kv_proj: nn.Linear,
        out_proj: nn.Linear,
        attn_bias: torch.Tensor,  # [B, 1 or H, 1 or Lq, Lk]
        logn_ref: int | None = None,
    ) -> torch.Tensor:
        B, Lq, D = q_in.shape
        Lk = kv_in.shape[1]
        q = q_proj(q_in).view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        kv = kv_proj(kv_in).view(B, Lk, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_scale = 1.0 / math.sqrt(self.head_dim)
        if self.enable_logn and logn_ref is not None and Lk > logn_ref:
            attn_scale *= max(1.0, math.log(float(Lk)) / math.log(float(logn_ref)))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=attn_scale)
        y = y.transpose(1, 2).contiguous().view(B, Lq, D)
        return out_proj(y)

    def forward(
        self,
        a: torch.Tensor,           # [B, Ta, D]
        u: torch.Tensor,           # [B, N, D]
        a_mask: torch.Tensor,      # [B, Ta] bool
        u_mask: torch.Tensor,      # [B, N] bool
        log_pvocal_80: torch.Tensor,  # [B, Ta] float in [-9.2, 0]
        rho_a: Optional[torch.Tensor] = None,  # [B, Ta] cumulative vocal progress in [0, 1]
        rho_u: Optional[torch.Tensor] = None,  # [B, N]  normalized text progress in [0, 1]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Ta, _ = a.shape
        N = u.shape[1]
        dtype = a.dtype

        # Precompute normalized vocal-text progress difference [B, 1, Ta, N] if RPB enabled
        diff_au = None
        if self.use_rpb and rho_a is not None and rho_u is not None:
            diff_au = torch.abs(rho_a.float().unsqueeze(2) - rho_u.float().unsqueeze(1)).unsqueeze(1)  # [B, 1, Ta, N]

        # Audio queries Text
        u_safe = u_mask.clone()
        u_empty = ~u_safe.any(dim=1)
        if u_empty.any():
            u_safe[u_empty, 0] = True
        u_bias = torch.zeros((B, 1, 1, N), device=a.device, dtype=dtype)
        u_bias.masked_fill_(~u_safe[:, None, None, :], -1e4)
        if diff_au is not None and self.rpb_gate_a2u is not None:
            w_a2u = (2.2 * torch.tanh(self.rpb_gate_a2u.float())).view(1, self.num_heads, 1, 1)
            sig = self.rpb_sigma.to(a.device).view(1, self.num_heads, 1, 1)
            rpb_a2u = (-w_a2u * (diff_au / sig).clamp(max=4.0)).to(dtype)
            u_bias = u_bias + rpb_a2u  # [B, H, Ta, N]

        a_upd = self._cross_attn(
            self.a_norm_q(a), self.u_norm_kv(u), self.a2u_q, self.a2u_kv, self.a2u_out, u_bias,
            logn_ref=self.logn_ref_text,
        )
        a = a + torch.tanh(self.gate_a2u) * a_upd
        a = a + torch.tanh(self.gate_a_ff) * self.a_ff(self.a_ff_norm(a))
        a = a * a_mask.unsqueeze(-1).to(dtype)

        # Text queries Audio (with log p_vocal weighting to suppress instrumental interludes!)
        a_safe = a_mask.clone()
        a_empty = ~a_safe.any(dim=1)
        if a_empty.any():
            a_safe[a_empty, 0] = True
        a_bias = log_pvocal_80.clamp(min=-9.2, max=0.0).to(dtype)[:, None, None, :]
        a_bias = a_bias.masked_fill(~a_safe[:, None, None, :], -1e4)
        if diff_au is not None and self.rpb_gate_u2a is not None:
            w_u2a = (2.2 * torch.tanh(self.rpb_gate_u2a.float())).view(1, self.num_heads, 1, 1)
            sig = self.rpb_sigma.to(a.device).view(1, self.num_heads, 1, 1)
            rpb_u2a = (-w_u2a * (diff_au.transpose(2, 3) / sig).clamp(max=4.0)).to(dtype)
            a_bias = a_bias + rpb_u2a  # [B, H, N, Ta]

        u_upd = self._cross_attn(
            self.u_norm_q(u), self.a_norm_kv(a), self.u2a_q, self.u2a_kv, self.u2a_out, a_bias,
            logn_ref=self.logn_ref_audio,
        )
        u = u + torch.tanh(self.gate_u2a) * u_upd
        u = u + torch.tanh(self.gate_u_ff) * self.u_ff(self.u_ff_norm(u))
        u = u * u_mask.unsqueeze(-1).to(dtype)
        return a, u


class GlobalRoPECrossAttn80ms(nn.Module):
    """v3/v4 80ms (~13Hz) Song-Wide Global Context + Bidirectional Audio<->Text Cross-Attention
    + Zero-Init Top-Down FiLM & Text Refinement (~30M active params, <7ms on RTX 4080S!).
    """

    def __init__(
        self,
        d_aut: int = 1024,
        d_model: int = 512,
        d_ctx: int = 640,
        num_heads: int = 10,
        ff_dim: int = 1792,
        n_global_layers: int = 2,
        n_xattn_layers: int = 3,
        use_rpb: bool = False,
        enable_yarn: bool = False,
    ):
        super().__init__()
        self.d_ctx = d_ctx
        self.use_rpb = bool(use_rpb)
        self.aut_to_ctx = nn.Sequential(nn.Linear(d_aut, d_ctx), RMSNorm(d_ctx))
        self.text_to_ctx = nn.Sequential(nn.Linear(d_model, d_ctx), RMSNorm(d_ctx))

        self.global_layers = nn.ModuleList(
            [GlobalRoPEBiBlock(d_ctx, num_heads, ff_dim, gate_init=0.1) for _ in range(n_global_layers)]
        )
        for blk in self.global_layers:
            blk.enable_yarn = bool(enable_yarn)
        self.xattn_layers = nn.ModuleList(
            [BidirectionalCrossAttnBlock(d_ctx, num_heads, ff_dim, gate_init=0.1, use_rpb=use_rpb) for _ in range(n_xattn_layers)]
        )

        # Direct 80ms matching & vocal heads (provides immediate Step-0 gradient into Global/Cross-Attn!)
        self.proj_a80 = nn.Linear(d_ctx, d_model, bias=False)
        self.proj_u80 = nn.Linear(d_ctx, d_model, bias=False)
        self.logit_scale_80 = nn.Parameter(torch.tensor(math.log(14.0)))
        self.vocal_80_head = nn.Linear(d_ctx, 1)

        # Strictly ZERO-INIT residual injections back into v2 100Hz & text streams (lossless Step-0 parity!)
        self.film_100ms = nn.Linear(d_ctx, d_model * 2)
        nn.init.zeros_(self.film_100ms.weight)
        nn.init.zeros_(self.film_100ms.bias)

        self.text_refine_out = nn.Linear(d_ctx, d_model)
        nn.init.zeros_(self.text_refine_out.weight)
        nn.init.zeros_(self.text_refine_out.bias)

    def forward(
        self,
        h_aut_80ms: torch.Tensor,          # [B, Ta, 1024]
        aut_lens: torch.Tensor,            # [B]
        front_vocal_logit: torch.Tensor,   # [B, T_10ms]
        audio_lens_10ms: torch.Tensor,     # [B]
        e_u: torch.Tensor,                 # [B, N, 512]
        unit_mask: torch.Tensor,           # [B, N] bool
        target_T_10ms: int,
    ) -> dict:
        B, Ta, _ = h_aut_80ms.shape
        device = h_aut_80ms.device
        a_mask = torch.arange(Ta, device=device).unsqueeze(0) < aut_lens.unsqueeze(1)

        # Pool 10ms frontend p_vocal down to exact per-sample 80ms frames
        with torch.amp.autocast("cuda", enabled=False):
            pv_10 = torch.sigmoid(front_vocal_logit.float())
            pv_80 = torch.zeros((B, Ta), device=device, dtype=torch.float32)
            for b in range(B):
                tL = int(min(audio_lens_10ms[b].item(), pv_10.shape[1]))
                aL = int(aut_lens[b].item())
                if tL > 0 and aL > 0:
                    seg = F.interpolate(pv_10[b : b + 1, :tL].unsqueeze(1), size=aL, mode="linear", align_corners=False)
                    pv_80[b, :aL] = seg.squeeze(0).squeeze(0)
            log_pv_80 = torch.log(pv_80.clamp(min=1e-4))
            # Q2.1 Cumulative Vocal Activity Progress rho_A in [0, 1] (freezes during intros/interludes!)
            rho_a = None
            rho_u = None
            if self.use_rpb:
                pv_masked = pv_80 * a_mask.float()
                cum_pv = torch.cumsum(pv_masked, dim=1)
                tot_pv = cum_pv[:, -1:].clamp(min=1e-4)
                rho_a = (cum_pv / tot_pv).clamp(0.0, 1.0)
                N_u = e_u.shape[1]
                u_lens = unit_mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                u_idx = (torch.arange(N_u, device=device, dtype=torch.float32).unsqueeze(0) + 0.5) / u_lens
                rho_u = u_idx.clamp(0.0, 1.0) * unit_mask.float()

        a = self.aut_to_ctx(h_aut_80ms) * a_mask.unsqueeze(-1).to(h_aut_80ms.dtype)
        u = self.text_to_ctx(e_u) * unit_mask.unsqueeze(-1).to(e_u.dtype)

        for blk in self.global_layers:
            a = blk(a, a_mask)
        for blk in self.xattn_layers:
            a, u = blk(a, u, a_mask, unit_mask, log_pv_80, rho_a=rho_a, rho_u=rho_u)

        # Upsample 80ms context -> exact 100Hz per-sample (zero drift!) for Top-Down FiLM
        a_100 = torch.zeros((B, target_T_10ms, self.d_ctx), device=device, dtype=a.dtype)
        for b in range(B):
            aL = int(aut_lens[b].item())
            tL = int(min(audio_lens_10ms[b].item(), target_T_10ms))
            if aL > 0 and tL > 0:
                seg_up = F.interpolate(
                    a[b, :aL].transpose(0, 1).unsqueeze(0).float(),
                    size=tL,
                    mode="linear",
                    align_corners=False,
                ).squeeze(0).transpose(0, 1).to(a.dtype)
                a_100[b, :tL] = seg_up

        film_gamma, film_beta = self.film_100ms(a_100).chunk(2, dim=-1)
        u_delta = self.text_refine_out(u) * unit_mask.unsqueeze(-1).to(u.dtype)

        with torch.amp.autocast("cuda", enabled=False):
            scale80 = self.logit_scale_80.float().exp().clamp(max=50.0)
            a_p = a.to(self.proj_a80.weight.dtype)
            u_p = u.to(self.proj_u80.weight.dtype)
            a80_n = F.normalize(self.proj_a80(a_p).float(), dim=-1)
            u80_n = F.normalize(self.proj_u80(u_p).float(), dim=-1)
            m_80ms = torch.bmm(a80_n, u80_n.transpose(1, 2)) * scale80
            vocal_80_logit = self.vocal_80_head(a_p).squeeze(-1).float()

        return {
            "film_gamma": film_gamma,
            "film_beta": film_beta,
            "u_delta": u_delta,
            "m_80ms": m_80ms,
            "vocal_80_logit": vocal_80_logit,
            "aut_mask": a_mask,
        }


class WhisperLogMelGPU(nn.Module):
    """Exact GPU replica of WhisperFeatureExtractor (16kHz, 128 Slaney-Mel, 10ms hop)."""

    def __init__(self, sample_rate: int = 16000, n_fft: int = 400, hop_length: int = 160, n_mels: int = 128):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        mel_fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_fft // 2 + 1,
            f_min=0.0,
            f_max=8000.0,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm="slaney",
            mel_scale="slaney",
        )  # [201, 128]
        self.register_buffer("mel_fb", mel_fb, persistent=False)

    def forward(self, wav_16k: torch.Tensor) -> torch.Tensor:
        """wav_16k: [B, Samples] -> [B, 128, T_10ms] matching WhisperFeatureExtractor."""
        with torch.amp.autocast("cuda", enabled=False):
            stft = torch.stft(
                wav_16k.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window.float(),
                center=True,
                return_complex=True,
            )  # [B, 201, T+1]
            magnitudes = stft[..., :-1].abs() ** 2  # [B, 201, T]
            mel = torch.matmul(self.mel_fb.float().T, magnitudes)  # [B, 128, T]
            log_spec = torch.clamp(mel, min=1e-10).log10()
            # Per-sample dynamic range compression (-8.0 dB floor)
            max_val = log_spec.amax(dim=(1, 2), keepdim=True)
            log_spec = torch.maximum(log_spec, max_val - 8.0)
            log_spec = (log_spec + 4.0) / 4.0
        return log_spec


class CrossScaleGatedFusion(nn.Module):
    """Fuses 10ms acoustic features H_10ms with upsampled AuT semantic features H_aut:
       H_out = H_10ms + sigmoid(W_g([H_10ms; H_aut_up])) * W_p(H_aut_up)
    followed by 2 lightweight temporal refinement ConvNeXt blocks.
    """

    def __init__(self, d_10ms: int = 512, d_aut: int = 1024, d_out: int = 512):
        super().__init__()
        self.aut_proj = nn.Linear(d_aut, d_out)
        self.gate_proj = nn.Sequential(
            nn.Linear(d_10ms + d_out, d_out),
            nn.Sigmoid(),
        )
        self.in_norm_10ms = nn.LayerNorm(d_10ms)
        self.in_norm_aut = nn.LayerNorm(d_aut)
        self.in_proj_10ms = nn.Identity() if d_10ms == d_out else nn.Linear(d_10ms, d_out)

        # Refinement temporal blocks with residual mixing (~12M)
        self.refine = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(d_out, d_out, kernel_size=7, padding=3, groups=d_out),
                    nn.GroupNorm(8, d_out),
                    nn.Conv1d(d_out, d_out * 4, kernel_size=1),
                    nn.GELU(),
                    nn.Conv1d(d_out * 4, d_out, kernel_size=1),
                )
                for _ in range(3)
            ]
        )
        self.out_norm = nn.LayerNorm(d_out)

    def forward(
        self,
        h_10ms: torch.Tensor,      # [B, T_10ms, d_10ms]
        h_aut_up: torch.Tensor,    # [B, T_10ms, d_aut]
        frame_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a = self.in_proj_10ms(self.in_norm_10ms(h_10ms))
        s = self.aut_proj(self.in_norm_aut(h_aut_up))
        gate = self.gate_proj(torch.cat([a, s], dim=-1))
        h = a + gate * s
        if frame_mask is not None:
            h = h * frame_mask.unsqueeze(-1).to(h.dtype)

        h_c = h.transpose(1, 2).contiguous()
        for blk in self.refine:
            h_c = h_c + blk(h_c)
            if frame_mask is not None:
                h_c = h_c * frame_mask.unsqueeze(1).to(h_c.dtype)
        out = self.out_norm(h_c.transpose(1, 2))
        if frame_mask is not None:
            out = out * frame_mask.unsqueeze(-1).to(out.dtype)
        return out


class HyperSync420M(nn.Module):
    """End-to-end 10ms polyphonic singing & speech aligner (v2 & v3 architectures)."""

    def __init__(
        self,
        extracted_dir: pathlib.Path,
        d_model: int = 512,
        freeze_aut_layers: int = 6,
        ctc_vocab_size: int = 5500,
        enable_ctc_head: bool = True,
        load_pretrained: bool = True,
        arch_version: str = "v2",
        ipa_vocab_size: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.enable_ctc_head = enable_ctc_head
        self.freeze_aut_layers = freeze_aut_layers
        self.arch_version = str(arch_version).lower()
        self.ipa_vocab_size = int(ipa_vocab_size)
        self._grad_ckpt = False
        self.bypass_global_80ms = False  # Q2.3 Stage-A short-window bypass switch
        is_v3_plus = self.arch_version in ("v3", "v4")
        is_v4 = self.arch_version == "v4"

        audio_cfg_dict = json.loads((extracted_dir / "audio_config.json").read_text(encoding="utf-8"))
        text_cfg_dict = json.loads((extracted_dir / "text_config.json").read_text(encoding="utf-8"))

        # 1. Exact Whisper 16kHz Mel extractor for AuT + resampler 24k -> 16k
        self.resampler_24_to_16 = torchaudio.transforms.Resample(24000, 16000)
        self.whisper_mel = WhisperLogMelGPU(16000, 400, 160, 128)

        # 2. Subband soft vocal mask & p_vocal frontend (v3/v4 enables 5-ch Stereo + Axial TF-RoPE)
        self.subband_frontend = SubbandVocalMaskFrontend(
            sample_rate=24000,
            n_fft=1024,
            hop_length=240,
            n_mels=128,
            band_dim=128,
            gru_hidden=256,
            stereo_aware=is_v3_plus,
            num_tf_rope_layers=2,
        )

        # 3. 316.4M Full 24-layer AuT-1.7B semantic anti-accompaniment backbone
        self.aut_cfg = Qwen3ASRAudioEncoderConfig(**audio_cfg_dict)
        self.aut_encoder = Qwen3ASRAudioEncoder(self.aut_cfg)
        if load_pretrained:
            aut_sd = load_file(str(extracted_dir / "aut_encoder_fp16.safetensors"))
            self.aut_encoder.load_state_dict(aut_sd, strict=True)
        self._freeze_aut_bottom(freeze_aut_layers)

        # 4. 22M 24kHz 10ms ConvNeXt-UNet acoustic boundary branch
        self.acoustic_10ms = Acoustic10msBranch(n_mels=128, out_dim=d_model)

        # 5. Cross-scale gated fusion (10ms + exact-interpolated AuT)
        self.fusion = CrossScaleGatedFusion(d_10ms=d_model, d_aut=int(self.aut_cfg.output_dim), d_out=d_model)

        # 6. Dual-branch zero-dictionary multilingual text encoder
        self.text_encoder = MultilingualLyricsEncoder(
            text_cfg_dict, out_dim=d_model, freeze_embeddings=True
        )
        if load_pretrained:
            self.text_encoder.load_pretrained_qwen3(extracted_dir / "text_backbone_fp16.safetensors")

        # 6b. v3/v4 80ms Global RoPE + 3-Layer Bidirectional Audio<->Text Cross-Attention + Zero-Init FiLM
        if is_v3_plus:
            self.global_xattn_80ms = GlobalRoPECrossAttn80ms(
                d_aut=int(self.aut_cfg.output_dim),
                d_model=d_model,
                d_ctx=640,
                num_heads=10,
                ff_dim=1792,
                n_global_layers=2,
                n_xattn_layers=3,
                use_rpb=is_v4,
                enable_yarn=is_v4,
            )
            # Legacy 2-state 80ms CRF transition priors (enter, exit, legato, hold_nv, hold_unit)
            self.crf_trans = nn.Parameter(torch.tensor([-0.5, -0.5, -0.2, 0.0, 0.0], dtype=torch.float32))
        else:
            self.global_xattn_80ms = None
            self.crf_trans = None

        # 6c. v4 Learnable 3-State Boundary-Coupled CRF Calibration Parameters (shared 1:1 with inference decoder!)
        if is_v4:
            self.crf3_beta_nv_raw = nn.Parameter(torch.tensor(math.log(math.expm1(0.75)), dtype=torch.float32))
            self.crf3_gamma_on_raw = nn.Parameter(torch.tensor(math.log(math.expm1(1.0)), dtype=torch.float32))
            self.crf3_gamma_off_raw = nn.Parameter(torch.tensor(math.log(math.expm1(1.0)), dtype=torch.float32))
            self.crf3_gamma_sus_raw = nn.Parameter(torch.tensor(math.log(math.expm1(0.20)), dtype=torch.float32))
            # 4 row-normalized out-edge groups: [nv->nv, nv->on], [on->sus, on->off], [sus->sus, sus->off], [off->next_on, off->next_nv]
            self.crf3_trans_raw = nn.Parameter(
                torch.tensor([0.5, -0.5, 1.2, -1.2, 1.5, -1.5, 0.3, -0.3], dtype=torch.float32)
            )
        else:
            self.crf3_beta_nv_raw = None
            self.crf3_gamma_on_raw = None
            self.crf3_gamma_off_raw = None
            self.crf3_gamma_sus_raw = None
            self.crf3_trans_raw = None

        # 7. Domain conditioning embedding: 0 = <exact_10ms>, 1 = <noisy_lrc>
        self.domain_emb = nn.Embedding(2, d_model)

        # 8. Three-state (Onset / Sustain / Offset) audio & text metric projections
        self.audio_proj_on = nn.Linear(d_model, d_model, bias=False)
        self.audio_proj_sus = nn.Linear(d_model, d_model, bias=False)
        self.audio_proj_off = nn.Linear(d_model, d_model, bias=False)
        self.text_proj_on = nn.Linear(d_model, d_model, bias=False)
        self.text_proj_sus = nn.Linear(d_model, d_model, bias=False)
        self.text_proj_off = nn.Linear(d_model, d_model, bias=False)
        # Learnable logit scale (1 / tau), initialized to ~14.0 (tau ≈ 0.07)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

        # 9. Frame-level sharp boundary heads (b_on, b_off), refined p_vocal, sub-frame Δt, vocal garbage s_vg
        self.bnd_on_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1))
        self.bnd_off_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1))
        self.subframe_on_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1))
        self.subframe_off_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1))
        self.refined_vocal_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1))
        self.vg_score_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 1))

        # 10. Training-only auxiliary heads (pruned cleanly at release export!)
        self.ctc_head = nn.Linear(d_model, ctc_vocab_size) if enable_ctc_head else None
        self.ipa_head = nn.Linear(d_model, self.ipa_vocab_size) if self.ipa_vocab_size > 0 else None
        self.text_ipa_head = nn.Linear(d_model, self.ipa_vocab_size) if (self.ipa_vocab_size > 0 and is_v4) else None

    def get_crf3_params(self) -> Optional[dict]:
        """Return strictly calibrated FP32 3-State CRF emission & row-normalized transition parameters."""
        if self.crf3_trans_raw is None:
            return None
        beta_nv = F.softplus(self.crf3_beta_nv_raw.float()).clamp(min=0.05, max=6.0)
        gamma_on = F.softplus(self.crf3_gamma_on_raw.float()).clamp(min=0.1, max=3.5)
        gamma_off = F.softplus(self.crf3_gamma_off_raw.float()).clamp(min=0.1, max=3.5)
        gamma_sus = F.softplus(self.crf3_gamma_sus_raw.float()).clamp(min=0.0, max=2.0)
        raw = self.crf3_trans_raw.float().view(4, 2)
        trans_lp = F.log_softmax(raw, dim=-1).view(8)
        return {
            "beta_nv": beta_nv,
            "gamma_on": gamma_on,
            "gamma_off": gamma_off,
            "gamma_sus": gamma_sus,
            "trans_lp": trans_lp,
        }

    def set_inference_extrapolation(
        self,
        overlap_frontend: bool = False,
        enable_yarn: bool = False,
        enable_logn: bool = False,
        yarn_base_len: int = 1875,
        yarn_alpha: float = 1.0,
        yarn_beta: float = 32.0,
        logn_ref_audio: int = 1500,
        logn_ref_text: int = 320,
    ) -> None:
        """Toggle zero-parameter v4 inference extrapolation features (50% overlap frontend, YaRN, LogN)."""
        if self.subband_frontend.tf_rope_blocks is not None:
            for blk in self.subband_frontend.tf_rope_blocks:
                blk.overlap_window = bool(overlap_frontend)
        if self.global_xattn_80ms is not None:
            for blk in self.global_xattn_80ms.global_layers:
                blk.enable_yarn = bool(enable_yarn)
                blk.yarn_base_len = int(yarn_base_len)
                blk.yarn_alpha = float(yarn_alpha)
                blk.yarn_beta = float(yarn_beta)
                blk.enable_logn = bool(enable_logn)
                blk.logn_ref_len = int(logn_ref_audio)
            for blk in self.global_xattn_80ms.xattn_layers:
                blk.enable_logn = bool(enable_logn)
                blk.logn_ref_audio = int(logn_ref_audio)
                blk.logn_ref_text = int(logn_ref_text)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | pathlib.Path = "HyperAGI/HyperSync-420M",
        device: str | torch.device = "cuda:0",
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple["HyperSync420M", object]:
        """Load a self-contained HyperSync-420M directory OR Hugging Face Hub repo ID (auto-downloaded).
        Expected files:
          - model.safetensors
          - audio_config.json, text_config.json, vocab_map.json, model_config.json
          - tokenizer/ (vocab.json, merges.txt, tokenizer_config.json)
        Returns (model, tok_helper).
        """
        from .text_encoder import PrunedQwen3TokenizerHelper

        mdir = pathlib.Path(model_dir)
        if not (mdir / "model.safetensors").exists():
            repo_str = str(model_dir).replace("\\", "/")
            if "/" in repo_str and not mdir.exists():
                from huggingface_hub import snapshot_download

                mdir = pathlib.Path(snapshot_download(repo_id=repo_str))

        dev = torch.device(device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu")
        if dtype is None:
            if dev.type == "cuda" and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = torch.float32

        tok_dir = mdir / "tokenizer" if (mdir / "tokenizer").exists() else mdir
        tok_helper = PrunedQwen3TokenizerHelper(tok_dir, mdir / "vocab_map.json")
        arch_ver = "v2"
        mcfg_p = mdir / "model_config.json"
        if mcfg_p.exists():
            mcfg = json.loads(mcfg_p.read_text(encoding="utf-8"))
            arch_ver = str(mcfg.get("arch_version", "v2"))
        model = cls(
            extracted_dir=mdir,
            d_model=512,
            freeze_aut_layers=6,
            enable_ctc_head=False,
            load_pretrained=False,
            arch_version=arch_ver,
            ipa_vocab_size=0,
        )
        sd = load_file(str(mdir / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        model.to(device=dev, dtype=dtype)
        # Keep DSP resampler kernel in FP32 for clean 24k -> 16k audio resampling
        model.resampler_24_to_16.float()
        model.eval()
        return model, tok_helper

    def _freeze_aut_bottom(self, num_layers: int):
        """Freeze AuT conv stem & bottom transformer blocks to preserve 40M-hr noise prior."""
        for name, p in self.aut_encoder.named_parameters():
            if any(name.startswith(pref) for pref in ("conv2d1", "conv2d2", "conv2d3", "conv_out")):
                p.requires_grad_(False)
            elif name.startswith("layers."):
                idx = int(name.split(".")[1])
                if idx < num_layers:
                    p.requires_grad_(False)

    def set_gradient_checkpointing(self, enabled: bool = True):
        """Wrap unfrozen AuT Transformer layers (& v3 TF-RoPE blocks) with non-reentrant
        activation checkpointing for long-song (60-240s) Stage-B training without blowing up VRAM.
        """
        if enabled == self._grad_ckpt:
            return
        self._grad_ckpt = enabled
        import torch.utils.checkpoint as ckpt_mod

        for idx, layer in enumerate(self.aut_encoder.layers):
            if idx < self.freeze_aut_layers:
                continue
            if enabled:
                if not hasattr(layer, "_orig_forward"):
                    layer._orig_forward = layer.forward

                def _make_wrapped(lyr):
                    def _wrapped(hidden_states, cu_seqlens, *args, **kwargs):
                        if self.training and self._grad_ckpt and hidden_states.requires_grad:
                            return ckpt_mod.checkpoint(
                                lyr._orig_forward, hidden_states, cu_seqlens, use_reentrant=False
                            )
                        return lyr._orig_forward(hidden_states, cu_seqlens, *args, **kwargs)
                    return _wrapped

                layer.forward = _make_wrapped(layer)
            else:
                if hasattr(layer, "_orig_forward"):
                    layer.forward = layer._orig_forward

        if self.subband_frontend.tf_rope_blocks is not None:
            for blk in self.subband_frontend.tf_rope_blocks:
                if enabled:
                    if not hasattr(blk, "_orig_forward"):
                        blk._orig_forward = blk.forward

                    def _make_tf_wrap(b_mod):
                        def _wrapped(x, frame_mask=None):
                            if self.training and self._grad_ckpt and x.requires_grad:
                                return ckpt_mod.checkpoint(b_mod._orig_forward, x, frame_mask, use_reentrant=False)
                            return b_mod._orig_forward(x, frame_mask)
                        return _wrapped

                    blk.forward = _make_tf_wrap(blk)
                else:
                    if hasattr(blk, "_orig_forward"):
                        blk.forward = blk._orig_forward

    def encode_aut_batched(
        self,
        wav_24k: torch.Tensor,         # [B, Samples_24k] or [B, 2, Samples_24k]
        audio_lens_10ms: torch.Tensor, # [B] valid 10ms frame counts
        target_T: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run AuT-1.7B cleanly per sample (zero cross-song attention leak).
        Returns:
          out_10ms: [B, target_T, 1024] exact linear interpolation -> 100Hz (zero drift)
          out_80ms: [B, max_aut_T, 1024] native ~13Hz (77ms) AuT sequence
          aut_lens_t: [B] valid ~13Hz frame lengths
        """
        wav_mid = 0.5 * (wav_24k[:, 0] + wav_24k[:, 1]) if wav_24k.ndim == 3 else wav_24k
        with torch.amp.autocast("cuda", enabled=False):
            res_dtype = self.resampler_24_to_16.kernel.dtype
            wav_16k = self.resampler_24_to_16(wav_mid.to(res_dtype)).float()
            mel_16k = self.whisper_mel(wav_16k)  # [B, 128, T_16k_10ms]

        B = wav_mid.shape[0]
        aut_dtype = next(self.aut_encoder.parameters()).dtype
        out_10ms = torch.zeros((B, target_T, self.aut_cfg.output_dim), dtype=aut_dtype, device=wav_mid.device)

        # Concatenate valid mel segments along time and pass exact feature_lens to AuT
        mel_chunks = []
        valid_lens = []
        max_mel_t = mel_16k.shape[-1]
        for b in range(B):
            L = int(min(audio_lens_10ms[b].item(), max_mel_t))
            L = max(L, 10)
            mel_chunks.append(mel_16k[b, :, :L])
            valid_lens.append(L)

        cat_mel = torch.cat(mel_chunks, dim=1).to(aut_dtype)  # [128, sum_L]
        feat_lens_t = torch.tensor(valid_lens, dtype=torch.long, device=wav_mid.device)
        aut_flat = self.aut_encoder(cat_mel, feature_lens=feat_lens_t).last_hidden_state  # [sum_T_aut, 1024]

        # Split exact per-sample lengths and interpolate each sample's 13Hz sequence -> its exact 100Hz length
        from qwen_asr.core.transformers_backend.modeling_qwen3_asr import _get_feat_extract_output_lengths

        aut_lens_t = _get_feat_extract_output_lengths(feat_lens_t)
        aut_lens = aut_lens_t.tolist()
        max_aut_len = max(1, max(int(x) for x in aut_lens))
        out_80ms = torch.zeros((B, max_aut_len, self.aut_cfg.output_dim), dtype=aut_dtype, device=wav_mid.device)

        cursor = 0
        for b in range(B):
            aL = int(aut_lens[b])
            tL = int(min(audio_lens_10ms[b].item(), target_T))
            seg = aut_flat[cursor : cursor + aL]  # [aL, 1024]
            cursor += aL
            out_80ms[b, :aL] = seg
            # Exact linear interpolation from 13Hz -> 100Hz (zero drift over arbitrary song length)
            seg_up = F.interpolate(
                seg.transpose(0, 1).unsqueeze(0).float(),
                size=tL,
                mode="linear",
                align_corners=False,
            ).squeeze(0).transpose(0, 1).to(aut_dtype)
            out_10ms[b, :tL] = seg_up

        return out_10ms, out_80ms, aut_lens_t

    def encode_audio(
        self,
        wav_24k: torch.Tensor,          # [B, Samples_24k] or [B, 2, Samples_24k]
        audio_lens_10ms: torch.Tensor,  # [B]
        domain_ids: Optional[torch.Tensor] = None,  # [B] 0=<exact_10ms>, 1=<noisy_lrc>
    ) -> dict:
        """Encode raw polyphonic audio (mono or stereo) to 10ms + 80ms multi-scale representations."""
        B = wav_24k.shape[0]
        # Frontend computes STFT mag [B, T, 513] (+ 4-ch spatial cues in v3) at exact 10ms hop
        front = self.subband_frontend(wav_24k, frame_mask=None)
        T = front["mel_mix"].shape[1]
        device = wav_24k.device
        frame_idx = torch.arange(T, device=device).unsqueeze(0)
        frame_mask = frame_idx < audio_lens_10ms.unsqueeze(1)

        # 10ms acoustic boundary branch
        h_10ms = self.acoustic_10ms(front["mel_mix"], front["mel_lead"], frame_mask=frame_mask)

        # 316M AuT semantic branch aligned to exact 10ms frames + native 80ms sequence
        h_aut_up, h_aut_80ms, aut_lens = self.encode_aut_batched(wav_24k, audio_lens_10ms, target_T=T)

        # Cross-scale gated fusion
        h_fused = self.fusion(h_10ms, h_aut_up, frame_mask=frame_mask)

        # Optional domain conditioning (separates strict acoustic 10ms vs shifted karaoke labels)
        if domain_ids is None:
            domain_ids = torch.zeros((B,), dtype=torch.long, device=device)
        d_cond = self.domain_emb(domain_ids).unsqueeze(1).to(h_fused.dtype)
        h_cond = (h_fused + d_cond) * frame_mask.unsqueeze(-1).to(h_fused.dtype)

        return {
            "h_audio": h_cond,                 # [B, T, D]
            "h_fused_raw": h_fused,            # [B, T, D] (for Clean-to-Mix distillation)
            "h_aut_80ms": h_aut_80ms,          # [B, Ta, 1024] (for v3 Global+CrossAttn & AuT distillation)
            "aut_lens": aut_lens,              # [B]
            "front_feat_t": front["front_feat_t"],  # [B, T, 512] (for Clean-to-Mix frontend distillation)
            "frame_mask": frame_mask,          # [B, T] bool
            "soft_mask": front["soft_mask"],   # [B, T, 513]
            "mag_mix": front["mag_mix"],       # [B, T, 513]
            "front_vocal_logit": front["vocal_logit"],  # [B, T]
        }

    def forward(
        self,
        wav_24k: torch.Tensor,
        audio_lens_10ms: torch.Tensor,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        unit_tok_spans: List[List[Tuple[int, int]]],
        jamo_ids: torch.Tensor,
        byte_ids: torch.Tensor,
        byte_lens: torch.Tensor,
        unit_mask: torch.Tensor,
        domain_ids: Optional[torch.Tensor] = None,
        return_ctc: bool = False,
        return_ipa: bool = False,
    ) -> dict:
        aud = self.encode_audio(wav_24k, audio_lens_10ms, domain_ids=domain_ids)
        h_a = aud["h_audio"]  # [B, T, D]

        e_u = self.text_encoder(
            token_ids=token_ids,
            token_mask=token_mask,
            unit_tok_spans=unit_tok_spans,
            jamo_ids=jamo_ids,
            byte_ids=byte_ids,
            byte_lens=byte_lens,
            unit_mask=unit_mask,
        )  # [B, N, D]

        gx_out = None
        if self.global_xattn_80ms is not None and (not self.bypass_global_80ms):
            gx_out = self.global_xattn_80ms(
                h_aut_80ms=aud["h_aut_80ms"],
                aut_lens=aud["aut_lens"],
                front_vocal_logit=aud["front_vocal_logit"],
                audio_lens_10ms=audio_lens_10ms,
                e_u=e_u,
                unit_mask=unit_mask,
                target_T_10ms=h_a.shape[1],
            )
            fm = aud["frame_mask"].unsqueeze(-1).to(h_a.dtype)
            h_a = (h_a * (1.0 + gx_out["film_gamma"]) + gx_out["film_beta"]) * fm
            e_u = (e_u + gx_out["u_delta"]) * unit_mask.unsqueeze(-1).to(e_u.dtype)

        # Cosine-scaled three-state matching matrices & boundary heads strictly in FP32
        with torch.amp.autocast("cuda", enabled=False):
            scale = self.logit_scale.float().exp().clamp(max=50.0)
            h_p = h_a.to(self.audio_proj_on.weight.dtype)
            e_p = e_u.to(self.text_proj_on.weight.dtype)
            a_on = F.normalize(self.audio_proj_on(h_p).float(), dim=-1)
            a_sus = F.normalize(self.audio_proj_sus(h_p).float(), dim=-1)
            a_off = F.normalize(self.audio_proj_off(h_p).float(), dim=-1)
            t_on = F.normalize(self.text_proj_on(e_p).float(), dim=-1)
            t_sus = F.normalize(self.text_proj_sus(e_p).float(), dim=-1)
            t_off = F.normalize(self.text_proj_off(e_p).float(), dim=-1)

            m_on = torch.bmm(a_on, t_on.transpose(1, 2)) * scale
            m_sus = torch.bmm(a_sus, t_sus.transpose(1, 2)) * scale
            m_off = torch.bmm(a_off, t_off.transpose(1, 2)) * scale

            bnd_on_logit = self.bnd_on_head(h_p).squeeze(-1).float()
            bnd_off_logit = self.bnd_off_head(h_p).squeeze(-1).float()
            delta_on = 0.5 * torch.tanh(self.subframe_on_head(h_p).squeeze(-1).float())
            delta_off = 0.5 * torch.tanh(self.subframe_off_head(h_p).squeeze(-1).float())
            vocal_logit = 0.5 * (aud["front_vocal_logit"].float() + self.refined_vocal_head(h_p).squeeze(-1).float())
            vg_score = self.vg_score_head(h_p).squeeze(-1).float()

        out = {
            "m_on": m_on,
            "m_sus": m_sus,
            "m_off": m_off,
            "bnd_on_logit": bnd_on_logit,
            "bnd_off_logit": bnd_off_logit,
            "delta_on": delta_on,
            "delta_off": delta_off,
            "vocal_logit": vocal_logit,
            "vg_score": vg_score,
            "soft_mask": aud["soft_mask"],
            "h_fused_raw": aud["h_fused_raw"],
            "h_aut_80ms": aud["h_aut_80ms"],
            "aut_lens": aud["aut_lens"],
            "front_feat_t": aud["front_feat_t"],
            "frame_mask": aud["frame_mask"],
        }
        if gx_out is not None:
            out["m_80ms"] = gx_out["m_80ms"]
            out["vocal_80_logit"] = gx_out["vocal_80_logit"]
            out["aut_mask"] = gx_out["aut_mask"]
            out["crf_trans"] = self.crf_trans
        crf3_p = self.get_crf3_params()
        if crf3_p is not None:
            out["crf3_params"] = crf3_p
        if return_ctc and self.ctc_head is not None:
            out["ctc_logits"] = self.ctc_head(h_a).float()
        if return_ipa and self.ipa_head is not None:
            out["ipa_logits"] = self.ipa_head(h_a).float()
            if self.text_ipa_head is not None:
                out["text_ipa_logits"] = self.text_ipa_head(e_u).float()
        return out

    def count_params(self) -> dict:
        def _cnt(mod):
            if mod is None:
                return (0.0, 0.0)
            tot = sum(p.numel() for p in mod.parameters())
            trn = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            return round(tot / 1e6, 2), round(trn / 1e6, 2)

        excl_train_only = ("ctc_head", "ipa_head", "text_ipa_head")
        core_prefixes = (
            "subband_frontend",
            "aut_encoder",
            "acoustic_10ms",
            "fusion",
            "text_encoder",
            "global_xattn_80ms",
            "ctc_head",
            "ipa_head",
            "text_ipa_head",
        )
        parts = {
            "arch_version": self.arch_version,
            "subband_frontend": _cnt(self.subband_frontend),
            "aut_encoder": _cnt(self.aut_encoder),
            "acoustic_10ms": _cnt(self.acoustic_10ms),
            "fusion": _cnt(self.fusion),
            "global_xattn_80ms": _cnt(self.global_xattn_80ms),
            "text_encoder_total": _cnt(self.text_encoder),
            "text_embed_frozen": (
                round(self.text_encoder.embed_tokens.weight.numel() / 1e6, 2),
                0.0,
            ),
            "heads_excl_train_only": (
                round(
                    sum(p.numel() for n, p in self.named_parameters() if not any(n.startswith(k) for k in core_prefixes))
                    / 1e6,
                    2,
                ),
                round(
                    sum(
                        p.numel()
                        for n, p in self.named_parameters()
                        if p.requires_grad and not any(n.startswith(k) for k in core_prefixes)
                    )
                    / 1e6,
                    2,
                ),
            ),
        }
        tot_all = sum(p.numel() for n, p in self.named_parameters() if not any(n.startswith(k) for k in excl_train_only))
        tot_active_no_frozen_emb = tot_all - self.text_encoder.embed_tokens.weight.numel()
        trn_all = sum(
            p.numel()
            for n, p in self.named_parameters()
            if p.requires_grad and not any(n.startswith(k) for k in excl_train_only)
        )
        parts["TOTAL_INFERENCE_M"] = (round(tot_all / 1e6, 2), round(trn_all / 1e6, 2))
        parts["ACTIVE_COMPUTE_EXCL_EMB_M"] = (round(tot_active_no_frozen_emb / 1e6, 2), round(trn_all / 1e6, 2))
        return parts
