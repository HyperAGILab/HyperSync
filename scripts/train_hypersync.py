"""Production cloud & local training script for HyperSync-420M.

Supports:
  - Stage A (15-30s multilingual 10ms acoustic boundary + Clean-to-Mix distillation)
  - Stage B (60-180s stitched full-song anti-drift + real intros/interludes + VG ad-libs + metadata skip)
  - BF16 mixed precision backbone + strict FP32 6-term loss (zero BF16 LogSumExp NaN)
  - Hybrid Muon (new 2D projections) + AdamW (pretrained AuT/Qwen3 + ConvNeXt)
  - Automatic Hugging Face Hub checkpoint archiving, mid-epoch snapshotting, and seamless resume
  - Periodic strict held-out JamendoLyrics Multi-Lang evaluation & Telegram progress notifications
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
import urllib.parse
import urllib.request
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

PROJ_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from hypersync.dataset import HyperSyncDataset, collate_hypersync_batch
from hypersync.decoder import decode_full_song
from hypersync.losses import HyperSyncLoss
from hypersync.model import HyperSync420M
from hypersync.optim import EMACleanTeacher, L2SPAnchorRegularizer, build_hypersync_optimizer
from hypersync.text_encoder import PrunedQwen3TokenizerHelper


def set_lr_scale(optimizer, scale: float, base_lrs: List[float]):
    for grp, blr in zip(optimizer.param_groups, base_lrs):
        grp["lr"] = blr * scale


def send_telegram(text: str, enabled: bool = False):
    if not enabled:
        return
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TG_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as e:
        print(f"  [TG WARN] failed to send alert: {e}", flush=True)


class HFCheckpointSync:
    """Reliable Hugging Face Hub checkpoint archiver & resumer."""

    def __init__(self, repo_id: Optional[str], subdir: str = "stageA", private: bool = True):
        self.repo_id = repo_id.strip() if repo_id else None
        self.subdir = subdir.strip("/")
        self.api = None
        if self.repo_id:
            from huggingface_hub import HfApi

            tok = os.environ.get("HF_TOKEN")
            self.api = HfApi(token=tok)
            self.api.create_repo(repo_id=self.repo_id, repo_type="model", private=private, exist_ok=True)
            print(f"[HF] Connected checkpoint repo: {self.repo_id} (subdir={self.subdir}, private={private})", flush=True)

    def _remote_path(self, filename: str) -> str:
        return f"{self.subdir}/{filename}" if self.subdir else filename

    def download_if_exists(self, remote_rel_path: str, local_dir: pathlib.Path) -> Optional[pathlib.Path]:
        if not self.repo_id or self.api is None:
            return None
        from huggingface_hub import hf_hub_download

        tok = os.environ.get("HF_TOKEN")
        try:
            p = hf_hub_download(
                repo_id=self.repo_id,
                filename=remote_rel_path,
                repo_type="model",
                local_dir=str(local_dir),
                token=tok,
            )
            print(f"[HF] Downloaded {self.repo_id}/{remote_rel_path} -> {p}", flush=True)
            return pathlib.Path(p)
        except Exception as e:
            print(f"[HF] No remote file {remote_rel_path} ({type(e).__name__})", flush=True)
            return None

    def upload_file(self, local_path: pathlib.Path, remote_name: str, commit_msg: str, retries: int = 3) -> bool:
        if not self.repo_id or self.api is None or not local_path.exists():
            return False
        path_in_repo = self._remote_path(remote_name)
        for attempt in range(1, retries + 1):
            try:
                t0 = time.perf_counter()
                self.api.upload_file(
                    path_or_fileobj=str(local_path),
                    path_in_repo=path_in_repo,
                    repo_id=self.repo_id,
                    repo_type="model",
                    commit_message=commit_msg,
                )
                mb = local_path.stat().st_size / (1024 * 1024)
                print(
                    f"  [HF] Uploaded {path_in_repo} ({mb:.1f} MB) in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
                return True
            except Exception as e:
                print(f"  [HF WARN] upload attempt {attempt}/{retries} failed: {e}", flush=True)
                time.sleep(3 * attempt)
        return False


def extract_trainable_state_dict(model: HyperSync420M, cast_bf16: bool = True) -> dict:
    """Save ALL non-permanently-frozen parameters (excludes 126M frozen emb & bottom frozen AuT layers).
    Critically preserves temporarily frozen modules across Stage A (--bypass-global-80ms) and Stage B-1 (--freeze-backbone-b1)!
    """
    freeze_aut_n = int(getattr(model, "freeze_aut_layers", 6))
    sd = {}
    for k, v in model.state_dict().items():
        if "embed_tokens" in k:
            continue
        if k.startswith("aut_encoder.conv") or k.startswith("aut_encoder.positional_embedding"):
            continue
        if k.startswith("aut_encoder.layers."):
            try:
                if int(k.split(".")[2]) < freeze_aut_n:
                    continue
            except Exception:
                pass
        t = v.detach().cpu()
        if cast_bf16 and t.is_floating_point() and t.ndim >= 2:
            t = t.to(torch.bfloat16)
        sd[k] = t
    return sd


@torch.no_grad()
def evaluate_validation(model: HyperSync420M, val_loader: DataLoader, device: torch.device, max_batches: int = 60) -> dict:
    model.eval()
    on_errs, off_errs = [], []
    zero_durs = 0
    total_sung = 0
    wrong_skips = 0
    meta_total = 0
    meta_skipped = 0

    for bi, batch in enumerate(val_loader):
        if bi >= max_batches:
            break
        mix_wav = batch["mix_wav"].to(device, non_blocking=True)
        audio_lens = batch["audio_lens_10ms"].to(device, non_blocking=True)
        token_ids = batch["token_ids"].to(device, non_blocking=True)
        token_mask = batch["token_mask"].to(device, non_blocking=True)
        jamo_ids = batch["jamo_ids"].to(device, non_blocking=True)
        byte_ids = batch["byte_ids"].to(device, non_blocking=True)
        byte_lens = batch["byte_lens"].to(device, non_blocking=True)
        unit_mask = batch["unit_mask"].to(device, non_blocking=True)
        domain_ids = batch["domain_ids"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                wav_24k=mix_wav,
                audio_lens_10ms=audio_lens,
                token_ids=token_ids,
                token_mask=token_mask,
                unit_tok_spans=batch["unit_tok_spans"],
                jamo_ids=jamo_ids,
                byte_ids=byte_ids,
                byte_lens=byte_lens,
                unit_mask=unit_mask,
                domain_ids=domain_ids,
                return_ctc=False,
            )

        B = mix_wav.shape[0]
        for b in range(B):
            T = int(audio_lens[b].item())
            N = int(unit_mask[b].sum().item())
            if T < 10 or N == 0:
                continue
            dec_extra = {}
            if "m_80ms" in out and "aut_lens" in out:
                aL = int(out["aut_lens"][b].item())
                dec_extra["m_80ms"] = out["m_80ms"][b, :aL, :N].cpu().numpy()
                dec_extra["p_vocal_80"] = torch.sigmoid(out["vocal_80_logit"][b, :aL]).cpu().numpy()
            if "crf3_params" in out:
                dec_extra["beta_nv"] = float(out["crf3_params"]["beta_nv"].item())
                dec_extra["gamma1"] = float(0.5 * (out["crf3_params"]["gamma_on"].item() + out["crf3_params"]["gamma_off"].item()))

            decoded = decode_full_song(
                m_on=out["m_on"][b, :T, :N].cpu().numpy(),
                m_sus=out["m_sus"][b, :T, :N].cpu().numpy(),
                m_off=out["m_off"][b, :T, :N].cpu().numpy(),
                b_on=torch.sigmoid(out["bnd_on_logit"][b, :T]).cpu().numpy(),
                b_off=torch.sigmoid(out["bnd_off_logit"][b, :T]).cpu().numpy(),
                p_vocal=torch.sigmoid(out["vocal_logit"][b, :T]).cpu().numpy(),
                vg_score=out["vg_score"][b, :T].cpu().numpy(),
                delta_on=out["delta_on"][b, :T].cpu().numpy(),
                delta_off=out["delta_off"][b, :T].cpu().numpy(),
                line_unit_spans=batch["line_unit_spans"][b],
                line_meta_prior=batch["line_meta_prior"][b].cpu().numpy(),
                **dec_extra,
            )

            sung_idxs = set(batch["sung_unit_indices"][b])
            for u in range(N):
                if u not in sung_idxs:
                    meta_total += 1
                    if decoded[u].skipped:
                        meta_skipped += 1

            gt_ons = batch["gt_on_frames"][b].cpu().numpy()
            gt_offs = batch["gt_off_frames"][b].cpu().numpy()
            for u_idx, g_on_f, g_off_f in zip(batch["sung_unit_indices"][b], gt_ons, gt_offs):
                total_sung += 1
                res = decoded[u_idx]
                if res.skipped:
                    wrong_skips += 1
                    continue
                if (res.end_sec - res.start_sec) < 0.009:
                    zero_durs += 1
                on_errs.append(abs(res.start_sec - g_on_f * 0.010) * 1000.0)
                off_errs.append(abs(res.end_sec - g_off_f * 0.010) * 1000.0)

    if not on_errs:
        return {"n_eval_units": 0, "onset_mae_ms": 9999.0, "onset_medae_ms": 9999.0}

    on_arr = np.array(on_errs, dtype=np.float64)
    off_arr = np.array(off_errs, dtype=np.float64)
    return {
        "n_eval_units": int(len(on_arr)),
        "onset_mae_ms": round(float(on_arr.mean()), 1),
        "onset_medae_ms": round(float(np.median(on_arr)), 1),
        "offset_mae_ms": round(float(off_arr.mean()), 1),
        "offset_medae_ms": round(float(np.median(off_arr)), 1),
        "pco_50ms_pct": round(float((on_arr <= 50.0).mean() * 100.0), 1),
        "pco_100ms_pct": round(float((on_arr <= 100.0).mean() * 100.0), 1),
        "pco_200ms_pct": round(float((on_arr <= 200.0).mean() * 100.0), 1),
        "zero_dur_count": int(zero_durs),
        "wrong_skip_pct": round(wrong_skips / max(total_sung, 1) * 100.0, 2),
        "meta_skip_recall_pct": round(meta_skipped / max(meta_total, 1) * 100.0, 1) if meta_total > 0 else 100.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--extracted-dir", default=str(PROJ_DIR / "weights" / "qwen3_extracted"))
    parser.add_argument("--tokenizer-dir", default=os.environ.get("QWEN3_FA_DIR", "weights/qwen3_raw"))
    parser.add_argument("--acc-dir", default=None, help="Optional folder of instrumental WAV/FLAC stems")
    parser.add_argument("--acc-list", default=None, help="Optional text file listing accompaniment paths (one per line)")
    parser.add_argument("--out-dir", default=str(PROJ_DIR / "checkpoints" / "stageA"))
    parser.add_argument("--stage", choices=["A", "B"], default="A")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--epoch-samples", type=int, default=None, help="Optional cap on samples per epoch (useful for Stage B)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-dur", type=float, default=28.0)
    parser.add_argument("--lr-pretrained", type=float, default=6e-5)
    parser.add_argument("--lr-new", type=float, default=4e-4)
    parser.add_argument("--lr-muon", type=float, default=0.006)
    parser.add_argument("--freeze-aut-layers", type=int, default=6)
    parser.add_argument("--distill-every", type=int, default=2, help="Run Clean-to-Mix teacher pass every K microsteps")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable activation checkpointing on AuT layers")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-every-steps", type=int, default=500, help="Save & sync mid-epoch latest.pt every N opt steps")
    parser.add_argument("--resume", default=None, help="Local checkpoint path to resume from")
    parser.add_argument("--init-weights", default=None, help="Local checkpoint path to initialize weights only (new stage)")
    # Hugging Face Hub archiving & resume
    parser.add_argument("--hf-repo", default=None, help="HF repo id for checkpoint archiving, e.g. <your-org>/hypersync-420m-ckpts")
    parser.add_argument("--hf-subdir", default="stageA", help="Subdirectory inside HF repo (e.g. stageA or stageB)")
    parser.add_argument("--hf-public", action="store_true", help="Make HF checkpoint repo public (default: private)")
    parser.add_argument("--hf-skip-latest", action="store_true", help="Keep 2.9GB latest.pt local only (saves HF LFS quota)")
    parser.add_argument("--hf-metrics-only", action="store_true", help="Only upload tiny JSON/JSONL metrics to HF (skip .pt LFS uploads)")
    parser.add_argument("--resume-from-hf", action="store_true", help="Auto-download <hf-subdir>/latest.pt from HF to resume")
    parser.add_argument("--init-from-hf", default=None, help="HF relative path to init weights only, e.g. stageA/best.pt")
    # v2/v3 balanced multilingual + speech + real stereo self-distill sampling & tempo perturbation
    parser.add_argument("--balanced-sampling", action="store_true", help="Enable language & modality temperature-balanced WeightedRandomSampler")
    parser.add_argument("--lang-temp", type=float, default=0.5, help="Temperature exponent for language balancing (0=uniform per lang, 0.5=sqrt, 1=raw)")
    parser.add_argument("--speech-ratio", type=float, default=0.16, help="Total sampling share allocated to natural speech/TTS clips")
    parser.add_argument("--distill-ratio", type=float, default=0.30, help="Total sampling share allocated to real stereo self-distilled songs (when present)")
    parser.add_argument("--p-tempo-perturb", type=float, default=0.45, help="Probability of on-the-fly 0.86x..1.35x speed perturbation")
    # v3/v4 architecture, CRF, L2-SP & EMA Model Soup options
    parser.add_argument("--arch-version", choices=["v2", "v3", "v4"], default="v2")
    parser.add_argument("--stereo", action="store_true", help="Enable true stereo 2-channel mixing & collation")
    parser.add_argument("--v3-layerwise", action="store_true", help="Enable differential LR across AuT depths (6..17 lower LR)")
    parser.add_argument("--lr-aut-mid", type=float, default=None, help="Explicit LR for AuT layers 6..17")
    parser.add_argument("--l2sp-lambda", type=float, default=0.0, help="L2-SP anchor penalty on AuT layers 6..17")
    parser.add_argument("--w-crf-80", type=float, default=0.0, help="Weight for 80ms global FP32 HMM-CRF loss")
    parser.add_argument("--w-crf-fine", type=float, default=0.0, help="Weight for fine-scale FP32 HMM-CRF loss")
    parser.add_argument("--w-dur", type=float, default=0.15, help="Weight for v4 1st-order expected duration unbiasedness loss")
    parser.add_argument("--w-ipa", type=float, default=0.0, help="Weight for training-only multilingual IPA auxiliary loss")
    parser.add_argument("--ipa-vocab-size", type=int, default=0, help="Training-only IPA head classes (0=disabled, 64=enabled)")
    parser.add_argument("--bypass-global-80ms", action="store_true", help="v4 Stage A: bypass & freeze 80ms global context on <=28s clips")
    parser.add_argument("--freeze-backbone-b1", action="store_true", help="v4 Stage B-1: freeze frontend/AuT/100Hz/text, train ONLY 80ms global + CRF params")
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--ema-slow-decay", type=float, default=0.0, help="Optional 2nd slow EMA (e.g. 0.9995) for Dual-EMA Greedy Model Soup")
    parser.add_argument("--ema-full", action="store_true", help="Track full trainable model in EMA & evaluate EMA weights")
    parser.add_argument("--save-epoch-ckpts", action="store_true", help="Save ep{N}.pt snapshots for Greedy Model Soup")
    # Periodic strict held-out JamendoLyrics eval & Telegram alerts
    parser.add_argument("--jamendo-dir", default=None, help="Held-out JamendoLyrics directory for periodic benchmark eval")
    parser.add_argument("--jamendo-every", type=int, default=2, help="Run JamendoLyrics eval every N epochs (and on final epoch)")
    parser.add_argument("--tg-notify", action="store_true", help="Send Telegram progress notifications")
    args = parser.parse_args()
    use_stereo = bool(args.stereo or args.arch_version in ("v3", "v4"))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = pathlib.Path(args.extracted_dir)

    hf_sync = HFCheckpointSync(args.hf_repo, subdir=args.hf_subdir, private=not args.hf_public)

    tok_helper = PrunedQwen3TokenizerHelper(pathlib.Path(args.tokenizer_dir), extracted_dir / "vocab_map.json")
    acc_paths: List[pathlib.Path] = []
    if args.acc_list and pathlib.Path(args.acc_list).exists():
        for ln in pathlib.Path(args.acc_list).read_text(encoding="utf-8").splitlines():
            p = pathlib.Path(ln.strip())
            if ln.strip() and p.exists():
                acc_paths.append(p)
    if args.acc_dir and pathlib.Path(args.acc_dir).exists():
        for ext in ("*.wav", "*.flac", "*.mp3"):
            acc_paths.extend(pathlib.Path(args.acc_dir).rglob(ext))
    acc_paths = sorted(set(acc_paths))
    print(f"[Stage {args.stage}] Accompaniment stem pool: {len(acc_paths)} tracks", flush=True)

    # v4 Stage A auto-supplement: pull & align real JA/KO/YUE natural speech (jsut + fleurs + zeroth-korean)
    # idempotently once before Stage A loads train_v4.jsonl (skipped cleanly if already merged or offline!)
    if args.arch_version == "v4" and args.stage == "A" and pathlib.Path(args.train_manifest).name == "train_v4.jsonl":
        try:
            from scripts.add_ja_ko_yue_speech_v4 import append_ja_ko_yue_speech
            append_ja_ko_yue_speech(
                data_root=pathlib.Path(args.train_manifest).parent.parent,
                tokenizer_dir=pathlib.Path(args.tokenizer_dir),
            )
        except Exception as e:
            print(f"[WARN] Optional JA/KO/YUE speech supplement skipped ({type(e).__name__}: {e})", flush=True)

    train_ds = HyperSyncDataset(
        pathlib.Path(args.train_manifest),
        tok_helper=tok_helper,
        acc_paths=acc_paths,
        max_duration_sec=args.max_dur,
        augment=True,
        stage=args.stage,
        p_tempo_perturb=args.p_tempo_perturb,
        epoch_samples=args.epoch_samples,
        use_sampler_idx=args.balanced_sampling,
        stereo=use_stereo,
    )
    val_ds = HyperSyncDataset(
        pathlib.Path(args.val_manifest),
        tok_helper=tok_helper,
        acc_paths=acc_paths,
        max_duration_sec=min(args.max_dur, 90.0 if args.stage == "B" else 30.0),
        augment=True,
        stage=args.stage,
        p_tempo_perturb=0.0,
        epoch_samples=min(240, len(train_ds)) if args.stage == "B" else None,
        stereo=use_stereo,
    )

    train_sampler = None
    if args.balanced_sampling:
        sample_weights = train_ds.compute_sample_weights(
            temp=args.lang_temp,
            speech_ratio=args.speech_ratio,
            distill_ratio=args.distill_ratio,
        )
        n_epoch_samples = args.epoch_samples if (args.epoch_samples and args.epoch_samples > 0) else len(train_ds.records)
        train_sampler = WeightedRandomSampler(sample_weights, num_samples=n_epoch_samples, replacement=True)
        print(
            f"[Stage {args.stage}] Enabled Balanced WeightedRandomSampler: num_samples={n_epoch_samples}/ep "
            f"(pool={len(train_ds.records)}, temp={args.lang_temp}, speech={args.speech_ratio}, distill={args.distill_ratio}, stereo={use_stereo})",
            flush=True,
        )
    else:
        print(f"[Stage {args.stage}] Dataset sizes: train={len(train_ds)} (pool={len(train_ds.records)}), val={len(val_ds)}", flush=True)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_hypersync_batch,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, args.batch_size if args.stage == "A" else min(args.batch_size, 2)),
        shuffle=False,
        num_workers=min(args.num_workers, 4),
        pin_memory=pin_mem,
        collate_fn=collate_hypersync_batch,
        drop_last=False,
    )

    model = HyperSync420M(
        extracted_dir=extracted_dir,
        d_model=512,
        freeze_aut_layers=args.freeze_aut_layers,
        enable_ctc_head=False,
        load_pretrained=True,
        arch_version=args.arch_version,
        ipa_vocab_size=args.ipa_vocab_size,
    ).to(device)
    if args.bypass_global_80ms and model.global_xattn_80ms is not None:
        model.bypass_global_80ms = True
        for p in model.global_xattn_80ms.parameters():
            p.requires_grad = False
        print("[v4 Stage A] Bypassed & FROZE 80ms global_xattn_80ms so <=28s clips never corrupt long-song RPB/RoPE!", flush=True)
    elif args.freeze_backbone_b1:
        # Stage B-1 bridge: train ONLY global_xattn_80ms + crf_trans + crf3_* parameters
        for name, p in model.named_parameters():
            if name.startswith("global_xattn_80ms.") or name.startswith("crf_trans") or name.startswith("crf3_"):
                p.requires_grad = True
            else:
                p.requires_grad = False
        print("[v4 Stage B-1] Froze backbone (frontend/AuT/100Hz/text); training ONLY 80ms global RPB + CRF calibration!", flush=True)

    if args.grad_checkpoint or args.stage == "B":
        model.set_gradient_checkpointing(True)
        print("[Model] Enabled non-reentrant activation checkpointing on unfrozen AuT (& v3/v4 TF-RoPE) layers", flush=True)
    print(f"Model [{args.arch_version}] params (Active_M, Trainable_M):", model.count_params()["ACTIVE_COMPUTE_EXCL_EMB_M"], flush=True)

    optimizer = build_hypersync_optimizer(
        model,
        lr_pretrained=args.lr_pretrained,
        lr_new_adamw=args.lr_new,
        lr_muon=args.lr_muon,
        v3_layerwise=(args.v3_layerwise or args.arch_version in ("v3", "v4")),
        lr_aut_mid=args.lr_aut_mid,
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    criterion = HyperSyncLoss(
        w_crf_80=args.w_crf_80,
        w_crf_fine=args.w_crf_fine,
        w_dur=args.w_dur,
        w_ipa=args.w_ipa,
    )
    ema = EMACleanTeacher(model, decay=args.ema_decay, full_model=args.ema_full)
    ema_slow = EMACleanTeacher(model, decay=args.ema_slow_decay, full_model=True) if (args.ema_full and args.ema_slow_decay > 0.0) else None

    start_epoch = 0
    best_medae = 1e9
    opt_step = 0
    best_jamendo_aae = 1e9

    # Priority 1: Resume exact stage checkpoint (local or HF <hf_subdir>/latest.pt)
    resume_path: Optional[pathlib.Path] = pathlib.Path(args.resume) if args.resume else None
    if (resume_path is None or not resume_path.exists()) and args.resume_from_hf:
        hf_latest = hf_sync.download_if_exists(hf_sync._remote_path("latest.pt"), out_dir / "_hf_cache")
        if hf_latest is not None and hf_latest.exists():
            resume_path = hf_latest

    if resume_path is not None and resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        if "optimizer" in ck:
            try:
                optimizer.load_state_dict(ck["optimizer"])
            except Exception as e:
                print(f"[WARN] Could not restore optimizer state ({e}), continuing with fresh optimizer", flush=True)
        start_epoch = int(ck.get("epoch", -1)) + 1
        if ck.get("mid_epoch", False):
            start_epoch = int(ck.get("epoch", 0))
        opt_step = int(ck.get("opt_step", 0))
        best_medae = float(ck.get("best_medae", 1e9))
        best_jamendo_aae = float(ck.get("best_jamendo_aae", 1e9))
        ema = EMACleanTeacher(model, decay=args.ema_decay, full_model=args.ema_full)
        print(
            f"[Resume] Restored {resume_path} -> start_epoch={start_epoch}, opt_step={opt_step}, best_medae={best_medae}ms",
            flush=True,
        )
    else:
        # Priority 2: Initialize weights only from previous stage / v2.1 safetensors
        init_path: Optional[pathlib.Path] = pathlib.Path(args.init_weights) if args.init_weights else None
        if (init_path is None or not init_path.exists()) and args.init_from_hf:
            init_path = hf_sync.download_if_exists(args.init_from_hf, out_dir / "_hf_cache")
        if init_path is not None and init_path.exists():
            if init_path.suffix == ".safetensors":
                from safetensors.torch import load_file as load_sf
                sd_init = load_sf(str(init_path))
            else:
                ck = torch.load(init_path, map_location=device, weights_only=False)
                sd_init = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            missing, unexpected = model.load_state_dict(sd_init, strict=False)
            ema = EMACleanTeacher(model, decay=args.ema_decay, full_model=args.ema_full)
            if ema_slow is not None:
                ema_slow = EMACleanTeacher(model, decay=args.ema_slow_decay, full_model=True)
            print(
                f"[InitWeights] Loaded {init_path} (missing={len(missing)}, unexpected={len(unexpected)})",
                flush=True,
            )

    l2sp_reg = L2SPAnchorRegularizer(model, lambda_sp=args.l2sp_lambda, max_aut_layer=18)
    if args.l2sp_lambda > 0.0:
        print(f"[Reg] L2-SP Anchor active on {len(l2sp_reg.anchors)} AuT mid-layer tensors (lambda={args.l2sp_lambda})", flush=True)

    total_opt_steps = max(1, (len(train_loader) * args.epochs) // args.grad_accum)
    warmup_steps = max(5, int(total_opt_steps * 0.06))
    metrics_log = out_dir / "metrics.jsonl"

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    send_telegram(
        f"🎵 HyperSync-420M Stage {args.stage} 启动！\n"
        f"GPU: {gpu_name}\n"
        f"Train={len(train_ds)} | AccPool={len(acc_paths)} | Epochs={start_epoch+1}..{args.epochs}\n"
        f"HF: {args.hf_repo or 'local'}/{args.hf_subdir}",
        enabled=args.tg_notify,
    )

    for epoch in range(start_epoch, args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ep_loss = []
        t_ep = time.perf_counter()

        for step, batch in enumerate(train_loader):
            mix_wav = batch["mix_wav"].to(device, non_blocking=True)
            clean_wav = batch["clean_wav"].to(device, non_blocking=True)
            acc_wav = batch["acc_wav"].to(device, non_blocking=True)
            audio_lens = batch["audio_lens_10ms"].to(device, non_blocking=True)
            token_ids = batch["token_ids"].to(device, non_blocking=True)
            token_mask = batch["token_mask"].to(device, non_blocking=True)
            jamo_ids = batch["jamo_ids"].to(device, non_blocking=True)
            byte_ids = batch["byte_ids"].to(device, non_blocking=True)
            byte_lens = batch["byte_lens"].to(device, non_blocking=True)
            unit_mask = batch["unit_mask"].to(device, non_blocking=True)
            domain_ids = batch["domain_ids"].to(device, non_blocking=True)

            gpu_batch = {
                "is_exact": batch["is_exact"].to(device, non_blocking=True),
                "has_offset_gt": batch["has_offset_gt"].to(device, non_blocking=True),
                "distill_only": batch["distill_only"].to(device, non_blocking=True),
                "unit_mask": unit_mask,
                "frame_unit_id": batch["frame_unit_id"].to(device, non_blocking=True),
                "frame_substate": batch["frame_substate"].to(device, non_blocking=True),
                "frame_ipa_id": batch["frame_ipa_id"].to(device, non_blocking=True),
                "bnd_on_target": batch["bnd_on_target"].to(device, non_blocking=True),
                "bnd_off_target": batch["bnd_off_target"].to(device, non_blocking=True),
                "vocal_target": batch["vocal_target"].to(device, non_blocking=True),
                "gt_on_frames": [t.to(device, non_blocking=True) for t in batch["gt_on_frames"]],
                "gt_off_frames": [t.to(device, non_blocking=True) for t in batch["gt_off_frames"]],
                "line_unit_spans": batch["line_unit_spans"],
                "sung_unit_indices": batch["sung_unit_indices"],
                "audio_lens_10ms": audio_lens,
            }

            with torch.no_grad():
                mag_lead = model.subband_frontend.compute_mag_stft(clean_wav)
                mag_acc = model.subband_frontend.compute_mag_stft(acc_wav)
                ideal_mask = mag_lead / (mag_lead + mag_acc + 1e-5)

                clean_teacher_h = None
                clean_teacher_front = None
                clean_teacher_aut80 = None
                need_distill = (step % args.distill_every == 0) or bool(gpu_batch["distill_only"].any().item())
                if need_distill:
                    with ema.swap(model), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        clean_aud = model.encode_audio(clean_wav, audio_lens, domain_ids=domain_ids)
                        clean_teacher_h = clean_aud["h_fused_raw"].detach()
                        if args.arch_version in ("v3", "v4"):
                            clean_teacher_front = clean_aud["front_feat_t"].detach()
                            clean_teacher_aut80 = clean_aud["h_aut_80ms"].detach()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    wav_24k=mix_wav,
                    audio_lens_10ms=audio_lens,
                    token_ids=token_ids,
                    token_mask=token_mask,
                    unit_tok_spans=batch["unit_tok_spans"],
                    jamo_ids=jamo_ids,
                    byte_ids=byte_ids,
                    byte_lens=byte_lens,
                    unit_mask=unit_mask,
                    domain_ids=domain_ids,
                    return_ctc=False,
                    return_ipa=(args.ipa_vocab_size > 0 and args.w_ipa > 0.0),
                )

            losses = criterion(
                out,
                gpu_batch,
                clean_teacher_h=clean_teacher_h,
                ideal_soft_mask=ideal_mask,
                clean_teacher_front=clean_teacher_front,
                clean_teacher_aut80=clean_teacher_aut80,
            )
            tot_loss = losses["loss"]
            if args.l2sp_lambda > 0.0:
                tot_loss = tot_loss + l2sp_reg.penalty(model)
            loss_scaled = tot_loss / float(args.grad_accum)
            if not torch.isfinite(loss_scaled):
                print(f"  [WARN] Non-finite loss at ep={epoch+1} step={step}, skipping step!", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue

            loss_scaled.backward()
            ep_loss.append(float(tot_loss.item()))

            if ((step + 1) % args.grad_accum == 0) or (step + 1 == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if opt_step < warmup_steps:
                    scale = float(opt_step + 1) / float(warmup_steps)
                else:
                    prog = (opt_step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                    scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
                set_lr_scale(optimizer, scale, base_lrs)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                if ema_slow is not None:
                    ema_slow.update(model)
                opt_step += 1

                if opt_step % 25 == 0 or opt_step == 1:
                    crf3_str = ""
                    c3p = model.get_crf3_params()
                    if c3p is not None:
                        crf3_str = f" bnv={c3p['beta_nv'].item():.2f}"
                    print(
                        f"  [S{args.stage}] ep {epoch+1}/{args.epochs} opt_step {opt_step}/{total_opt_steps} | "
                        f"loss={tot_loss.item():.3f} (3st={losses['l_3state'].item():.2f}, "
                        f"c80={losses['l_crf80'].item():.2f}, cf={losses['l_crff'].item():.2f}, "
                        f"dur={losses['l_dur'].item():.3f}, bnd={losses['l_bnd'].item():.2f}, "
                        f"voc={losses['l_vocal'].item():.2f}, dis={losses['l_distill'].item():.2f}, "
                        f"ipa={losses['l_ipa'].item():.2f}{crf3_str}) | lr_scale={scale:.2f}",
                        flush=True,
                    )

                # Mid-epoch safety snapshot & HF push so sudden Colab preemption loses minimal work
                if args.save_every_steps > 0 and opt_step % args.save_every_steps == 0:
                    mid_ck = {
                        "epoch": epoch,
                        "mid_epoch": True,
                        "opt_step": opt_step,
                        "best_medae": best_medae,
                        "best_jamendo_aae": best_jamendo_aae,
                        "model": extract_trainable_state_dict(model, cast_bf16=True),
                        "optimizer": optimizer.state_dict(),
                    }
                    torch.save(mid_ck, out_dir / "latest.pt")
                    if (not args.hf_skip_latest) and (not args.hf_metrics_only):
                        hf_sync.upload_file(
                            out_dir / "latest.pt",
                            "latest.pt",
                            f"Stage {args.stage} mid-epoch snapshot ep={epoch+1} opt_step={opt_step}",
                        )

        val_metrics = evaluate_validation(model, val_loader, device)
        dt_ep = time.perf_counter() - t_ep
        mean_l = float(np.mean(ep_loss)) if ep_loss else 0.0
        print(
            f"[Stage {args.stage} Epoch {epoch+1}/{args.epochs}] mean_loss={mean_l:.4f} ({dt_ep:.1f}s) | "
            f"VAL: {json.dumps(val_metrics, ensure_ascii=False)}",
            flush=True,
        )

        # Save compact resumable latest.pt, optional per-epoch soup snapshot & best.pt
        trainable_sd = extract_trainable_state_dict(model, cast_bf16=True)
        if args.save_epoch_ckpts:
            torch.save(
                {"epoch": epoch, "opt_step": opt_step, "val_metrics": val_metrics, "model": trainable_sd},
                out_dir / f"ep{epoch+1}.pt",
            )
            if args.ema_full:
                with ema.swap(model):
                    ema_sd = extract_trainable_state_dict(model, cast_bf16=True)
                torch.save(
                    {"epoch": epoch, "opt_step": opt_step, "val_metrics": val_metrics, "model": ema_sd},
                    out_dir / f"ep{epoch+1}_ema.pt",
                )
                if ema_slow is not None:
                    with ema_slow.swap(model):
                        ema_slow_sd = extract_trainable_state_dict(model, cast_bf16=True)
                    torch.save(
                        {"epoch": epoch, "opt_step": opt_step, "val_metrics": val_metrics, "model": ema_slow_sd},
                        out_dir / f"ep{epoch+1}_ema_slow.pt",
                    )
        latest_obj = {
            "epoch": epoch,
            "mid_epoch": False,
            "opt_step": opt_step,
            "best_medae": best_medae,
            "best_jamendo_aae": best_jamendo_aae,
            "val_metrics": val_metrics,
            "model": trainable_sd,
            "optimizer": optimizer.state_dict(),
        }
        torch.save(latest_obj, out_dir / "latest.pt")

        is_new_best = False
        cur_med = float(val_metrics.get("onset_medae_ms", 9999.0))
        if cur_med < best_medae:
            best_medae = cur_med
            is_new_best = True
            best_obj = {
                "epoch": epoch,
                "opt_step": opt_step,
                "best_medae": best_medae,
                "val_metrics": val_metrics,
                "model": trainable_sd,
            }
            torch.save(best_obj, out_dir / "best.pt")
            print(f"  --> New BEST val checkpoint saved (onset_medae_ms={best_medae} ms)", flush=True)

        # Optional periodic held-out JamendoLyrics Multi-Lang evaluation
        jam_summary = None
        run_jam = (
            args.jamendo_dir
            and pathlib.Path(args.jamendo_dir).exists()
            and (((epoch + 1) % max(1, args.jamendo_every) == 0) or (epoch + 1 == args.epochs))
        )
        if run_jam:
            try:
                from scripts.eval_jamendo import evaluate_jamendo_model

                jam_out = out_dir / f"jamendo_ep{epoch+1}.json"
                # Evaluate EMA weights when --ema-full is enabled (significantly stronger generalization!)
                if args.ema_full:
                    with ema.swap(model):
                        payload = evaluate_jamendo_model(model, tok_helper, pathlib.Path(args.jamendo_dir), device, jam_out)
                        eval_sd = extract_trainable_state_dict(model, cast_bf16=True)
                else:
                    payload = evaluate_jamendo_model(model, tok_helper, pathlib.Path(args.jamendo_dir), device, jam_out)
                    eval_sd = trainable_sd
                jam_summary = payload["summary"]
                print(f"  [JamendoLyrics Held-Out ep={epoch+1} ({'EMA' if args.ema_full else 'RAW'})] {json.dumps(jam_summary, ensure_ascii=False)}", flush=True)
                hf_sync.upload_file(jam_out, "jamendo_latest.json", f"Stage {args.stage} Jamendo eval ep={epoch+1}")
                j_aae = jam_summary.get("AAE_s")
                if j_aae is not None and float(j_aae) < best_jamendo_aae:
                    best_jamendo_aae = float(j_aae)
                    best_jam_obj = {
                        "epoch": epoch,
                        "opt_step": opt_step,
                        "val_metrics": val_metrics,
                        "jamendo_summary": jam_summary,
                        "model": eval_sd,
                    }
                    torch.save(best_jam_obj, out_dir / "best_jamendo.pt")
                    if not args.hf_metrics_only:
                        hf_sync.upload_file(
                            out_dir / "best_jamendo.pt",
                            "best_jamendo.pt",
                            f"Stage {args.stage} NEW BEST Jamendo AAE={best_jamendo_aae:.4f}s (ep={epoch+1})",
                        )
                    hf_sync.upload_file(jam_out, "jamendo_best.json", f"Stage {args.stage} best Jamendo JSON ep={epoch+1}")
            except Exception as e:
                print(f"  [WARN] JamendoLyrics eval failed at ep={epoch+1}: {e} (continuing training & HF sync!)", flush=True)

        # Log metrics & sync to HF
        log_row = {
            "stage": args.stage,
            "epoch": epoch + 1,
            "opt_step": opt_step,
            "elapsed_sec": round(dt_ep, 1),
            "mean_loss": round(mean_l, 4),
            "val": val_metrics,
            "jamendo": jam_summary,
        }
        with open(metrics_log, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(log_row, ensure_ascii=False) + "\n")

        hf_sync.upload_file(metrics_log, "metrics.jsonl", f"Stage {args.stage} metrics ep={epoch+1}")
        if (not args.hf_skip_latest) and (not args.hf_metrics_only):
            hf_sync.upload_file(out_dir / "latest.pt", "latest.pt", f"Stage {args.stage} latest ep={epoch+1}")
        if is_new_best and (not args.hf_metrics_only):
            hf_sync.upload_file(
                out_dir / "best.pt",
                "best.pt",
                f"Stage {args.stage} NEW BEST val onset_medae={best_medae}ms (ep={epoch+1})",
            )

        if is_new_best or jam_summary is not None or (epoch + 1 == args.epochs):
            msg = (
                f"✅ HyperSync-420M Stage {args.stage} Ep {epoch+1}/{args.epochs} ({dt_ep/60:.1f}m)\n"
                f"Loss={mean_l:.3f} | Val Onset MedAE={val_metrics.get('onset_medae_ms')}ms "
                f"Offset={val_metrics.get('offset_medae_ms')}ms PCO@100={val_metrics.get('pco_100ms_pct')}% "
                f"MetaSkip={val_metrics.get('meta_skip_recall_pct')}%"
            )
            if jam_summary:
                msg += (
                    f"\n🌍 JamendoLyrics(79首直出): AAE={jam_summary.get('AAE_s')}s "
                    f"MedAE={jam_summary.get('MedAE_ms')}ms PCO@300={jam_summary.get('PCO_300ms_pct')}% "
                    f"0ms={jam_summary.get('zero_dur_total')}"
                )
            send_telegram(msg, enabled=args.tg_notify)

    print(f"=== Stage {args.stage} Training Complete! Best val MedAE={best_medae}ms, Best Jamendo AAE={best_jamendo_aae}s ===", flush=True)


if __name__ == "__main__":
    main()
