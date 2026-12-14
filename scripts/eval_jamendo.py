"""Official JamendoLyrics Multi-Lang & EN polyphonic full-song benchmark evaluator.

Strictly evaluates HyperSync-420M zero-separation, full-song direct alignment against
international MIR metrics:
  - AAE (MAE) & MedAE for BOTH Onset and Offset
  - PCO@50ms, PCO@100ms, PCO@200ms, PCO@300ms
  - Per-language breakdown (English, French, German, Spanish)
  - Zero-duration (0ms) collapse count & wrong-skip rate

Handles the exact official JamendoLyrics file format:
  - annotations/words/<stem>.csv: columns (word_start, word_end, line_end)
  - lyrics/<stem>.words.txt: 1 word per line, 1-to-1 aligned with CSV rows!
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import sys
import time
from collections import defaultdict
from typing import List, Tuple

import numpy as np
import torch

PROJ_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from hypersync.decoder import decode_full_song
from hypersync.model import HyperSync420M
from hypersync.text_encoder import (
    UNIT_RE,
    LyricsUnit,
    ParsedLyrics,
    PrunedQwen3TokenizerHelper,
    syllabify_word,
)
from hypersync.dataset import load_audio_24k_stereo
from scripts.infer_align import load_mono_24k


def load_jamendo_song_gt(word_csv: pathlib.Path, words_txt: pathlib.Path) -> Tuple[List[dict], List[Tuple[int, int]]]:
    """Load exact 1-to-1 word timestamps + line spans from JamendoLyrics official files."""
    raw_words = [ln.strip() for ln in words_txt.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    rows = []
    with open(word_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                s = float(row["word_start"])
                e = float(row["word_end"])
            except (KeyError, ValueError, TypeError):
                continue
            le_raw = str(row.get("line_end", "nan")).strip().lower()
            is_line_end = le_raw not in ("", "nan", "none")
            rows.append((s, e, is_line_end))

    n = min(len(raw_words), len(rows))
    words: List[dict] = []
    line_word_spans: List[Tuple[int, int]] = []
    line_start = 0
    for i in range(n):
        s, e, is_le = rows[i]
        words.append({"text": raw_words[i], "start": s, "end": e})
        if is_le or i == n - 1:
            line_word_spans.append((line_start, i + 1))
            line_start = i + 1
    return words, line_word_spans


@torch.no_grad()
def align_jamendo_song(
    model: HyperSync420M,
    tok_helper: PrunedQwen3TokenizerHelper,
    audio_path: pathlib.Path,
    gt_words: List[dict],
    line_word_spans: List[Tuple[int, int]],
    device: torch.device,
    syllabify: bool = True,
    decoder_kwargs: dict | None = None,
) -> dict:
    """Align raw Jamendo MP3 directly (0 separation, 0 timestamps) preserving strict 1-to-1 word mapping."""
    t0 = time.perf_counter()
    use_stereo = str(getattr(model, "arch_version", "v2")).lower() in ("v3", "v4")
    if use_stereo:
        try:
            wav = load_audio_24k_stereo(audio_path)  # [2, L]
        except Exception:
            m = load_mono_24k(audio_path)
            wav = torch.stack([m, m], dim=0)
    else:
        wav = load_mono_24k(audio_path)
    wav = wav / (torch.sqrt((wav * wav).mean() + 1e-8)) * 0.1

    # Build ParsedLyrics keeping exact mapping gt_word_idx -> [unit_start, unit_end)
    lines_txt: List[str] = []
    units: List[LyricsUnit] = []
    line_unit_spans: List[Tuple[int, int]] = []
    line_meta_prior: List[float] = []
    word_to_unit_span: List[Tuple[int, int]] = []

    for li, (ws, we) in enumerate(line_word_spans):
        su_line = len(units)
        for wi in range(ws, we):
            wtxt = gt_words[wi]["text"]
            su_w = len(units)
            ms = list(UNIT_RE.finditer(wtxt))
            if ms:
                for m in ms:
                    tok = m.group(0)
                    pieces = syllabify_word(tok) if syllabify else [(tok, 0, len(tok))]
                    for stxt, rs, re_ in pieces:
                        units.append(LyricsUnit(stxt, li, m.start() + rs, m.start() + re_, word_idx=wi))
            else:
                units.append(LyricsUnit(wtxt, li, 0, len(wtxt), word_idx=wi))
            word_to_unit_span.append((su_w, len(units)))
        eu_line = len(units)
        lines_txt.append(" ".join(gt_words[wi]["text"] for wi in range(ws, we)))
        line_unit_spans.append((su_line, eu_line))
        line_meta_prior.append(0.02)

    parsed = ParsedLyrics(
        lines=lines_txt,
        units=units,
        line_unit_spans=line_unit_spans,
        line_meta_prior=line_meta_prior,
    )
    enc = tok_helper.encode_units(parsed)

    wav_b = wav.unsqueeze(0).to(device)
    T = wav.shape[-1] // 240 + 1
    audio_lens = torch.tensor([T], dtype=torch.long, device=device)
    token_ids = enc["token_ids"].unsqueeze(0).to(device)
    token_mask = torch.ones_like(token_ids, dtype=torch.bool)
    jamo_ids = enc["jamo_ids"].unsqueeze(0).to(device)
    byte_ids = enc["byte_ids"].unsqueeze(0).to(device)
    byte_lens = enc["byte_lens"].unsqueeze(0).to(device)
    unit_mask = torch.ones((1, len(units)), dtype=torch.bool, device=device)
    domain_ids = torch.zeros((1,), dtype=torch.long, device=device)

    model.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(
            wav_24k=wav_b,
            audio_lens_10ms=audio_lens,
            token_ids=token_ids,
            token_mask=token_mask,
            unit_tok_spans=[enc["unit_tok_spans"]],
            jamo_ids=jamo_ids,
            byte_ids=byte_ids,
            byte_lens=byte_lens,
            unit_mask=unit_mask,
            domain_ids=domain_ids,
            return_ctc=False,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_gpu = time.perf_counter()

    dec_extra = {}
    if "m_80ms" in out:
        aL = int(out["aut_lens"][0].item())
        dec_extra["m_80ms"] = out["m_80ms"][0, :aL].cpu().numpy()
        dec_extra["p_vocal_80"] = torch.sigmoid(out["vocal_80_logit"][0, :aL]).cpu().numpy()
    if "crf3_params" in out:
        dec_extra["beta_nv"] = float(out["crf3_params"]["beta_nv"].item())
        dec_extra["gamma1"] = float(0.5 * (out["crf3_params"]["gamma_on"].item() + out["crf3_params"]["gamma_off"].item()))
    if decoder_kwargs:
        dec_extra.update(decoder_kwargs)

    aligned = decode_full_song(
        m_on=out["m_on"][0, :T].cpu().numpy(),
        m_sus=out["m_sus"][0, :T].cpu().numpy(),
        m_off=out["m_off"][0, :T].cpu().numpy(),
        b_on=torch.sigmoid(out["bnd_on_logit"][0, :T]).cpu().numpy(),
        b_off=torch.sigmoid(out["bnd_off_logit"][0, :T]).cpu().numpy(),
        p_vocal=torch.sigmoid(out["vocal_logit"][0, :T]).cpu().numpy(),
        vg_score=out["vg_score"][0, :T].cpu().numpy(),
        delta_on=out["delta_on"][0, :T].cpu().numpy(),
        delta_off=out["delta_off"][0, :T].cpu().numpy(),
        line_unit_spans=parsed.line_unit_spans,
        line_meta_prior=np.array(parsed.line_meta_prior, dtype=np.float32),
        **dec_extra,
    )
    t_end = time.perf_counter()

    # Map unit spans back 1-to-1 to GT words
    pred_words = []
    for su, eu in word_to_unit_span:
        active = [aligned[u] for u in range(su, eu) if not aligned[u].skipped]
        if not active:
            pred_words.append({"start": 0.0, "end": 0.0, "skipped": True})
        else:
            pred_words.append({"start": active[0].start_sec, "end": active[-1].end_sec, "skipped": False})

    return {
        "pred_words": pred_words,
        "duration_sec": round(wav.shape[-1] / 24000.0, 2),
        "gpu_ms": round((t_gpu - t0) * 1000, 1),
        "decode_ms": round((t_end - t_gpu) * 1000, 1),
        "total_ms": round((t_end - t0) * 1000, 1),
    }


def evaluate_jamendo_model(
    model: HyperSync420M,
    tok_helper: PrunedQwen3TokenizerHelper,
    jamendo_dir: pathlib.Path,
    device: torch.device,
    out_json: pathlib.Path | None = None,
    decoder_kwargs: dict | None = None,
) -> dict:
    meta_csv = jamendo_dir / "JamendoLyrics.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(f"Missing {meta_csv}")

    with open(meta_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    per_song = []
    all_on_errs: List[float] = []
    all_off_errs: List[float] = []
    by_lang_on: dict[str, List[float]] = defaultdict(list)
    all_zero_durs = 0
    total_words = 0
    skipped_words = 0

    for row in rows:
        fp_name = row["Filepath"]
        stem = pathlib.Path(fp_name).stem
        lang = row.get("Language", "Unknown")
        mp3s = [p for p in jamendo_dir.rglob(fp_name) if p.is_file() and p.stat().st_size > 10000]
        if not mp3s:
            continue
        mp3_path = max(mp3s, key=lambda p: p.stat().st_size)
        word_csv = jamendo_dir / "annotations" / "words" / f"{stem}.csv"
        words_txt = jamendo_dir / "lyrics" / f"{stem}.words.txt"
        if not word_csv.exists() or not words_txt.exists():
            continue

        gt_words, line_word_spans = load_jamendo_song_gt(word_csv, words_txt)
        if not gt_words:
            continue

        res = align_jamendo_song(
            model, tok_helper, mp3_path, gt_words, line_word_spans, device, decoder_kwargs=decoder_kwargs
        )
        pred_words = res["pred_words"]

        on_errs, off_errs = [], []
        z_cnt = 0
        s_skip = 0
        for p, g in zip(pred_words, gt_words):
            total_words += 1
            if p["skipped"]:
                skipped_words += 1
                s_skip += 1
                continue
            if (p["end"] - p["start"]) < 0.009:
                z_cnt += 1
            on_errs.append(abs(p["start"] - g["start"]))
            off_errs.append(abs(p["end"] - g["end"]))

        if not on_errs:
            continue
        all_on_errs.extend(on_errs)
        all_off_errs.extend(off_errs)
        by_lang_on[lang].extend(on_errs)
        all_zero_durs += z_cnt
        per_song.append(
            {
                "title": row.get("Title", stem),
                "language": lang,
                "duration_sec": res["duration_sec"],
                "n_words": len(gt_words),
                "skipped": s_skip,
                "aae_s": round(float(np.mean(on_errs)), 4),
                "medae_ms": round(float(np.median(on_errs) * 1000), 1),
                "offset_medae_ms": round(float(np.median(off_errs) * 1000), 1),
                "pco_100ms": round(float(np.mean([e <= 0.1 for e in on_errs]) * 100), 1),
                "pco_300ms": round(float(np.mean([e <= 0.3 for e in on_errs]) * 100), 1),
                "zero_dur": z_cnt,
                "total_ms": res["total_ms"],
            }
        )

    on_arr = np.array(all_on_errs, dtype=np.float64)
    off_arr = np.array(all_off_errs, dtype=np.float64)
    lang_summary = {}
    for lg, es in sorted(by_lang_on.items()):
        a = np.array(es, dtype=np.float64)
        lang_summary[lg] = {
            "n_words": int(len(a)),
            "AAE_s": round(float(a.mean()), 4),
            "MedAE_ms": round(float(np.median(a) * 1000), 1),
            "PCO_300ms_pct": round(float((a <= 0.3).mean() * 100), 1),
        }

    summary = {
        "n_songs": len(per_song),
        "n_words": int(len(on_arr)),
        "wrong_skip_pct": round(skipped_words / max(total_words, 1) * 100.0, 2),
        "AAE_s": round(float(on_arr.mean()), 4) if len(on_arr) else None,
        "Macro_AAE_s": round(float(np.mean([s["aae_s"] for s in per_song])), 4) if per_song else None,
        "Median_Song_AAE_s": round(float(np.median([s["aae_s"] for s in per_song])), 4) if per_song else None,
        "MedAE_ms": round(float(np.median(on_arr) * 1000), 1) if len(on_arr) else None,
        "Offset_AAE_s": round(float(off_arr.mean()), 4) if len(off_arr) else None,
        "Offset_MedAE_ms": round(float(np.median(off_arr) * 1000), 1) if len(off_arr) else None,
        "PCO_50ms_pct": round(float((on_arr <= 0.05).mean() * 100), 1) if len(on_arr) else None,
        "PCO_100ms_pct": round(float((on_arr <= 0.1).mean() * 100), 1) if len(on_arr) else None,
        "PCO_200ms_pct": round(float((on_arr <= 0.2).mean() * 100), 1) if len(on_arr) else None,
        "PCO_300ms_pct": round(float((on_arr <= 0.3).mean() * 100), 1) if len(on_arr) else None,
        "Macro_PCO_300ms_pct": round(float(np.mean([s["pco_300ms"] for s in per_song])), 1) if per_song else None,
        "zero_dur_total": int(all_zero_durs),
        "mean_total_ms": round(float(np.mean([s["total_ms"] for s in per_song])), 1) if per_song else None,
        "by_language": lang_summary,
    }
    payload = {"summary": summary, "per_song": per_song}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jamendo-dir", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--arch-version", choices=["v2", "v3", "v4"], default="v2")
    parser.add_argument("--extracted-dir", default=str(PROJ_DIR / "weights" / "qwen3_extracted"))
    parser.add_argument("--tokenizer-dir", default=os.environ.get("QWEN3_FA_DIR", "weights/qwen3_raw"))
    parser.add_argument("--out-json", default=str(PROJ_DIR / "eval_jamendo_results.json"))
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    extracted_dir = pathlib.Path(args.extracted_dir)
    tok_helper = PrunedQwen3TokenizerHelper(pathlib.Path(args.tokenizer_dir), extracted_dir / "vocab_map.json")
    model = HyperSync420M(
        extracted_dir=extracted_dir,
        load_pretrained=True,
        enable_ctc_head=False,
        arch_version=args.arch_version,
    ).to(device)
    if args.ckpt.endswith(".safetensors"):
        from safetensors.torch import load_file as load_sf
        sd = load_sf(args.ckpt)
    else:
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        sd = ck["model"] if "model" in ck else ck
    model.load_state_dict(sd, strict=False)
    model.eval()

    payload = evaluate_jamendo_model(
        model, tok_helper, pathlib.Path(args.jamendo_dir), device, pathlib.Path(args.out_json)
    )
    print("=== JamendoLyrics Multi-Lang Summary ===", json.dumps(payload["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
