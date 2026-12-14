"""End-to-end single-command inference for HyperSync-420M.

Takes ANY raw polyphonic audio (MP3/FLAC/WAV) + raw plain-text lyrics (even containing
metadata lines like '作词：方文山', '[Chorus]', or mixed CN/EN/JA/KO text) and outputs
10ms word/character timestamps in JSON and Enhanced LRC format in < 0.5s on RTX 4080S.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio

PROJ_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_DIR))

from hypersync.decoder import decode_full_song
from hypersync.model import HyperSync420M
from hypersync.text_encoder import PrunedQwen3TokenizerHelper, split_lyrics_to_units


def load_mono_24k(path: pathlib.Path) -> torch.Tensor:
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.mean(axis=1))
    except Exception:
        try:
            wav, sr = torchaudio.load(str(path))
            wav = wav.mean(dim=0)
        except Exception:
            import subprocess
            raw = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-ar", "24000", "-ac", "1", "-"]
            )
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy())
    if sr != 24000:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, 24000).squeeze(0)
    return wav


def load_audio_24k_auto(path: pathlib.Path, stereo: bool = False) -> torch.Tensor:
    """Load 24kHz audio; preserves true stereo [2, L] when stereo=True and file has >=2 channels."""
    if not stereo:
        return load_mono_24k(path)
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if data.shape[1] >= 2:
            wav = torch.from_numpy(data[:, :2].T.copy())  # [2, L]
        else:
            wav = torch.from_numpy(data[:, 0].copy())     # [L]
    except Exception:
        try:
            wav, sr = torchaudio.load(str(path))
            wav = wav[:2].contiguous() if wav.shape[0] >= 2 else wav[0].contiguous()
        except Exception:
            import subprocess
            raw = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-ar", "24000", "-ac", "2", "-"]
            )
            arr = np.frombuffer(raw, dtype=np.float32).copy()
            return torch.from_numpy(arr.reshape(-1, 2).T.copy())
    if sr != 24000:
        if wav.ndim == 2:
            wav = torchaudio.functional.resample(wav, sr, 24000)
        else:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, 24000).squeeze(0)
    return wav


def format_lrc_ts(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def align_song(
    model: HyperSync420M,
    tok_helper: PrunedQwen3TokenizerHelper,
    audio_path: pathlib.Path,
    lyrics_lines: list[str],
    device: torch.device,
    decoder_kwargs: dict | None = None,
    syllabify: bool = True,
) -> dict:
    t0 = time.perf_counter()
    use_stereo = str(getattr(model, "arch_version", "v2")).lower() in ("v3", "v4")
    wav = load_audio_24k_auto(audio_path, stereo=use_stereo)
    wav = wav / (torch.sqrt((wav * wav).mean() + 1e-8)) * 0.1
    parsed = split_lyrics_to_units(lyrics_lines, syllabify=syllabify)
    enc = tok_helper.encode_units(parsed)

    wav_b = wav.unsqueeze(0).to(device)
    T = wav.shape[-1] // 240 + 1
    audio_lens = torch.tensor([T], dtype=torch.long, device=device)
    token_ids = enc["token_ids"].unsqueeze(0).to(device)
    token_mask = torch.ones_like(token_ids, dtype=torch.bool)
    jamo_ids = enc["jamo_ids"].unsqueeze(0).to(device)
    byte_ids = enc["byte_ids"].unsqueeze(0).to(device)
    byte_lens = enc["byte_lens"].unsqueeze(0).to(device)
    unit_mask = torch.ones((1, len(parsed.units)), dtype=torch.bool, device=device)
    domain_ids = torch.zeros((1,), dtype=torch.long, device=device)  # <exact_10ms>

    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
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

    dec_extra = dict(decoder_kwargs or {})
    if str(getattr(model, "arch_version", "v2")).lower() == "v4":
        dec_extra.setdefault("stage1_fusion_mode", "m80")
        dec_extra.setdefault("use_fb_islands", False)
        dec_extra.setdefault("use_multi_corridor", False)
        dec_extra.setdefault("stage15_reanchor", False)
        dec_extra.setdefault("beta_stage1", 0.40)
        dec_extra.setdefault("band_radius_frames", 120)
    if "m_80ms" in out and "m_80ms" not in dec_extra:
        aL = int(out["aut_lens"][0].item())
        dec_extra["m_80ms"] = out["m_80ms"][0, :aL].cpu().numpy()
        dec_extra["p_vocal_80"] = torch.sigmoid(out["vocal_80_logit"][0, :aL]).cpu().numpy()
    if "crf3_params" in out and "beta_nv" not in dec_extra:
        dec_extra["beta_nv"] = float(out["crf3_params"]["beta_nv"].item())
        dec_extra.setdefault("gamma1", float(0.5 * (out["crf3_params"]["gamma_on"].item() + out["crf3_params"]["gamma_off"].item())))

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

    out_lines = []
    use_word_merge = (
        parsed.words is not None
        and parsed.word_unit_spans is not None
        and parsed.line_word_spans is not None
    )
    for li, (s_u, e_u) in enumerate(parsed.line_unit_spans):
        line_words = []
        if use_word_merge:
            s_w, e_w = parsed.line_word_spans[li]
            for wi in range(s_w, e_w):
                wu_s, wu_e = parsed.word_unit_spans[wi]
                syl_items = []
                for u in range(wu_s, wu_e):
                    au = aligned[u]
                    syl_items.append(
                        {
                            "text": parsed.units[u].text,
                            "start": au.start_sec,
                            "end": au.end_sec,
                            "skipped": au.skipped,
                            "confidence": round(au.confidence, 3),
                        }
                    )
                active_syls = [x for x in syl_items if not x["skipped"]]
                if not active_syls:
                    w_entry = {
                        "text": parsed.words[wi].text,
                        "start": 0.0,
                        "end": 0.0,
                        "skipped": True,
                        "confidence": 0.0,
                    }
                else:
                    w_entry = {
                        "text": parsed.words[wi].text,
                        "start": active_syls[0]["start"],
                        "end": active_syls[-1]["end"],
                        "skipped": False,
                        "confidence": round(float(np.mean([x["confidence"] for x in active_syls])), 3),
                    }
                if len(syl_items) > 1:
                    w_entry["syllables"] = syl_items
                line_words.append(w_entry)
        else:
            for u in range(s_u, e_u):
                au = aligned[u]
                line_words.append(
                    {
                        "text": parsed.units[u].text,
                        "start": au.start_sec,
                        "end": au.end_sec,
                        "skipped": au.skipped,
                        "confidence": round(au.confidence, 3),
                    }
                )
        sung = [w for w in line_words if not w["skipped"]]
        out_lines.append(
            {
                "text": parsed.lines[li],
                "skipped": len(sung) == 0,
                "start": sung[0]["start"] if sung else None,
                "end": sung[-1]["end"] if sung else None,
                "words": line_words,
            }
        )

    return {
        "audio": str(audio_path),
        "duration_sec": round(wav.shape[-1] / 24000.0, 3),
        "gpu_ms": round((t_gpu - t0) * 1000, 1),
        "decode_ms": round((t_end - t_gpu) * 1000, 1),
        "total_ms": round((t_end - t0) * 1000, 1),
        "lines": out_lines,
    }


from hypersync.exporters import format_ass, format_enhanced_lrc, format_srt, format_ttml


def parse_lrc_lines_and_hints(raw_lines: list[str]) -> tuple[list[str], list[tuple[float, float] | None] | None]:
    """Parse optional LRC timestamps (`[mm:ss.xx]text`) into (clean_lines, line_time_hints).
    If no line carries an LRC timestamp, returns (raw_lines, None) for pure blind alignment.
    """
    import re
    ts_re = re.compile(r"^\s*\[(\d{1,2}):(\d{2}(?:\.\d+)?)\]\s*(.*)$")
    parsed_entries = []
    has_any_ts = False
    for ln in raw_lines:
        m = ts_re.match(ln)
        if m:
            t_sec = int(m.group(1)) * 60.0 + float(m.group(2))
            txt = m.group(3).strip()
            if txt:
                parsed_entries.append((txt, t_sec))
                has_any_ts = True
        elif ln.strip():
            parsed_entries.append((ln.strip(), None))
    if not has_any_ts:
        return raw_lines, None
    clean_lines = [x[0] for x in parsed_entries]
    hints: list[tuple[float, float] | None] = []
    for i, (_, ts) in enumerate(parsed_entries):
        if ts is None:
            hints.append(None)
            continue
        nxt_ts = None
        for j in range(i + 1, len(parsed_entries)):
            if parsed_entries[j][1] is not None and parsed_entries[j][1] > ts + 0.1:
                nxt_ts = parsed_entries[j][1]
                break
        te = min(nxt_ts, ts + 12.0) if nxt_ts is not None else (ts + 6.0)
        hints.append((ts, max(te, ts + 0.4)))
    return clean_lines, hints


def main():
    parser = argparse.ArgumentParser(description="HyperSync-420M zero-separation 10ms lyrics & speech aligner")
    parser.add_argument("--audio", required=True, help="Input audio file (FLAC/MP3/WAV/M4A)")
    parser.add_argument("--lyrics", required=True, help="Plain text lyrics (.txt) or line-timed .lrc file")
    parser.add_argument("--model-dir", default="HyperAGI/HyperSync-420M", help="Local standalone model dir or Hugging Face repo ID")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="Model weight precision")
    parser.add_argument("--ckpt", default=None, help="Optional dev checkpoint override (requires --extracted-dir & --tokenizer-dir)")
    parser.add_argument("--arch-version", default="v4", help="Architecture version when loading dev --ckpt (default: v4)")
    parser.add_argument("--extracted-dir", default=str(PROJ_DIR / "weights" / "qwen3_extracted"))
    parser.add_argument("--tokenizer-dir", default=None)
    parser.add_argument("--adaptive-beta", action="store_true", help="Enable song-adaptive non-vocal prior calibration")
    parser.add_argument("--out-json", default=None, help="Output JSON timestamps path")
    parser.add_argument("--out-lrc", default=None, help="Output Enhanced Word-by-Word LRC path")
    parser.add_argument("--out-ass", default=None, help="Output Karaoke ASS subtitle path")
    parser.add_argument("--out-ttml", default=None, help="Output Word-by-Word TTML path")
    parser.add_argument("--out-srt", default=None, help="Output line-level SRT subtitle path")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype_map = {"auto": None, "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if args.ckpt:
        extracted_dir = pathlib.Path(args.extracted_dir)
        tok_dir = pathlib.Path(args.tokenizer_dir) if args.tokenizer_dir else (extracted_dir / "tokenizer")
        tok_helper = PrunedQwen3TokenizerHelper(tok_dir, extracted_dir / "vocab_map.json")
        model = HyperSync420M(
            extracted_dir=extracted_dir, load_pretrained=True, enable_ctc_head=False, arch_version=args.arch_version
        ).to(device)
        ck = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        if dtype_map[args.dtype] is not None:
            model.to(dtype=dtype_map[args.dtype])
            model.resampler_24_to_16.float()
        model.eval()
    else:
        model, tok_helper = HyperSync420M.from_pretrained(args.model_dir, device=device, dtype=dtype_map[args.dtype])

    raw_lines = pathlib.Path(args.lyrics).read_text(encoding="utf-8").splitlines()
    lines, lrc_hints = parse_lrc_lines_and_hints(raw_lines)
    dec_kw = {}
    if args.adaptive_beta:
        dec_kw["adaptive_beta"] = True
    if lrc_hints is not None:
        dec_kw["line_onset_hints"] = [None if h is None else float(h[0]) for h in lrc_hints]
        dec_kw["lrc_mode"] = "asymmetric"
    res = align_song(model, tok_helper, pathlib.Path(args.audio), lines, device, decoder_kwargs=dec_kw or None)
    if args.out_json:
        p = pathlib.Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_lrc:
        p = pathlib.Path(args.out_lrc)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(format_enhanced_lrc(res), encoding="utf-8")
    if args.out_ass:
        p = pathlib.Path(args.out_ass)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(format_ass(res, title=pathlib.Path(args.audio).stem), encoding="utf-8")
    if args.out_ttml:
        p = pathlib.Path(args.out_ttml)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(format_ttml(res), encoding="utf-8")
    if args.out_srt:
        p = pathlib.Path(args.out_srt)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(format_srt(res), encoding="utf-8")
    print(f"Aligned {res['duration_sec']}s audio in {res['total_ms']}ms (GPU {res['gpu_ms']}ms + Decode {res['decode_ms']}ms)")


if __name__ == "__main__":
    main()
