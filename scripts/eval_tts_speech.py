"""Rigorous TTS & Speech Forced Alignment Benchmark:
Tests HyperSync-420M (singing-trained v1 best_jamendo.pt) vs Qwen3-ForcedAligner-0.6B
against Microsoft Azure Neural TTS (edge-tts) native WordBoundary timestamps across:
  1. Mandarin Chinese narration TTS (clean)
  2. Fast Mandarin TTS (+25% rate) mixed with background music (BGM)
  3. English natural narration TTS (with multi-syllable words)
  4. Chinese-English code-switched tech narration TTS
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
import time

import edge_tts
import numpy as np
import soundfile as sf
import torch

PROJ = pathlib.Path(__file__).resolve().parent.parent
LAB = pathlib.Path(os.environ.get("ALIGN_LAB_DIR", str(pathlib.Path(__file__).resolve().parent.parent.parent / "lyrics-align-lab")))
OUT_DIR = pathlib.Path(os.environ.get("TTS_EVAL_DIR", str(pathlib.Path(__file__).resolve().parent.parent / "logs" / "tts_eval")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJ))

from hypersync.dataset import synthesize_fallback_accompaniment
from hypersync.model import HyperSync420M
from hypersync.text_encoder import UNIT_RE, PrunedQwen3TokenizerHelper
from scripts.infer_align import align_song, load_mono_24k

TEST_CASES = [
    {
        "name": "zh_clean_narration",
        "voice": "zh-CN-XiaoxiaoNeural",
        "rate": "+0%",
        "lang_qwen": "Chinese",
        "add_bgm": False,
        "text": (
            "大家好，欢迎收看今天的科技评测。"
            "在人工智能语音处理领域，精确到十毫秒级别的时间戳对齐一直是一项非常具有挑战性的任务。"
            "无论是短视频自动字幕，还是有声书逐字高亮，都需要模型稳定输出每个字的起止时间，绝不能出现漂移或者零毫秒塌缩。"
        ),
    },
    {
        "name": "zh_fast_with_bgm",
        "voice": "zh-CN-YunxiNeural",
        "rate": "+25%",
        "lang_qwen": "Chinese",
        "add_bgm": True,
        "text": (
            "注意听这段带有背景音乐的快语速口播测试。"
            "很多传统对齐工具一遇到鼓点和配乐就会瞬间跑偏，甚至把整句话吸到静音间奏里。"
            "今天我们来实测一下专门针对歌声训练的模型，在普通快速口播带配乐的场景下到底还能不能稳稳咬住每一个字。"
        ),
    },
    {
        "name": "en_clean_narration",
        "voice": "en-US-AriaNeural",
        "rate": "+0%",
        "lang_qwen": "English",
        "add_bgm": False,
        "text": (
            "Welcome to our benchmark evaluation for multilingual forced alignment. "
            "Accurate word timestamps are essential for interactive subtitles, pronunciation feedback, and video editing. "
            "Today we measure whether a neural singing aligner generalizes seamlessly to natural English speech with multisyllabic vocabulary."
        ),
    },
    {
        "name": "zh_en_codeswitch",
        "voice": "zh-CN-XiaoxiaoNeural",
        "rate": "+0%",
        "lang_qwen": "Chinese",
        "add_bgm": False,
        "text": (
            "今天我们来实测 HyperSync 模型在 Transformer 架构下的表现。"
            "它不需要外挂 Python 字典，就能同时对齐中文和 English 混读句子，"
            "在 RTX 4080 显卡上几乎可以瞬间完成整段音频的精准定位。"
        ),
    },
]


async def synth_case(case: dict) -> tuple[pathlib.Path, list[dict]]:
    mp3_path = OUT_DIR / f"{case['name']}.mp3"
    wav_path = OUT_DIR / f"{case['name']}.wav"
    wb_path = OUT_DIR / f"{case['name']}_wb.json"

    comm = edge_tts.Communicate(case["text"], voice=case["voice"], rate=case["rate"], boundary="WordBoundary")
    boundaries = []
    with open(mp3_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                # Azure ticks are in 100-nanosecond units -> divide by 1e7 for seconds
                s = chunk["offset"] / 1e7
                e = (chunk["offset"] + chunk["duration"]) / 1e7
                boundaries.append({"text": chunk["text"], "start": round(s, 4), "end": round(e, 4)})

    wav = load_mono_24k(mp3_path)
    if case["add_bgm"]:
        # Add 2.0s leading BGM intro + continuous -10dB BGM bed to test BGM resilience on speech!
        lead = int(2.0 * 24000)
        wav = torch.nn.functional.pad(wav, (lead, int(1.0 * 24000)))
        acc = synthesize_fallback_accompaniment(wav.shape[-1], sr=24000)
        w_rms = torch.sqrt((wav * wav).mean() + 1e-8)
        a_rms = torch.sqrt((acc * acc).mean() + 1e-8)
        wav = wav + acc * (w_rms / a_rms / (10.0 ** (8.0 / 20.0)))
        wav = wav / wav.abs().max().clamp(min=1e-4) * 0.9
        for b in boundaries:
            b["start"] = round(b["start"] + 2.0, 4)
            b["end"] = round(b["end"] + 2.0, 4)

    sf.write(str(wav_path), wav.numpy(), 24000)
    wb_path.write_text(json.dumps(boundaries, ensure_ascii=False, indent=2), encoding="utf-8")
    return wav_path, boundaries


def expand_boundaries_to_units(boundaries: list[dict]) -> list[dict]:
    """Expand Azure WordBoundary (which groups 2-char Chinese words) to exact UNIT_RE tokens."""
    units = []
    for b in boundaries:
        toks = [m.group(0) for m in UNIT_RE.finditer(b["text"])]
        if not toks:
            continue
        if len(toks) == 1:
            units.append({"tok": toks[0], "start": b["start"], "end": b["end"], "is_word_start": True, "is_word_end": True})
        else:
            dur = max(0.02, b["end"] - b["start"]) / len(toks)
            for i, tk in enumerate(toks):
                units.append({
                    "tok": tk,
                    "start": b["start"] + i * dur,
                    "end": b["start"] + (i + 1) * dur,
                    "is_word_start": (i == 0),
                    "is_word_end": (i == len(toks) - 1),
                })
    return units


def score_against_wb(name: str, preds: list[dict], gt_units: list[dict], total_ms: float):
    # Match strictly on exact word-boundary start/end points (where Azure GT is 100% exact, not interpolated!)
    n = min(len(preds), len(gt_units))
    all_on, exact_wb_on, exact_wb_off, signed_wb = [], [], [], []
    skips, zeros = 0, 0
    for p, g in zip(preds[:n], gt_units[:n]):
        if p.get("skipped", False):
            skips += 1
            continue
        if (p["end"] - p["start"]) < 0.009:
            zeros += 1
        err_on = abs(p["start"] - g["start"]) * 1000.0
        all_on.append(err_on)
        if g["is_word_start"]:
            exact_wb_on.append(err_on)
            signed_wb.append((p["start"] - g["start"]) * 1000.0)
        if g["is_word_end"]:
            exact_wb_off.append(abs(p["end"] - g["end"]) * 1000.0)

    ew_on = np.array(exact_wb_on)
    ew_off = np.array(exact_wb_off)
    s_a = np.array(signed_wb)
    bias = float(np.median(s_a)) if len(s_a) else 0.0
    deb = np.abs(s_a - bias)
    print(
        f"  [{name:22s} | {total_ms:5.0f}ms] n={n:3d} wb={len(ew_on):2d} skip={skips} zero={zeros} | "
        f"WB_OnMAE={ew_on.mean():5.1f}ms Med={np.median(ew_on):4.1f}ms Max={ew_on.max():5.0f}ms | "
        f"WB_OffMed={np.median(ew_off):4.1f}ms | "
        f"Debias({bias:+5.1f}ms) <=50ms={np.mean(deb<=50)*100:4.1f}% <=100ms={np.mean(deb<=100)*100:4.1f}%",
        flush=True,
    )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(PROJ / "checkpoints" / "v2_final" / "best_jamendo.pt"))
    parser.add_argument("--arch-version", choices=["v2", "v3", "v4"], default="v2")
    parser.add_argument("--no-syllabify", action="store_true")
    parser.add_argument("--skip-qwen", action="store_true")
    args = parser.parse_args()

    print("=== [1/3] Synthesizing/Loading 4 Neural TTS cases via edge-tts (with exact WordBoundary GT) ===", flush=True)
    synthed = []
    for c in TEST_CASES:
        wav_p = OUT_DIR / f"{c['name']}.wav"
        wb_p = OUT_DIR / f"{c['name']}_wb.json"
        if wav_p.exists() and wb_p.exists():
            wb = json.loads(wb_p.read_text(encoding="utf-8"))
        else:
            wav_p, wb = await synth_case(c)
        units = expand_boundaries_to_units(wb)
        synthed.append((c, wav_p, wb, units))
        print(f"  Ready {c['name']}: {len(wb)} Azure word boundaries -> {len(units)} units", flush=True)

    device = torch.device("cuda:0")

    print(f"\n=== [2/3] Running HyperSync-420M ({args.ckpt}, syllabify={not args.no_syllabify}) ===", flush=True)
    ext_dir = PROJ / "weights" / "qwen3_extracted"
    tok_dir = LAB / "models" / "Qwen3-ForcedAligner-0.6B"
    tok_helper = PrunedQwen3TokenizerHelper(tok_dir, ext_dir / "vocab_map.json")
    hs_model = HyperSync420M(extracted_dir=ext_dir, load_pretrained=True, enable_ctc_head=False, arch_version=args.arch_version).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    hs_model.load_state_dict(ck["model"], strict=False)
    hs_model.eval()

    dec_kw = dict(ck.get("best_decoder_kwargs") or {})
    hs_results = {}
    for c, wav_p, wb, gt_units in synthed:
        res = align_song(
            hs_model, tok_helper, wav_p, [c["text"]], device,
            decoder_kwargs=dec_kw if dec_kw else None,
            syllabify=(not args.no_syllabify),
        )
        preds = [w for l in res["lines"] for w in l["words"]]
        hs_results[c["name"]] = (preds, res["total_ms"])
        print(f"\n--- Case: {c['name']} (dur={res['duration_sec']}s, add_bgm={c['add_bgm']}) ---")
        score_against_wb("HyperSync-420M", preds, gt_units, res["total_ms"])

    if args.skip_qwen:
        return

    del hs_model
    torch.cuda.empty_cache()

    print("\n=== [3/3] Running Qwen3-ForcedAligner-0.6B (official 918M speech aligner baseline!) ===", flush=True)
    from qwen_asr import Qwen3ForcedAligner
    qwen = Qwen3ForcedAligner.from_pretrained(str(tok_dir), dtype=torch.bfloat16, device_map="cuda:0")

    for c, wav_p, wb, gt_units in synthed:
        t0 = time.perf_counter()
        out_q = qwen.align(audio=str(wav_p), text=c["text"], language=c["lang_qwen"])[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        q_preds = [{"text": it.text, "start": float(it.start_time), "end": float(it.end_time), "skipped": False} for it in out_q]
        print(f"\n--- Case: {c['name']} (Qwen3-FA vs Azure WB & vs HyperSync-420M) ---")
        score_against_wb("Qwen3-FA-0.6B (918M)", q_preds, gt_units, dt_ms)
        hs_preds, _ = hs_results[c["name"]]
        if len(hs_preds) == len(q_preds):
            diffs = [abs(a["start"] - b["start"]) * 1000.0 for a, b in zip(hs_preds, q_preds) if not a["skipped"]]
            print(f"  [HyperSync vs Qwen3-FA direct agreement] MAE={np.mean(diffs):.1f}ms | MedAE={np.median(diffs):.1f}ms | <=50ms={np.mean([d<=50 for d in diffs])*100:.1f}% | <=100ms={np.mean([d<=100 for d in diffs])*100:.1f}%")


if __name__ == "__main__":
    asyncio.run(main())
