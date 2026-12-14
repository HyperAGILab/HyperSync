"""One-command CLI for HyperSync-420M: `hypersync song.mp3 lyrics.txt --lrc out.lrc --ass out.ass`."""
from __future__ import annotations

import argparse
import pathlib
import torch

from .api import DEFAULT_MODEL_REPO, HyperSync


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="hypersync",
        description="HyperSync-420M: Zero-separation, zero-dictionary 10ms multilingual lyrics & speech aligner",
    )
    parser.add_argument("audio", help="Input audio file (MP3/FLAC/WAV/M4A/OGG)")
    parser.add_argument("lyrics", help="Plain-text lyrics (.txt) for blind alignment, or line-timed .lrc for soft-anchored alignment")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL_REPO, help=f"Local model dir or HF Hub repo (default: {DEFAULT_MODEL_REPO})")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu", help="Device: cuda:0 or cpu")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="Model weight precision")
    parser.add_argument("--no-lrc", action="store_true", help="Ignore any LRC timestamps in input file and force pure blind alignment")
    parser.add_argument("--json", dest="out_json", default=None, help="Output structured JSON timestamps path")
    parser.add_argument("--lrc", dest="out_lrc", default=None, help="Output Enhanced Word-by-Word LRC path")
    parser.add_argument("--ass", dest="out_ass", default=None, help="Output Karaoke ASS (\\kf) subtitle path")
    parser.add_argument("--ttml", dest="out_ttml", default=None, help="Output Word-by-Word TTML path")
    parser.add_argument("--srt", dest="out_srt", default=None, help="Output line-level SRT subtitle path")
    args = parser.parse_args()

    dtype_map = {"auto": None, "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    aligner = HyperSync.from_pretrained(args.model, device=args.device, dtype=dtype_map[args.dtype])
    res = aligner.align(args.audio, args.lyrics, use_lrc=not args.no_lrc)

    audio_stem = pathlib.Path(args.audio).with_suffix("")
    wrote = []
    if args.out_json:
        wrote.append(str(res.save_json(args.out_json)))
    if args.out_lrc:
        wrote.append(str(res.save_lrc(args.out_lrc)))
    if args.out_ass:
        wrote.append(str(res.save_ass(args.out_ass, title=audio_stem.name)))
    if args.out_ttml:
        wrote.append(str(res.save_ttml(args.out_ttml)))
    if args.out_srt:
        wrote.append(str(res.save_srt(args.out_srt)))
    if not wrote:
        wrote.append(str(res.save_lrc(audio_stem.with_suffix(".lrc"))))

    print(
        f"Aligned {res.duration_sec:.1f}s audio in {res.total_ms:.0f}ms "
        f"(forward {res.data['gpu_ms']:.0f}ms + decode {res.data['decode_ms']:.0f}ms) -> {', '.join(wrote)}"
    )


if __name__ == "__main__":
    main()
