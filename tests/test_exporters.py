"""Unit tests for HyperSync exporters (JSON / Enhanced LRC / ASS / TTML / SRT) and LRC parser."""
from __future__ import annotations

import json
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from hypersync.api import parse_lyrics_input
from hypersync.exporters import format_ass, format_enhanced_lrc, format_json, format_srt, format_ttml


def test_exporters():
    sample = {
        "audio": "demo.mp3",
        "duration_sec": 12.5,
        "gpu_ms": 120.0,
        "decode_ms": 35.0,
        "total_ms": 155.0,
        "lines": [
            {
                "text": "作词：测试",
                "meta_prior": 0.98,
                "skipped": True,
                "start": None,
                "end": None,
                "words": [],
            },
            {
                "text": "Hello world 你好",
                "meta_prior": 0.02,
                "skipped": False,
                "start": 1.25,
                "end": 3.40,
                "words": [
                    {"text": "Hello", "start": 1.25, "end": 1.80, "skipped": False, "confidence": 3.2},
                    {"text": "world", "start": 1.85, "end": 2.40, "skipped": False, "confidence": 3.5},
                    {"text": "你", "start": 2.50, "end": 2.90, "skipped": False, "confidence": 4.0},
                    {"text": "好", "start": 2.90, "end": 3.40, "skipped": False, "confidence": 4.1},
                ],
            },
        ],
    }

    lrc = format_enhanced_lrc(sample)
    assert "[00:01.25]<00:01.25>Hello <00:01.85>world<00:02.50>你<00:02.90>好<00:03.40>" in lrc, lrc

    ass = format_ass(sample, title="Demo")
    assert "Dialogue: 0,0:00:01.25,0:00:03.40" in ass and "{\\kf55}Hello" in ass, ass

    ttml = format_ttml(sample)
    assert '<span begin="00:01.250" end="00:01.800">Hello</span>' in ttml, ttml

    srt = format_srt(sample)
    assert "00:00:01,250 --> 00:00:03,400" in srt, srt

    parsed_j = json.loads(format_json(sample))
    assert len(parsed_j["lines"]) == 2
    print("[PASS] exporters (JSON/LRC/ASS/TTML/SRT)")


def test_lrc_parser():
    raw = "[00:12.50]Hello world\n[00:16.00]Second line\n"
    lines, hints = parse_lyrics_input(raw, use_lrc=True)
    assert lines == ["Hello world", "Second line"]
    assert hints == [12.5, 16.0]
    lines2, hints2 = parse_lyrics_input("Plain line 1\nPlain line 2", use_lrc=True)
    assert lines2 == ["Plain line 1", "Plain line 2"] and hints2 is None
    print("[PASS] lrc_parser")


if __name__ == "__main__":
    test_exporters()
    test_lrc_parser()
