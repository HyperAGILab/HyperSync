"""Offline unit tests for HyperSync-420M v1 (syllabifier, spoken TN, LRC metadata detection, and 4-min banded 3-state decoder)."""
from __future__ import annotations

import pathlib
import sys
import time
import numpy as np

PROJ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from hypersync.decoder import decode_full_song
from hypersync.text_encoder import split_lyrics_to_units, syllabify_word


def test_text_frontend():
    assert [x[0] for x in syllabify_word("love")] == ["love"]
    assert [x[0] for x in syllabify_word("conversation")] == ["con", "ver", "sa", "tion"]
    assert [x[0] for x in syllabify_word("wunderbar")] == ["wun", "der", "bar"]
    assert [x[0] for x in syllabify_word("corazón")] == ["co", "ra", "zón"]
    assert [x[0] for x in syllabify_word("хорошо")] == ["хо", "ро", "шо"]

    p = split_lyrics_to_units([
        "作词：方文山",
        "吉他：周杰伦",
        "在 RTX 4080 显卡上测试 HyperSync",
    ])
    assert p.line_meta_prior[0] >= 0.95
    assert p.line_meta_prior[1] >= 0.95
    assert p.line_meta_prior[2] < 0.1
    word_map = {p.words[i].text: [p.units[u].text for u in range(*p.word_unit_spans[i])] for i in range(len(p.words))}
    assert word_map["RTX"] == ["are", "tea", "ex"]
    assert word_map["4080"] == ["四", "零", "八", "零"]
    print("[PASS] text_frontend")


def test_decoder_4min_zero_collapse():
    T = 24000
    lines = ["作词：方文山", "听见冬天啊", "[Chorus]", "Love愛사랑の夜曲"]
    parsed = split_lyrics_to_units(lines)
    N = len(parsed.units)
    rng = np.random.default_rng(42)
    m_on = rng.normal(-2.0, 0.3, size=(T, N)).astype(np.float32)
    m_sus = rng.normal(-2.0, 0.3, size=(T, N)).astype(np.float32)
    m_off = rng.normal(-2.0, 0.3, size=(T, N)).astype(np.float32)
    b_on = np.full(T, 0.02, dtype=np.float32)
    b_off = np.full(T, 0.02, dtype=np.float32)
    p_vocal = np.full(T, 0.01, dtype=np.float32)
    vg_score = np.full(T, -1.5, dtype=np.float32)
    d_on = np.zeros(T, dtype=np.float32)
    d_off = np.zeros(T, dtype=np.float32)

    # Line 1 @ 45s (last char held 3.2s)
    cur = 4500
    for k, d in enumerate([35, 35, 40, 40, 320]):
        u = parsed.line_unit_spans[1][0] + k
        t0, t1 = cur, cur + d - 1
        p_vocal[t0 : t1 + 1] = 0.98
        m_on[t0, u] = 6.0; m_sus[t0 : t1 + 1, u] = 5.5; m_off[t1, u] = 6.0
        b_on[t0] = 0.95; b_off[t1] = 0.95
        cur = t1 + 20

    # Line 3 @ 120s
    cur = 12000
    for k in range(parsed.line_unit_spans[3][1] - parsed.line_unit_spans[3][0]):
        u = parsed.line_unit_spans[3][0] + k
        t0, t1 = cur, cur + 40
        p_vocal[t0 : t1 + 1] = 0.98
        m_on[t0, u] = 6.0; m_sus[t0 : t1 + 1, u] = 5.5; m_off[t1, u] = 6.0
        b_on[t0] = 0.95; b_off[t1] = 0.95
        cur = t1 + 10

    t0 = time.perf_counter()
    al = decode_full_song(m_on, m_sus, m_off, b_on, b_off, p_vocal, vg_score, d_on, d_off,
                          parsed.line_unit_spans, np.array(parsed.line_meta_prior, dtype=np.float32))
    assert all(al[u].skipped for u in range(*parsed.line_unit_spans[0]))
    assert all(al[u].skipped for u in range(*parsed.line_unit_spans[2]))
    sung_u = list(range(*parsed.line_unit_spans[1])) + list(range(*parsed.line_unit_spans[3]))
    assert all((not al[u].skipped) and (al[u].end_sec - al[u].start_sec >= 0.01) for u in sung_u)
    sustain_u = parsed.line_unit_spans[1][0] + 4
    assert abs((al[sustain_u].end_sec - al[sustain_u].start_sec) - 3.20) < 0.05
    print(f"[PASS] decoder_4min_zero_collapse ({(time.perf_counter()-t0)*1000:.1f}ms incl. JIT)")


if __name__ == "__main__":
    test_text_frontend()
    test_decoder_4min_zero_collapse()
