"""Standards-compliant exporters for HyperSync-420M alignment results:
  - JSON (structured lines -> words -> syllables)
  - Enhanced Word-by-Word LRC (`[mm:ss.xx]<mm:ss.xx>word...<mm:ss.xx>`)
  - ASS Karaoke (`{\\kf<cs>}word`, Aegisub / FFmpeg / MPV compatible)
  - TTML Timed Text (`<p><span begin="..." end="...">word</span></p>`, Apple Music / W3C compatible)
  - SRT Subtitles (`hh:mm:ss,mmm --> hh:mm:ss,mmm`)
"""
from __future__ import annotations

import json
import re
from xml.sax.saxutils import escape as xml_escape

_LATIN_EDGE_RE = re.compile(r"[A-Za-z0-9'\u00C0-\u024F]")


def _needs_space(prev: str, cur: str) -> bool:
    if not prev or not cur:
        return False
    return bool(_LATIN_EDGE_RE.match(prev[-1]) and _LATIN_EDGE_RE.match(cur[0]))


def format_lrc_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def format_ass_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def format_srt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    ms_tot = int(round(sec * 1000.0))
    h, rem = divmod(ms_tot, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_ttml_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    ms_tot = int(round(sec * 1000.0))
    h, rem = divmod(ms_tot, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    return f"{m:02d}:{s:02d}.{ms:03d}"


def format_json(res: dict, indent: int = 2) -> str:
    return json.dumps(res, ensure_ascii=False, indent=indent) + "\n"


def format_enhanced_lrc(res: dict) -> str:
    """Format aligned result dict into standard Enhanced Word-by-Word LRC."""
    out_lines = []
    for ln in res.get("lines", []):
        if ln.get("skipped") or ln.get("start") is None:
            continue
        words = [w for w in ln.get("words", []) if not w.get("skipped")]
        if not words:
            continue
        line_ts = format_lrc_ts(ln["start"])
        parts = []
        prev_txt = ""
        for w in words:
            txt = str(w.get("text", ""))
            sep = " " if _needs_space(prev_txt, txt) else ""
            parts.append(f"{sep}<{format_lrc_ts(w['start'])}>{txt}")
            prev_txt = txt
        parts.append(f"<{format_lrc_ts(ln['end'])}>")
        out_lines.append(f"[{line_ts}]{''.join(parts)}")
    return "\n".join(out_lines) + "\n"


def format_ass(res: dict, title: str = "HyperSync Karaoke") -> str:
    """Format aligned result dict into word-by-word karaoke ASS (`\\kf` progressive sweep)."""
    header = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,Arial,62,&H00FFFFFF,&H00808080,&H00121212,&H64000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,60,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    events = []
    for ln in res.get("lines", []):
        if ln.get("skipped") or ln.get("start") is None:
            continue
        words = [w for w in ln.get("words", []) if not w.get("skipped")]
        if not words:
            continue
        l_start = float(ln["start"])
        l_end = max(l_start + 0.05, float(ln["end"]))
        cursor = l_start
        parts = []
        prev_txt = ""
        for w in words:
            ws = float(w["start"])
            we = max(ws + 0.01, float(w["end"]))
            gap_cs = int(round(max(0.0, ws - cursor) * 100.0))
            if gap_cs > 0:
                parts.append(f"{{\\k{gap_cs}}}")
            dur_cs = max(1, int(round((we - ws) * 100.0)))
            txt = str(w.get("text", "")).replace("{", "(").replace("}", ")")
            sep = " " if _needs_space(prev_txt, txt) else ""
            parts.append(f"{sep}{{\\kf{dur_cs}}}{txt}")
            cursor = we
            prev_txt = txt
        events.append(
            f"Dialogue: 0,{format_ass_ts(l_start)},{format_ass_ts(l_end)},Default,,0,0,0,,{''.join(parts)}"
        )
    return "\n".join(header + events) + "\n"


def format_ttml(res: dict, lang: str = "mul") -> str:
    """Format aligned result dict into word-by-word W3C / Apple Music style TTML."""
    dur_s = float(res.get("duration_sec", 0.0))
    body_lines = []
    for ln in res.get("lines", []):
        if ln.get("skipped") or ln.get("start") is None:
            continue
        words = [w for w in ln.get("words", []) if not w.get("skipped")]
        if not words:
            continue
        p_beg = format_ttml_ts(ln["start"])
        p_end = format_ttml_ts(max(float(ln["start"]) + 0.01, float(ln["end"])))
        spans = []
        prev_txt = ""
        for w in words:
            txt = str(w.get("text", ""))
            sep = " " if _needs_space(prev_txt, txt) else ""
            w_beg = format_ttml_ts(w["start"])
            w_end = format_ttml_ts(max(float(w["start"]) + 0.01, float(w["end"])))
            spans.append(f'{sep}<span begin="{w_beg}" end="{w_end}">{xml_escape(txt)}</span>')
            prev_txt = txt
        body_lines.append(f'      <p begin="{p_beg}" end="{p_end}">{"".join(spans)}</p>')

    doc = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal" '
        f'itunes:timing="Word" xml:lang="{xml_escape(lang)}">',
        f'  <body dur="{format_ttml_ts(dur_s)}">',
        "    <div>",
        *body_lines,
        "    </div>",
        "  </body>",
        "</tt>",
    ]
    return "\n".join(doc) + "\n"


def format_srt(res: dict) -> str:
    """Format aligned result dict into standard line-level SRT subtitles."""
    blocks = []
    idx = 1
    for ln in res.get("lines", []):
        if ln.get("skipped") or ln.get("start") is None:
            continue
        txt = str(ln.get("text", "")).strip()
        if not txt:
            continue
        s_ts = format_srt_ts(ln["start"])
        e_ts = format_srt_ts(max(float(ln["start"]) + 0.05, float(ln["end"])))
        blocks.append(f"{idx}\n{s_ts} --> {e_ts}\n{txt}\n")
        idx += 1
    return "\n".join(blocks)
