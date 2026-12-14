"""High-level 3-line Python API for HyperSync-420M."""
from __future__ import annotations

import pathlib
import re
import subprocess
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio

from .decoder import decode_full_song
from .exporters import format_ass, format_enhanced_lrc, format_json, format_srt, format_ttml
from .model import HyperSync420M
from .text_encoder import split_lyrics_to_units

DEFAULT_MODEL_REPO = "HyperAGI/HyperSync-420M"
_LRC_TS_RE = re.compile(r"^\s*\[(\d{1,2}):(\d{2}(?:\.\d+)?)\]\s*(.*)$")


def load_audio_24k(path: Union[str, pathlib.Path], stereo: bool = True) -> torch.Tensor:
    """Load any audio file (MP3/FLAC/WAV/M4A/OGG) at 24kHz; preserves stereo [2, L] when stereo=True."""
    p = pathlib.Path(path)
    try:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if stereo and data.shape[1] >= 2:
            wav = torch.from_numpy(data[:, :2].T.copy())
        else:
            wav = torch.from_numpy(data.mean(axis=1).copy())
    except Exception:
        try:
            wav, sr = torchaudio.load(str(p))
            wav = (wav[:2] if (stereo and wav.shape[0] >= 2) else wav.mean(dim=0)).contiguous()
        except Exception:
            ac = "2" if stereo else "1"
            raw = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-i", str(p), "-f", "f32le", "-acodec", "pcm_f32le", "-ar", "24000", "-ac", ac, "-"]
            )
            arr = np.frombuffer(raw, dtype=np.float32).copy()
            return torch.from_numpy(arr.reshape(-1, 2).T.copy()) if stereo else torch.from_numpy(arr)
    if sr != 24000:
        if wav.ndim == 2:
            wav = torchaudio.functional.resample(wav, sr, 24000)
        else:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, 24000).squeeze(0)
    return wav


def parse_lyrics_input(
    lyrics: Union[str, pathlib.Path, Sequence[str]],
    use_lrc: bool = True,
) -> Tuple[List[str], Optional[List[Optional[float]]]]:
    """Accept a `.txt`/`.lrc` file path, raw multiline text, or list of lines.
    Returns `(clean_lines, line_onset_hints_or_None)`.
    """
    if isinstance(lyrics, pathlib.Path) or (
        isinstance(lyrics, str) and "\n" not in lyrics and pathlib.Path(lyrics).is_file()
    ):
        raw_lines = pathlib.Path(lyrics).read_text(encoding="utf-8").splitlines()
    elif isinstance(lyrics, str):
        raw_lines = lyrics.splitlines()
    else:
        raw_lines = [str(x) for x in lyrics]

    parsed_entries: List[Tuple[str, Optional[float]]] = []
    has_any_ts = False
    for ln in raw_lines:
        m = _LRC_TS_RE.match(ln)
        if m:
            t_sec = int(m.group(1)) * 60.0 + float(m.group(2))
            txt = m.group(3).strip()
            if txt:
                parsed_entries.append((txt, t_sec))
                has_any_ts = True
        elif ln.strip():
            parsed_entries.append((ln.strip(), None))

    if not has_any_ts or not use_lrc:
        return [x[0] for x in parsed_entries] if parsed_entries else raw_lines, None
    return [x[0] for x in parsed_entries], [x[1] for x in parsed_entries]


@dataclass
class AlignmentResult:
    data: dict

    @property
    def lines(self) -> list:
        return self.data.get("lines", [])

    @property
    def duration_sec(self) -> float:
        return float(self.data.get("duration_sec", 0.0))

    @property
    def total_ms(self) -> float:
        return float(self.data.get("total_ms", 0.0))

    def to_dict(self) -> dict:
        return self.data

    def to_json(self, indent: int = 2) -> str:
        return format_json(self.data, indent=indent)

    def to_lrc(self) -> str:
        return format_enhanced_lrc(self.data)

    def to_ass(self, title: str = "HyperSync Karaoke") -> str:
        return format_ass(self.data, title=title)

    def to_ttml(self, lang: str = "mul") -> str:
        return format_ttml(self.data, lang=lang)

    def to_srt(self) -> str:
        return format_srt(self.data)

    def save_json(self, path: Union[str, pathlib.Path], indent: int = 2) -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_json(indent=indent), encoding="utf-8")
        return p

    def save_lrc(self, path: Union[str, pathlib.Path]) -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_lrc(), encoding="utf-8")
        return p

    def save_ass(self, path: Union[str, pathlib.Path], title: str = "HyperSync Karaoke") -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_ass(title=title), encoding="utf-8")
        return p

    def save_ttml(self, path: Union[str, pathlib.Path], lang: str = "mul") -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_ttml(lang=lang), encoding="utf-8")
        return p

    def save_srt(self, path: Union[str, pathlib.Path]) -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_srt(), encoding="utf-8")
        return p


class HyperSync:
    """Zero-separation, zero-dictionary 10ms multilingual lyrics & speech forced aligner."""

    def __init__(self, model: HyperSync420M, tok_helper: object, device: torch.device):
        self.model = model
        self.tok_helper = tok_helper
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: Union[str, pathlib.Path] = DEFAULT_MODEL_REPO,
        device: Union[str, torch.device] = "cuda:0",
        dtype: Optional[torch.dtype] = None,
    ) -> "HyperSync":
        model, tok_helper = HyperSync420M.from_pretrained(model_id_or_dir, device=device, dtype=dtype)
        dev = next(model.parameters()).device
        return cls(model=model, tok_helper=tok_helper, device=dev)

    def align(
        self,
        audio: Union[str, pathlib.Path],
        lyrics: Union[str, pathlib.Path, Sequence[str]],
        use_lrc: bool = True,
        syllabify: bool = True,
        decoder_kwargs: Optional[dict] = None,
    ) -> AlignmentResult:
        t0 = time.perf_counter()
        arch = str(getattr(self.model, "arch_version", "v2")).lower()
        use_stereo = arch in ("v3", "v4")
        wav = load_audio_24k(audio, stereo=use_stereo)
        wav = wav / (torch.sqrt((wav * wav).mean() + 1e-8)) * 0.1

        clean_lines, onset_hints = parse_lyrics_input(lyrics, use_lrc=use_lrc)
        parsed = split_lyrics_to_units(clean_lines, syllabify=syllabify)
        enc = self.tok_helper.encode_units(parsed)

        wav_b = wav.unsqueeze(0).to(self.device)
        T = wav.shape[-1] // 240 + 1
        audio_lens = torch.tensor([T], dtype=torch.long, device=self.device)
        token_ids = enc["token_ids"].unsqueeze(0).to(self.device)
        token_mask = torch.ones_like(token_ids, dtype=torch.bool)
        jamo_ids = enc["jamo_ids"].unsqueeze(0).to(self.device)
        byte_ids = enc["byte_ids"].unsqueeze(0).to(self.device)
        byte_lens = enc["byte_lens"].unsqueeze(0).to(self.device)
        unit_mask = torch.ones((1, len(parsed.units)), dtype=torch.bool, device=self.device)
        domain_ids = torch.zeros((1,), dtype=torch.long, device=self.device)

        model_dtype = next(self.model.parameters()).dtype
        use_amp = (self.device.type == "cuda") and (model_dtype == torch.float32)

        self.model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = self.model(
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
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_gpu = time.perf_counter()

        dec_extra = dict(decoder_kwargs or {})
        if arch == "v4":
            dec_extra.setdefault("stage1_fusion_mode", "m80")
            dec_extra.setdefault("use_fb_islands", False)
            dec_extra.setdefault("use_multi_corridor", False)
            dec_extra.setdefault("stage15_reanchor", False)
            dec_extra.setdefault("beta_stage1", 0.40)
            dec_extra.setdefault("band_radius_frames", 120)
        if onset_hints is not None and "line_onset_hints" not in dec_extra and "line_time_hints" not in dec_extra:
            dec_extra["line_onset_hints"] = onset_hints
            dec_extra.setdefault("lrc_mode", "asymmetric")
        if "m_80ms" in out and "m_80ms" not in dec_extra:
            aL = int(out["aut_lens"][0].item())
            dec_extra["m_80ms"] = out["m_80ms"][0, :aL].float().cpu().numpy()
            dec_extra["p_vocal_80"] = torch.sigmoid(out["vocal_80_logit"][0, :aL].float()).cpu().numpy()
        if "crf3_params" in out and "beta_nv" not in dec_extra:
            dec_extra["beta_nv"] = float(out["crf3_params"]["beta_nv"].item())
            dec_extra.setdefault(
                "gamma1",
                float(0.5 * (out["crf3_params"]["gamma_on"].item() + out["crf3_params"]["gamma_off"].item())),
            )

        aligned = decode_full_song(
            m_on=out["m_on"][0, :T].float().cpu().numpy(),
            m_sus=out["m_sus"][0, :T].float().cpu().numpy(),
            m_off=out["m_off"][0, :T].float().cpu().numpy(),
            b_on=torch.sigmoid(out["bnd_on_logit"][0, :T].float()).cpu().numpy(),
            b_off=torch.sigmoid(out["bnd_off_logit"][0, :T].float()).cpu().numpy(),
            p_vocal=torch.sigmoid(out["vocal_logit"][0, :T].float()).cpu().numpy(),
            vg_score=out["vg_score"][0, :T].float().cpu().numpy(),
            delta_on=out["delta_on"][0, :T].float().cpu().numpy(),
            delta_off=out["delta_off"][0, :T].float().cpu().numpy(),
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
                    syl_items = [
                        {
                            "text": parsed.units[u].text,
                            "start": aligned[u].start_sec,
                            "end": aligned[u].end_sec,
                            "skipped": aligned[u].skipped,
                        }
                        for u in range(wu_s, wu_e)
                    ]
                    active_syls = [x for x in syl_items if not x["skipped"]]
                    if active_syls:
                        w_s = min(x["start"] for x in active_syls)
                        w_e = max(x["end"] for x in active_syls)
                        w_conf = float(np.mean([aligned[u].confidence for u in range(wu_s, wu_e) if not aligned[u].skipped]))
                        w_skip = False
                    else:
                        w_s, w_e, w_conf, w_skip = 0.0, 0.0, 0.0, True
                    w_obj = {
                        "text": parsed.words[wi].text,
                        "start": round(w_s, 4),
                        "end": round(w_e, 4),
                        "skipped": w_skip,
                        "confidence": round(w_conf, 3),
                    }
                    if len(syl_items) > 1:
                        w_obj["syllables"] = syl_items
                    line_words.append(w_obj)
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
            active = [w for w in line_words if not w["skipped"]]
            out_lines.append(
                {
                    "text": clean_lines[li],
                    "meta_prior": round(float(parsed.line_meta_prior[li]), 3),
                    "skipped": len(active) == 0,
                    "start": active[0]["start"] if active else None,
                    "end": active[-1]["end"] if active else None,
                    "words": line_words,
                }
            )

        return AlignmentResult(
            data={
                "audio": str(pathlib.Path(audio).name),
                "duration_sec": round(wav.shape[-1] / 24000.0, 3),
                "gpu_ms": round((t_gpu - t0) * 1000.0, 1),
                "decode_ms": round((t_end - t_gpu) * 1000.0, 1),
                "total_ms": round((t_end - t0) * 1000.0, 1),
                "lines": out_lines,
            }
        )
