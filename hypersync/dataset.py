"""Unified dataset, on-the-fly multi-segment full-song stitching (Stage A & B),
real competing backing vocals, unannotated VG ad-libs, metadata-skip augmentation,
and fast random-slice mastering accompaniment mixing for HyperSync-420M.

Standard manifest JSONL entry:
{
  "id": "sample_id",
  "audio_path": "/abs/or/rel/path.wav",
  "lang": "zh",
  "group_id": "gt::Chinese/ZH-Alto-1/...",   # optional (falls back to parent dir)
  "seg_idx": 0,                              # optional chronological index
  "is_exact": true,
  "lines": [
    {
      "text": "...",
      "units": [{"text": "听", "start": 0.52, "end": 0.88}, ...]
    }
  ]
}
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset

from .mixer import mix_clean_with_accompaniment, mix_clean_with_accompaniment_stereo
from .text_encoder import (
    UNIT_RE,
    LyricsUnit,
    ParsedLyrics,
    PrunedQwen3TokenizerHelper,
    is_meta_line_prior,
    phoneme_to_ipa_id,
    syllabify_word,
)

SYNTH_HEADER_META_LINES = [
    "作词：方文山",
    "作曲：周杰伦",
    "编曲：林迈可",
    "制作人：张亚东",
    "和声编写：陈秀珠",
    "混音：黄俊郎",
    "母带处理：Chris Gehringer",
    "演唱：林俊杰",
    "Lyrics by John Smith",
    "Produced by Max Martin",
    "Music by Ryan Tedder",
    "作詞：Ayase",
    "作曲：米津玄師",
    "작사：Teddy",
    "작곡：Pdogg",
    "OP：Universal Music",
    "SP：Sony Music Publishing",
    "歌曲名 - 歌手",
]

SYNTH_SECTION_TAGS = [
    "[Verse 1]",
    "[Verse 2]",
    "[Pre-Chorus]",
    "[Chorus]",
    "[Bridge]",
    "[Intro]",
    "[Interlude]",
    "[Outro]",
    "(Hook)",
    "【副歌】",
    "【间奏】",
    "男：",
    "女：",
    "合：",
    "合唱：",
]


def load_audio_24k(path: str | pathlib.Path) -> torch.Tensor:
    """Load mono float32 waveform at 24000 Hz: [L]."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1))  # mono [L]
    if sr != 24000:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, 24000).squeeze(0)
    return wav


def load_audio_24k_stereo(path: str | pathlib.Path) -> torch.Tensor:
    """Load stereo float32 waveform at 24000 Hz: [2, L] (duplicates mono to [2, L])."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        st = np.repeat(data, 2, axis=1).T  # [2, L]
    else:
        st = data[:, :2].T                 # [2, L]
    wav = torch.from_numpy(np.ascontiguousarray(st))
    if sr != 24000:
        wav = torchaudio.functional.resample(wav, sr, 24000)
    return wav


def load_audio_24k_slice(path: str | pathlib.Path, need_samples_24k: int, stereo: bool = False) -> torch.Tensor:
    """Fast random window reader for long FLAC/WAV accompaniments (avoids decoding full 5-min files)."""
    try:
        info = sf.info(str(path))
        sr = int(info.samplerate)
        total_frames = int(info.frames)
        need_src = int(math.ceil((need_samples_24k / 24000.0 + 0.4) * sr))
        if total_frames > need_src + sr:
            start = random.randint(0, total_frames - need_src)
            data, sr_r = sf.read(str(path), start=start, frames=need_src, dtype="float32", always_2d=True)
        else:
            data, sr_r = sf.read(str(path), dtype="float32", always_2d=True)
        if stereo:
            st = np.repeat(data, 2, axis=1).T if data.shape[1] == 1 else data[:, :2].T
            wav = torch.from_numpy(np.ascontiguousarray(st))
            if sr_r != 24000:
                wav = torchaudio.functional.resample(wav, sr_r, 24000)
            return wav
        wav = torch.from_numpy(data.mean(axis=1))
        if sr_r != 24000:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr_r, 24000).squeeze(0)
        return wav
    except Exception:
        return load_audio_24k_stereo(path) if stereo else load_audio_24k(path)


def synthesize_env_noise_stereo(length: int, sr: int = 24000) -> torch.Tensor:
    """Diverse non-musical real-world environmental noise bed [2, L] for speech robustness:
    combines low-freq train/engine rumble, broadband rain/wind hiss, narrowband horn/siren
    sweeps, and impulsive keyboard/knock/clink bursts!
    """
    t = torch.arange(length, dtype=torch.float32) / float(sr)
    out = torch.zeros((2, length), dtype=torch.float32)

    # 1. Broadband rain / wind / HVAC hiss (shaped white/pink noise)
    wn = torch.randn((2, length), dtype=torch.float32)
    lp = F.avg_pool1d(wn.unsqueeze(0), kernel_size=11, stride=1, padding=5).squeeze(0)[:, :length]
    out = out + random.uniform(0.15, 0.45) * (0.4 * wn + 0.6 * lp)

    # 2. Low-frequency train / traffic engine rumble (45-160 Hz AM modulated)
    if random.random() < 0.70:
        f0 = random.uniform(48.0, 110.0)
        rumble = (
            0.55 * torch.sin(2.0 * math.pi * f0 * t)
            + 0.30 * torch.sin(2.0 * math.pi * (f0 * 1.5) * t)
            + 0.15 * torch.sin(2.0 * math.pi * (f0 * 2.0) * t)
        )
        mod = 0.65 + 0.35 * torch.sin(2.0 * math.pi * random.uniform(0.4, 2.5) * t)
        r_sig = rumble * mod
        out[0] += random.uniform(0.25, 0.55) * r_sig
        out[1] += random.uniform(0.25, 0.55) * r_sig

    # 3. Intermittent impulsive clicks/knocks/keyboard clatter bursts
    if random.random() < 0.75:
        n_clicks = random.randint(max(4, length // 24000), max(12, (length // 24000) * 5))
        for _ in range(n_clicks):
            pos = random.randint(0, max(0, length - 960))
            clen = random.randint(120, 720)
            env = torch.exp(-torch.linspace(0.0, 6.0, clen))
            burst = torch.randn(clen) * env * random.uniform(0.4, 1.1)
            ch = random.choice([0, 1])
            out[ch, pos : pos + clen] += burst
            out[1 - ch, pos : pos + clen] += 0.35 * burst

    # 4. Occasional narrowband horn / alarm / siren sweep (400-2200 Hz)
    if random.random() < 0.55 and length > sr:
        n_ev = random.randint(1, max(2, length // (sr * 6)))
        for _ in range(n_ev):
            elen = random.randint(int(0.3 * sr), min(length - 1, int(1.8 * sr)))
            pos = random.randint(0, max(0, length - elen))
            te = torch.arange(elen, dtype=torch.float32) / float(sr)
            f_start = random.uniform(420.0, 1400.0)
            f_end = f_start * random.uniform(0.85, 1.45)
            phase = 2.0 * math.pi * (f_start * te + 0.5 * (f_end - f_start) * te * te / max(elen / sr, 0.1))
            tone = (0.7 * torch.sin(phase) + 0.3 * torch.sin(2.0 * phase)) * torch.sin(math.pi * te / (elen / sr)).clamp(min=0.0)
            pan_l = random.uniform(0.2, 0.9)
            out[0, pos : pos + elen] += tone * pan_l * 0.45
            out[1, pos : pos + elen] += tone * (1.0 - pan_l) * 0.45

    rms = torch.sqrt((out * out).mean() + 1e-8)
    return out * (0.10 / rms.clamp(min=1e-4))


def synthesize_fallback_accompaniment(length: int, sr: int = 24000) -> torch.Tensor:
    """Lightweight musical synthetic backing (kick + hi-hat + warm harmonic chord pad)
    used only when external instrumental stem pool is empty (or 5% extra diversity).
    """
    t = torch.arange(length, dtype=torch.float32) / float(sr)
    bpm = random.uniform(72.0, 150.0)
    beat_sec = 60.0 / bpm

    root_hz = random.uniform(100.0, 260.0)
    third = 1.25 if random.random() < 0.5 else 1.2
    pad = (
        0.35 * torch.sin(2 * math.pi * root_hz * t)
        + 0.25 * torch.sin(2 * math.pi * root_hz * third * t)
        + 0.25 * torch.sin(2 * math.pi * root_hz * 1.5 * t)
        + 0.15 * torch.sin(2 * math.pi * root_hz * 2.0 * t)
    )
    phase_beat = torch.fmod(t, beat_sec)
    kick_env = torch.exp(-phase_beat * 18.0)
    kick = 0.6 * kick_env * torch.sin(2 * math.pi * (45.0 + 90.0 * torch.exp(-phase_beat * 35.0)) * phase_beat)

    phase_8th = torch.fmod(t, beat_sec * 0.5)
    hat_env = torch.exp(-phase_8th * 60.0)
    hat = 0.22 * hat_env * torch.randn(length)
    if length > 1:
        hat[1:] = hat[1:] - 0.85 * hat[:-1]

    acc = pad * 0.4 + kick + hat
    return acc / (acc.abs().max().clamp(min=1e-4)) * 0.25


def build_gaussian_boundary_target(T: int, frames: List[float], sigma: float = 1.2) -> torch.Tensor:
    target = torch.zeros((T,), dtype=torch.float32)
    if not frames:
        return target
    grid = torch.arange(T, dtype=torch.float32)
    for tau in frames:
        lo = max(0, int(tau) - 6)
        hi = min(T, int(tau) + 7)
        if hi > lo:
            g = torch.exp(-0.5 * ((grid[lo:hi] - tau) / sigma) ** 2)
            target[lo:hi] = torch.maximum(target[lo:hi], g)
    return target


def _normalize_rms(wav: torch.Tensor, target_rms: float = 0.1) -> torch.Tensor:
    rms = torch.sqrt((wav * wav).mean() + 1e-8)
    if rms < 1e-5:
        return wav
    return wav * (target_rms / rms)


class HyperSyncDataset(Dataset):
    """Unified Stage-A & Stage-B dataset with multi-segment full-song stitching,
    long instrumental intros/interludes, real competing backing vocals,
    unannotated VG vocal ad-libs, and realistic metadata/section-tag injection.
    """

    def __init__(
        self,
        manifest_path: pathlib.Path,
        tok_helper: PrunedQwen3TokenizerHelper,
        acc_paths: Optional[List[pathlib.Path]] = None,
        max_duration_sec: float = 28.0,
        augment: bool = True,
        stage: str = "A",
        p_mix_acc: float = 0.88,
        p_meta_inject: Optional[float] = None,
        p_intro_pad: Optional[float] = None,
        intro_pad_range: Optional[Tuple[float, float]] = None,
        snr_range: Tuple[float, float] = (-7.0, 10.0),
        p_stitch: Optional[float] = None,
        stitch_segs_range: Optional[Tuple[int, int]] = None,
        p_backing: float = 0.25,
        p_vg_adlib: float = 0.25,
        p_mid_meta: Optional[float] = None,
        p_cross_lang_stitch: float = 0.20,
        p_tempo_perturb: float = 0.45,
        musdb_prob: float = 0.42,
        epoch_samples: Optional[int] = None,
        use_sampler_idx: bool = False,
        stereo: bool = False,
        stage_b_short_prob: float = 0.20,
    ):
        self.records = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.tok_helper = tok_helper
        self.acc_paths = acc_paths or []
        self.musdb_acc_paths = [p for p in self.acc_paths if ("musdb" in str(p).lower() or "moises" in str(p).lower())]
        self.other_acc_paths = [p for p in self.acc_paths if not ("musdb" in str(p).lower() or "moises" in str(p).lower())]
        self.musdb_prob = float(musdb_prob)
        self.max_duration_sec = float(max_duration_sec)
        self.max_samples = int(max_duration_sec * 24000)
        self.augment = augment
        self.stage = stage.upper()
        self.p_mix_acc = p_mix_acc
        self.snr_range = snr_range
        self.p_backing = p_backing
        self.p_vg_adlib = p_vg_adlib
        self.p_cross_lang_stitch = p_cross_lang_stitch
        self.p_tempo_perturb = float(p_tempo_perturb)
        self.epoch_samples = epoch_samples
        self.use_sampler_idx = bool(use_sampler_idx)
        self.stereo = bool(stereo)
        self.stage_b_short_prob = float(stage_b_short_prob)

        # Stage-dependent defaults
        if self.stage == "B":
            self.p_stitch = 0.88 if p_stitch is None else p_stitch
            self.stitch_segs_range = (4, 12) if stitch_segs_range is None else stitch_segs_range
            self.p_intro_pad = 0.85 if p_intro_pad is None else p_intro_pad
            self.intro_pad_range = (4.0, 36.0) if intro_pad_range is None else intro_pad_range
            self.p_meta_inject = 0.65 if p_meta_inject is None else p_meta_inject
            self.p_mid_meta = 0.35 if p_mid_meta is None else p_mid_meta
        else:
            self.p_stitch = 0.25 if p_stitch is None else p_stitch
            self.stitch_segs_range = (2, 3) if stitch_segs_range is None else stitch_segs_range
            self.p_intro_pad = 0.55 if p_intro_pad is None else p_intro_pad
            self.intro_pad_range = (0.5, 6.0) if intro_pad_range is None else intro_pad_range
            self.p_meta_inject = 0.40 if p_meta_inject is None else p_meta_inject
            self.p_mid_meta = 0.15 if p_mid_meta is None else p_mid_meta

        # Build song-group index for chronological multi-segment stitching + clean modality pools
        self.groups: Dict[str, List[int]] = {}
        self.rec_group: List[str] = []
        self.speech_indices: List[int] = []
        self.singing_indices: List[int] = []
        for idx, r in enumerate(self.records):
            grp = r.get("group_id") or str(pathlib.Path(r["audio_path"]).parent)
            self.rec_group.append(grp)
            self.groups.setdefault(grp, []).append(idx)
            if not r.get("mix_path"):
                if str(r.get("modality") or "singing").lower() == "speech":
                    self.speech_indices.append(idx)
                else:
                    self.singing_indices.append(idx)
        for grp, idxs in self.groups.items():
            idxs.sort(key=lambda i: (self.records[i].get("seg_idx", 0), self.records[i].get("id", "")))

    def compute_sample_weights(
        self,
        temp: float = 0.5,
        speech_ratio: float = 0.18,
        distill_ratio: float = 0.30,
    ) -> torch.DoubleTensor:
        """Compute per-record sampling weights for 3-modality (singing / distill_song / speech)
        and language temperature balancing (default v3: 52% exact singing, 30% real stereo self-distilled songs,
        18% natural high-speed speech). Gracefully degrades if distill_song or speech is absent.
        """
        counts: Dict[Tuple[str, str], int] = {}
        keys: List[Tuple[str, str]] = []
        for r in self.records:
            raw_m = str(r.get("modality") or "singing").lower()
            if raw_m == "speech":
                m_key = "speech"
            elif raw_m == "distill_song" or bool(r.get("mix_path")):
                m_key = "distill_song"
            else:
                m_key = "singing"
            lang = str(r.get("lang") or "other").lower()
            k = (m_key, lang)
            keys.append(k)
            counts[k] = counts.get(k, 0) + 1

        present_mods = {m for m, _ in counts}
        desired = {
            "speech": float(speech_ratio) if "speech" in present_mods else 0.0,
            "distill_song": float(distill_ratio) if "distill_song" in present_mods else 0.0,
        }
        desired["singing"] = max(0.0, 1.0 - desired["speech"] - desired["distill_song"]) if "singing" in present_mods else 0.0
        tot_des = sum(desired.values()) or 1.0
        mod_shares = {m: v / tot_des for m, v in desired.items()}

        mod_lang_mass: Dict[Tuple[str, str], float] = {}
        mod_totals: Dict[str, float] = {"singing": 0.0, "distill_song": 0.0, "speech": 0.0}
        for (m_key, lang), cnt in counts.items():
            mass = float(cnt) ** float(temp)
            mod_lang_mass[(m_key, lang)] = mass
            mod_totals[m_key] += mass

        weights = []
        for m_key, lang in keys:
            grp_share = mod_lang_mass[(m_key, lang)] / max(mod_totals[m_key], 1e-9)
            weights.append(mod_shares[m_key] * grp_share / float(counts[(m_key, lang)]))
        return torch.tensor(weights, dtype=torch.double)

    def __len__(self) -> int:
        if not self.use_sampler_idx and self.epoch_samples is not None and self.epoch_samples > 0:
            return min(self.epoch_samples, len(self.records))
        return len(self.records)

    def _sample_acc(self, length: int) -> torch.Tensor:
        if self.acc_paths and random.random() < 0.94:
            if self.musdb_acc_paths and self.other_acc_paths:
                pool = self.musdb_acc_paths if random.random() < self.musdb_prob else self.other_acc_paths
            else:
                pool = self.acc_paths
            p = random.choice(pool)
            try:
                return load_audio_24k_slice(p, length, stereo=self.stereo)
            except Exception:
                pass
        return synthesize_fallback_accompaniment(length, sr=24000)

    def _sample_other_vocal_clip(self, exclude_group: str, target_len: int) -> Optional[torch.Tensor]:
        """Sample a clean vocal waveform from a different song group (for backing vocal or VG ad-lib)."""
        for _ in range(4):
            j = random.randrange(len(self.records))
            if len(self.groups) > 1 and self.rec_group[j] == exclude_group:
                continue
            try:
                w = load_audio_24k(self.records[j]["audio_path"])
                if w.shape[-1] < 12000:
                    continue
                if w.shape[-1] > target_len:
                    st = random.randint(0, w.shape[-1] - target_len)
                    w = w[st : st + target_len]
                return _normalize_rms(w, target_rms=0.1)
            except Exception:
                continue
        return None

    def _select_stitch_indices(self, anchor_idx: int) -> List[int]:
        """Select 1 or more segments to stitch chronologically (same song or cross-lingual mix)."""
        is_sp = str(self.records[anchor_idx].get("modality") or "singing").lower() == "speech"
        p_st_eff = max(self.p_stitch, 0.72) if is_sp else self.p_stitch
        if not self.augment or random.random() >= p_st_eff:
            return [anchor_idx]

        n_want = random.randint(*self.stitch_segs_range)
        # High cross-lingual code-switching ratio for speech (55% ZH/EN/JA/KO/FR/DE/ES rapid turns!)
        p_cross_eff = 0.55 if is_sp else self.p_cross_lang_stitch
        pool = self.speech_indices if (is_sp and len(self.speech_indices) > 4) else (self.singing_indices if len(self.singing_indices) > 4 else None)
        if random.random() < p_cross_eff:
            idxs = [anchor_idx]
            for _ in range(n_want - 1):
                if pool is not None:
                    idxs.append(random.choice(pool))
                else:
                    idxs.append(random.randrange(len(self.records)))
            return idxs

        grp = self.rec_group[anchor_idx]
        grp_list = self.groups.get(grp, [anchor_idx])
        if len(grp_list) <= 1:
            return [anchor_idx]

        try:
            pos = grp_list.index(anchor_idx)
        except ValueError:
            pos = 0
        # Take contiguous chronological window starting around anchor
        max_start = max(0, len(grp_list) - n_want)
        start_pos = min(pos, max_start)
        chosen = grp_list[start_pos : start_pos + n_want]
        return chosen if chosen else [anchor_idx]

    def _append_meta_line(
        self,
        ml: str,
        all_lines: List[str],
        all_units: List[LyricsUnit],
        line_unit_spans: List[Tuple[int, int]],
        line_meta_prior: List[float],
    ):
        li = len(all_lines)
        s_u = len(all_units)
        for m in UNIT_RE.finditer(ml):
            w_txt = m.group(0)
            for stxt, rs, re_ in syllabify_word(w_txt):
                all_units.append(LyricsUnit(stxt, li, m.start() + rs, m.start() + re_))
        e_u = len(all_units)
        if e_u > s_u:
            all_lines.append(ml)
            line_unit_spans.append((s_u, e_u))
            line_meta_prior.append(is_meta_line_prior(ml))

    def _get_distill_song_item(self, rec: dict) -> dict:
        """Load a real stereo commercial track + BS-RoFormer/MoisesDB clean vocal teacher pair.
        Supports random window cropping to `max_samples`, exact 0.0ms timing alignment,
        anti-poisoning `has_offset_gt` & `distill_only` flags, and 20% mono fold-down.
        """
        mix_st = load_audio_24k_stereo(rec["mix_path"])   # [2, Lm]
        cln_st = load_audio_24k_stereo(rec["audio_path"]) # [2, Lc]
        L_tot = min(mix_st.shape[-1], cln_st.shape[-1])
        mix_st = mix_st[:, :L_tot]
        cln_st = cln_st[:, :L_tot]

        # Random crop window if track exceeds effective max_samples (with 20% short-window mix in Stage B!)
        eff_max_samples = self.max_samples
        if self.augment and self.stage == "B" and self.max_duration_sec >= 90.0 and random.random() < self.stage_b_short_prob:
            eff_max_samples = int(random.uniform(28.0, 62.0) * 24000)

        crop_start_n = 0
        if L_tot > eff_max_samples:
            max_st = L_tot - eff_max_samples
            # Pick a crop that contains sung units when lyrics exist
            valid_starts = []
            for lr in rec.get("lines") or []:
                us = lr.get("units") or []
                if us:
                    st_s = max(0, int(float(us[0]["start"]) * 24000) - random.randint(0, int(4.0 * 24000)))
                    valid_starts.append(min(st_s, max_st))
            crop_start_n = random.choice(valid_starts) if valid_starts else random.randint(0, max_st)
            mix_st = mix_st[:, crop_start_n : crop_start_n + eff_max_samples]
            cln_st = cln_st[:, crop_start_n : crop_start_n + eff_max_samples]
        crop_start_sec = crop_start_n / 24000.0
        L = mix_st.shape[-1]
        max_sec = L / 24000.0

        # Normalize mix RMS cleanly, preserving exact mix-to-clean gain ratio!
        m_rms = torch.sqrt((mix_st * mix_st).mean() + 1e-8)
        if m_rms > 1e-5:
            scale = 0.12 / m_rms
            mix_st = mix_st * scale
            cln_st = cln_st * scale
        acc_st = mix_st - cln_st

        # 20% random mono fold-down for stereo->mono invariance
        if self.augment and random.random() < 0.20:
            mm = 0.5 * (mix_st[0] + mix_st[1])
            cm = 0.5 * (cln_st[0] + cln_st[1])
            am = 0.5 * (acc_st[0] + acc_st[1])
            mix_st = torch.stack([mm, mm], dim=0)
            cln_st = torch.stack([cm, cm], dim=0)
            acc_st = torch.stack([am, am], dim=0)

        if not self.stereo:
            mix_wav = mix_st.mean(dim=0)
            clean_wav = cln_st.mean(dim=0)
            acc_wav = acc_st.mean(dim=0)
        else:
            mix_wav, clean_wav, acc_wav = mix_st, cln_st, acc_st

        all_lines: List[str] = []
        all_units: List[LyricsUnit] = []
        line_unit_spans: List[Tuple[int, int]] = []
        line_meta_prior: List[float] = []
        gt_on_frames: List[float] = []
        gt_off_frames: List[float] = []
        sung_unit_indices: List[int] = []

        for lr in rec.get("lines") or []:
            valid_u = []
            for u in lr.get("units") or []:
                s_t = float(u["start"]) - crop_start_sec
                e_t = float(u["end"]) - crop_start_sec
                if s_t < 0.02 or s_t >= max_sec - 0.04:
                    continue
                e_t = min(e_t, max_sec - 0.01)
                if e_t <= s_t + 0.015:
                    e_t = min(max_sec, s_t + 0.02)
                valid_u.append((u["text"], s_t, e_t))
            if not valid_u:
                continue
            li = len(all_lines)
            s_u = len(all_units)
            for utxt, s_t, e_t in valid_u:
                sung_unit_indices.append(len(all_units))
                all_units.append(LyricsUnit(utxt, li, 0, len(utxt)))
                gt_on_frames.append(s_t * 100.0)
                gt_off_frames.append(e_t * 100.0)
            all_lines.append(lr.get("text", " ".join(x[0] for x in valid_u)))
            line_unit_spans.append((s_u, len(all_units)))
            line_meta_prior.append(0.02)

        distill_only = bool(rec.get("distill_only", False)) or (len(sung_unit_indices) < 2)
        if not all_units:
            # Dummy 1-unit placeholder so text encoder forward runs cleanly while distill_only=True masks alignment loss
            all_lines = ["a"]
            all_units = [LyricsUnit("a", 0, 0, 1)]
            line_unit_spans = [(0, 1)]
            line_meta_prior = [0.02]

        parsed = ParsedLyrics(
            lines=all_lines,
            units=all_units,
            line_unit_spans=line_unit_spans,
            line_meta_prior=line_meta_prior,
        )
        enc = self.tok_helper.encode_units(parsed)

        T = L // 240 + 1
        frame_unit_id = torch.full((T,), -1, dtype=torch.long)
        frame_substate = torch.zeros((T,), dtype=torch.long)
        vocal_target = torch.zeros((T,), dtype=torch.float32)
        frame_ipa_id = torch.full((T,), -100, dtype=torch.long)

        if not distill_only:
            for u_idx, tau_on, tau_off in zip(sung_unit_indices, gt_on_frames, gt_off_frames):
                f_on = max(0, min(T - 1, int(math.floor(tau_on + 0.5))))
                f_off = max(f_on + 1, min(T - 1, int(math.floor(tau_off + 0.5))))
                if f_off >= T:
                    f_off = T - 1
                    f_on = max(0, f_off - 1)
                frame_unit_id[f_on : f_off + 1] = u_idx
                vocal_target[f_on : f_off + 1] = 1.0
                span = f_off - f_on + 1
                if span <= 2:
                    frame_substate[f_on] = 1
                    frame_substate[f_off] = 3
                elif span <= 4:
                    frame_substate[f_on] = 1
                    frame_substate[f_on + 1 : f_off] = 2
                    frame_substate[f_off] = 3
                else:
                    frame_substate[f_on : f_on + 2] = 1
                    frame_substate[f_on + 2 : f_off - 1] = 2
                    frame_substate[f_off - 1 : f_off + 1] = 3

        bnd_on_target = build_gaussian_boundary_target(T, gt_on_frames, sigma=1.2)
        bnd_off_target = build_gaussian_boundary_target(T, gt_off_frames, sigma=1.2)
        is_exact_flag = bool(rec.get("is_exact", False)) and (not distill_only)
        has_offset_gt = bool(rec.get("has_offset_gt", False)) and is_exact_flag

        return {
            "id": rec["id"],
            "mix_wav": mix_wav,
            "clean_wav": clean_wav,
            "acc_wav": acc_wav,
            "audio_len_10ms": T,
            "is_exact": is_exact_flag,
            "has_offset_gt": has_offset_gt,
            "distill_only": distill_only,
            "domain_id": 0 if is_exact_flag else 1,
            "token_ids": enc["token_ids"],
            "unit_tok_spans": enc["unit_tok_spans"],
            "jamo_ids": enc["jamo_ids"],
            "byte_ids": enc["byte_ids"],
            "byte_lens": enc["byte_lens"],
            "num_units": len(all_units),
            "line_unit_spans": line_unit_spans,
            "line_meta_prior": torch.tensor(line_meta_prior, dtype=torch.float32),
            "frame_unit_id": frame_unit_id,
            "frame_substate": frame_substate,
            "frame_ipa_id": frame_ipa_id,
            "bnd_on_target": bnd_on_target,
            "bnd_off_target": bnd_off_target,
            "vocal_target": vocal_target,
            "gt_on_frames": torch.tensor(gt_on_frames, dtype=torch.float32),
            "gt_off_frames": torch.tensor(gt_off_frames, dtype=torch.float32),
            "sung_unit_indices": sung_unit_indices,
        }

    def __getitem__(self, idx: int) -> dict:
        if (not self.use_sampler_idx) and self.epoch_samples is not None and self.augment:
            anchor_idx = random.randrange(len(self.records))
        else:
            anchor_idx = idx % len(self.records)

        anchor_rec = self.records[anchor_idx]
        if anchor_rec.get("mix_path"):
            try:
                return self._get_distill_song_item(anchor_rec)
            except Exception:
                # Fallback to a clean singing record if a commercial track failed to decode
                for _ in range(5):
                    alt = self.records[random.randrange(len(self.records))]
                    if not alt.get("mix_path"):
                        anchor_rec = alt
                        break
        anchor_grp = self.rec_group[anchor_idx]
        is_speech_anchor = str(anchor_rec.get("modality") or "singing").lower() == "speech"
        seg_indices = self._select_stitch_indices(anchor_idx)

        # Stage B dynamic mixed-length window (80% full 150-210s + 20% 28-62s prevents short-clip regression!)
        eff_max_dur = self.max_duration_sec
        if self.augment and self.stage == "B" and self.max_duration_sec >= 90.0 and random.random() < self.stage_b_short_prob:
            eff_max_dur = random.uniform(28.0, 62.0)
        eff_max_samples = int(eff_max_dur * 24000)

        # Build stitched dry vocal waveform + shifted exact unit timestamps + optional VG ad-lib spans
        wav_pieces: List[torch.Tensor] = []
        cur_samples = 0

        # Leading instrumental intro pad (shorter for natural speech/TTS anchors)
        lead_pad_sec = 0.0
        if self.augment and random.random() < (0.45 if is_speech_anchor else self.p_intro_pad):
            hi_cap = 5.0 if is_speech_anchor else self.intro_pad_range[1]
            hi_intro = min(hi_cap, eff_max_dur * 0.35)
            lo_intro = min(0.2 if is_speech_anchor else self.intro_pad_range[0], hi_intro)
            lead_pad_sec = random.uniform(lo_intro, hi_intro)
        lead_pad_n = int(round(lead_pad_sec * 24000))
        if lead_pad_n > 0:
            wav_pieces.append(torch.zeros(lead_pad_n, dtype=torch.float32))
            cur_samples += lead_pad_n

        all_lines: List[str] = []
        all_units: List[LyricsUnit] = []
        line_unit_spans: List[Tuple[int, int]] = []
        line_meta_prior: List[float] = []
        gt_on_frames: List[float] = []
        gt_off_frames: List[float] = []
        sung_unit_indices: List[int] = []
        vg_sample_spans: List[Tuple[int, int]] = []  # unannotated vocal ad-lib sample intervals
        gt_ipa_spans: List[Tuple[int, float, float]] = []  # (ipa_id, start_sec, end_sec)

        # Optional 1..4 unsung header metadata lines at start
        if self.augment and random.random() < self.p_meta_inject:
            n_meta = random.randint(1, 4 if self.stage == "B" else 2)
            meta_pool = SYNTH_HEADER_META_LINES + SYNTH_SECTION_TAGS[:5]
            for ml in random.sample(meta_pool, min(n_meta, len(meta_pool))):
                self._append_meta_line(ml, all_lines, all_units, line_unit_spans, line_meta_prior)

        # Track large silent gaps where a VG vocal ad-lib / background chatter can optionally be placed
        candidate_vg_gaps: List[Tuple[int, int]] = []
        min_vg_gap = int(1.2 * 24000) if is_speech_anchor else int(3.0 * 24000)
        if lead_pad_n >= min_vg_gap:
            pad_margin = int(0.15 * 24000) if is_speech_anchor else int(0.5 * 24000)
            candidate_vg_gaps.append((pad_margin, lead_pad_n - pad_margin))

        is_exact_all = True
        segs_added = 0
        for s_ord, r_i in enumerate(seg_indices):
            r = self.records[r_i]
            try:
                sw = _normalize_rms(load_audio_24k(r["audio_path"]), target_rms=0.1)
            except Exception:
                continue

            # Fast exact tempo/speed perturbation (teaches fast English pop, rap & speech cadence!)
            eff_rate = 1.0
            if self.augment and self.p_tempo_perturb > 0.0 and random.random() < self.p_tempo_perturb:
                # 62% speed-up (1.06..1.35x for fast pop/rap), 38% slow-down (0.86..0.97x for ballads)
                raw_rate = random.uniform(1.06, 1.35) if random.random() < 0.62 else random.uniform(0.86, 0.97)
                new_freq = int(round((24000.0 / raw_rate) / 200.0)) * 200
                new_freq = max(17000, min(28600, new_freq))
                if new_freq != 24000:
                    sw = torchaudio.functional.resample(sw.unsqueeze(0), 24000, new_freq).squeeze(0)
                    eff_rate = 24000.0 / float(new_freq)

            # Insert gap / interlude between stitched segments
            if segs_added > 0:
                if self.stage == "B":
                    # Bimodal: 65% natural phrase pause (0.4..3.5s), 35% real instrumental interlude (8..26s)
                    if random.random() < 0.35:
                        gap_sec = random.uniform(8.0, min(26.0, self.max_duration_sec * 0.22))
                    else:
                        gap_sec = random.uniform(0.4, 3.5)
                else:
                    gap_sec = random.uniform(0.3, 3.5)
                gap_n = int(round(gap_sec * 24000))
                # Stop stitching before overflowing eff_max_samples
                if cur_samples + gap_n + sw.shape[-1] > eff_max_samples - int(0.5 * 24000):
                    break
                if gap_n >= (int(1.2 * 24000) if is_speech_anchor else int(2.8 * 24000)):
                    gm = int(0.15 * 24000) if is_speech_anchor else int(0.4 * 24000)
                    candidate_vg_gaps.append((cur_samples + gm, cur_samples + gap_n - gm))
                wav_pieces.append(torch.zeros(gap_n, dtype=torch.float32))
                cur_samples += gap_n

                # Optionally inject a mid-song unsung section tag ([Chorus]/[Bridge]/[Interlude])
                if self.augment and random.random() < self.p_mid_meta:
                    self._append_meta_line(
                        random.choice(SYNTH_SECTION_TAGS),
                        all_lines, all_units, line_unit_spans, line_meta_prior,
                    )
            else:
                if cur_samples + sw.shape[-1] > eff_max_samples:
                    sw = sw[: max(24000, eff_max_samples - cur_samples)]

            seg_offset_sec = cur_samples / 24000.0
            seg_max_sec = (cur_samples + sw.shape[-1]) / 24000.0

            added_any_u = False
            for lr in r["lines"]:
                valid_u = []
                for u in lr["units"]:
                    s_t = float(u["start"]) / eff_rate + seg_offset_sec
                    e_t = float(u["end"]) / eff_rate + seg_offset_sec
                    if s_t >= seg_max_sec - 0.03:
                        continue
                    e_t = min(e_t, seg_max_sec - 0.01)
                    if e_t <= s_t + 0.015:
                        e_t = min(seg_max_sec, s_t + 0.02)
                    valid_u.append((u["text"], s_t, e_t))
                    phs_u = u.get("phs")
                    if phs_u:
                        for p_ent in phs_u:
                            if len(p_ent) >= 3:
                                ps_t = float(p_ent[1]) / eff_rate + seg_offset_sec
                                pe_t = min(float(p_ent[2]) / eff_rate + seg_offset_sec, seg_max_sec - 0.005)
                                if pe_t > ps_t + 0.004:
                                    gt_ipa_spans.append((phoneme_to_ipa_id(p_ent[0]), ps_t, pe_t))
                if not valid_u:
                    continue
                li = len(all_lines)
                s_u = len(all_units)
                for utxt, s_t, e_t in valid_u:
                    u_idx = len(all_units)
                    all_units.append(LyricsUnit(utxt, li, 0, len(utxt)))
                    sung_unit_indices.append(u_idx)
                    gt_on_frames.append(s_t * 100.0)
                    gt_off_frames.append(e_t * 100.0)
                e_u = len(all_units)
                all_lines.append(lr.get("text", "".join(x[0] for x in valid_u)))
                line_unit_spans.append((s_u, e_u))
                line_meta_prior.append(0.02)
                added_any_u = True

            if added_any_u:
                wav_pieces.append(sw)
                cur_samples += sw.shape[-1]
                is_exact_all = is_exact_all and bool(r.get("is_exact", True))
                segs_added += 1

        # Trailing instrumental outro pad
        if self.augment and cur_samples < eff_max_samples - int(1.0 * 24000):
            outro_hi = 6.0 if self.stage == "B" else 2.0
            outro_sec = random.uniform(0.3, min(outro_hi, (eff_max_samples - cur_samples) / 24000.0))
            outro_n = int(round(outro_sec * 24000))
            if outro_n > 0:
                wav_pieces.append(torch.zeros(outro_n, dtype=torch.float32))
                cur_samples += outro_n

        if not wav_pieces or not sung_unit_indices:
            # Safe fallback to clean anchor segment
            wav = _normalize_rms(load_audio_24k(anchor_rec["audio_path"]), target_rms=0.1)[: eff_max_samples]
            max_sec = wav.shape[-1] / 24000.0
            all_lines, all_units, line_unit_spans, line_meta_prior = [], [], [], []
            gt_on_frames, gt_off_frames, sung_unit_indices = [], [], []
            gt_ipa_spans = []
            for lr in anchor_rec["lines"]:
                valid_u = [
                    (u["text"], float(u["start"]), min(float(u["end"]), max_sec - 0.01))
                    for u in lr["units"]
                    if float(u["start"]) < max_sec - 0.03
                ]
                if not valid_u:
                    continue
                li = len(all_lines)
                s_u = len(all_units)
                for utxt, s_t, e_t in valid_u:
                    e_t = max(e_t, min(max_sec, s_t + 0.02))
                    sung_unit_indices.append(len(all_units))
                    all_units.append(LyricsUnit(utxt, li, 0, len(utxt)))
                    gt_on_frames.append(s_t * 100.0)
                    gt_off_frames.append(e_t * 100.0)
                all_lines.append(lr.get("text", "".join(x[0] for x in valid_u)))
                line_unit_spans.append((s_u, len(all_units)))
                line_meta_prior.append(0.02)
            is_exact_all = bool(anchor_rec.get("is_exact", True))
        else:
            wav = torch.cat(wav_pieces, dim=0)
            if wav.shape[-1] > eff_max_samples:
                wav = wav[: eff_max_samples]

        # Optionally splice 1 unannotated VG vocal ad-lib (or background chatter in speech pauses!)
        p_vg_eff = 0.55 if is_speech_anchor else self.p_vg_adlib
        if self.augment and candidate_vg_gaps and random.random() < p_vg_eff:
            g_lo, g_hi = random.choice(candidate_vg_gaps)
            avail = min(g_hi, wav.shape[-1]) - g_lo
            min_avail = int(0.9 * 24000) if is_speech_anchor else int(1.6 * 24000)
            if avail >= min_avail:
                vg_len = min(avail, int(random.uniform(0.8, 3.4) * 24000))
                vg_clip = self._sample_other_vocal_clip(anchor_grp, vg_len)
                if vg_clip is not None and vg_clip.shape[-1] >= int(0.6 * 24000):
                    vl = min(vg_clip.shape[-1], avail)
                    st_pos = g_lo + random.randint(0, max(0, avail - vl))
                    # Soft fade-in/out 30ms to avoid clicks, realistic background level (-4..-10 dB)
                    clip = vg_clip[:vl].clone() * random.uniform(0.32, 0.68)
                    fade = min(720, vl // 4)
                    if fade > 0:
                        ramp = torch.linspace(0.0, 1.0, fade)
                        clip[:fade] *= ramp
                        clip[-fade:] *= ramp.flip(0)
                    wav[st_pos : st_pos + vl] = wav[st_pos : st_pos + vl] + clip
                    vg_sample_spans.append((st_pos, st_pos + vl))

        parsed = ParsedLyrics(
            lines=all_lines,
            units=all_units,
            line_unit_spans=line_unit_spans,
            line_meta_prior=line_meta_prior,
        )
        enc = self.tok_helper.encode_units(parsed)

        # Build exact 10ms frame targets (T = floor(L / 240) + 1 matching center=True STFT!)
        T = wav.shape[-1] // 240 + 1
        frame_unit_id = torch.full((T,), -1, dtype=torch.long)
        frame_substate = torch.zeros((T,), dtype=torch.long)  # 0=NV, 1=On, 2=Sus, 3=Off, 4=VG
        vocal_target = torch.zeros((T,), dtype=torch.float32)

        # Mark unannotated VG ad-lib frames first (substate=4, vocal_target=1.0)
        for s_lo, s_hi in vg_sample_spans:
            f_lo = max(0, min(T - 1, s_lo // 240))
            f_hi = max(f_lo + 1, min(T, s_hi // 240))
            frame_substate[f_lo:f_hi] = 4
            vocal_target[f_lo:f_hi] = 1.0

        for u_idx, tau_on, tau_off in zip(sung_unit_indices, gt_on_frames, gt_off_frames):
            f_on = max(0, min(T - 1, int(math.floor(tau_on + 0.5))))
            f_off = max(f_on + 1, min(T - 1, int(math.floor(tau_off + 0.5))))
            if f_off >= T:
                f_off = T - 1
                f_on = max(0, f_off - 1)
            frame_unit_id[f_on : f_off + 1] = u_idx
            vocal_target[f_on : f_off + 1] = 1.0
            span = f_off - f_on + 1
            if span <= 2:
                frame_substate[f_on] = 1
                frame_substate[f_off] = 3
            elif span <= 4:
                frame_substate[f_on] = 1
                frame_substate[f_on + 1 : f_off] = 2
                frame_substate[f_off] = 3
            else:
                frame_substate[f_on : f_on + 2] = 1
                frame_substate[f_on + 2 : f_off - 1] = 2
                frame_substate[f_off - 1 : f_off + 1] = 3

        bnd_on_target = build_gaussian_boundary_target(T, gt_on_frames, sigma=1.2)
        bnd_off_target = build_gaussian_boundary_target(T, gt_off_frames, sigma=1.2)
        frame_ipa_id = torch.full((T,), -100, dtype=torch.long)
        if gt_ipa_spans:
            # Mark non-vocal silence frames as class 0, then paint exact 10ms phoneme IDs!
            frame_ipa_id[frame_substate == 0] = 0
            for pid, ps_t, pe_t in gt_ipa_spans:
                f0 = max(0, min(T - 1, int(math.floor(ps_t * 100.0 + 0.5))))
                f1 = max(f0 + 1, min(T, int(math.floor(pe_t * 100.0 + 0.5)) + 1))
                frame_ipa_id[f0:f1] = int(pid)

        # Dynamic mastering accompaniment mixing (+ multi-talker babble & far-field reverb for noisy speech!)
        clean_wav = _normalize_rms(wav, target_rms=0.1)
        eff_p_mix = 0.76 if is_speech_anchor else self.p_mix_acc
        eff_snr = (4.5, 16.0) if is_speech_anchor else ((-9.0, 12.0) if self.stereo else self.snr_range)
        eff_p_back = 0.55 if is_speech_anchor else self.p_backing
        if self.augment and random.random() < eff_p_mix:
            backing_v = None
            if random.random() < eff_p_back:
                backing_v = self._sample_other_vocal_clip(anchor_grp, wav.shape[-1])
                # For noisy speech, 50% layer a 2nd competing speaker to form realistic multi-talker babble!
                if is_speech_anchor and backing_v is not None and random.random() < 0.50:
                    bv2 = self._sample_other_vocal_clip(anchor_grp, wav.shape[-1])
                    if bv2 is not None:
                        L_b = max(backing_v.shape[-1], bv2.shape[-1])
                        b1 = F.pad(backing_v, (0, L_b - backing_v.shape[-1]))
                        b2 = F.pad(bv2, (0, L_b - bv2.shape[-1]))
                        backing_v = 0.65 * b1 + 0.65 * b2
            # For noisy speech, mix diverse non-musical environmental noise (train/horn/clicks/rain) + babble + optional BGM!
            if is_speech_anchor:
                r_bg = random.random()
                if r_bg < 0.42:
                    # Pure environmental chaos (street/subway/office clicks/alarm/rain) + competing babble
                    acc = synthesize_env_noise_stereo(wav.shape[-1], sr=24000)
                elif r_bg < 0.72:
                    # Music BGM + layered environmental chaos (cafe/street music + traffic/clicks)
                    m_acc = self._sample_acc(wav.shape[-1])
                    if m_acc.ndim == 1:
                        m_acc = torch.stack([m_acc, m_acc], dim=0)
                    env_n = synthesize_env_noise_stereo(wav.shape[-1], sr=24000)
                    L_a = min(m_acc.shape[-1], env_n.shape[-1])
                    acc = 0.60 * m_acc[:, :L_a] + 0.55 * env_n[:, :L_a]
                elif backing_v is not None:
                    acc = None
                else:
                    acc = self._sample_acc(wav.shape[-1])
            else:
                acc = self._sample_acc(wav.shape[-1])
            if self.stereo:
                mix_wav, target_lead, eff_acc = mix_clean_with_accompaniment_stereo(
                    lead_dry=wav,
                    acc_wav=acc,
                    backing_vocal=backing_v,
                    sr=24000,
                    snr_range=eff_snr,
                    p_reverb=0.48 if is_speech_anchor else 0.75,
                    p_doubling=0.0 if is_speech_anchor else 0.40,
                    p_overdrive=0.0 if is_speech_anchor else 0.18,
                    p_metal_adv=0.0 if is_speech_anchor else 0.22,
                    p_backing=1.0 if backing_v is not None else 0.0,
                    p_mastering=0.45 if is_speech_anchor else 0.82,
                    p_mono_fold=0.50 if is_speech_anchor else 0.25,
                )
            else:
                mix_wav, target_lead, eff_acc = mix_clean_with_accompaniment(
                    lead_dry=wav,
                    acc_wav=acc,
                    backing_vocal=backing_v,
                    sr=24000,
                    snr_range=eff_snr,
                    p_reverb=0.25 if is_speech_anchor else 0.75,
                    p_doubling=0.0 if is_speech_anchor else 0.35,
                    p_backing=1.0 if backing_v is not None else 0.0,
                    p_mastering=0.40 if is_speech_anchor else 0.80,
                )
        else:
            if self.stereo:
                mix_wav = torch.stack([clean_wav, clean_wav], dim=0)
                target_lead = mix_wav.clone()
                eff_acc = torch.zeros_like(mix_wav)
            else:
                mix_wav = clean_wav
                target_lead = clean_wav
                eff_acc = torch.zeros_like(clean_wav)

        return {
            "id": anchor_rec["id"],
            "mix_wav": mix_wav,
            "clean_wav": target_lead,
            "acc_wav": eff_acc,
            "audio_len_10ms": T,
            "is_exact": is_exact_all,
            "has_offset_gt": is_exact_all,
            "distill_only": False,
            "domain_id": 0 if is_exact_all else 1,
            "token_ids": enc["token_ids"],
            "unit_tok_spans": enc["unit_tok_spans"],
            "jamo_ids": enc["jamo_ids"],
            "byte_ids": enc["byte_ids"],
            "byte_lens": enc["byte_lens"],
            "num_units": len(all_units),
            "line_unit_spans": line_unit_spans,
            "line_meta_prior": torch.tensor(line_meta_prior, dtype=torch.float32),
            "frame_unit_id": frame_unit_id,
            "frame_substate": frame_substate,
            "frame_ipa_id": frame_ipa_id,
            "bnd_on_target": bnd_on_target,
            "bnd_off_target": bnd_off_target,
            "vocal_target": vocal_target,
            "gt_on_frames": torch.tensor(gt_on_frames, dtype=torch.float32),
            "gt_off_frames": torch.tensor(gt_off_frames, dtype=torch.float32),
            "sung_unit_indices": sung_unit_indices,
        }


def collate_hypersync_batch(items: List[dict]) -> dict:
    B = len(items)
    max_wav = max(x["mix_wav"].shape[-1] for x in items)
    max_T = max_wav // 240 + 1
    max_tok = max(x["token_ids"].shape[0] for x in items)
    max_N = max(x["num_units"] for x in items)
    is_stereo = any(x["mix_wav"].ndim == 2 for x in items)

    if is_stereo:
        mix_wav = torch.zeros((B, 2, max_wav), dtype=torch.float32)
        clean_wav = torch.zeros((B, 2, max_wav), dtype=torch.float32)
        acc_wav = torch.zeros((B, 2, max_wav), dtype=torch.float32)
    else:
        mix_wav = torch.zeros((B, max_wav), dtype=torch.float32)
        clean_wav = torch.zeros((B, max_wav), dtype=torch.float32)
        acc_wav = torch.zeros((B, max_wav), dtype=torch.float32)
    audio_lens = torch.zeros((B,), dtype=torch.long)

    token_ids = torch.zeros((B, max_tok), dtype=torch.long)
    token_mask = torch.zeros((B, max_tok), dtype=torch.bool)
    jamo_ids = torch.zeros((B, max_N, 3), dtype=torch.long)
    byte_ids = torch.zeros((B, max_N, 16), dtype=torch.long)
    byte_lens = torch.ones((B, max_N), dtype=torch.long)
    unit_mask = torch.zeros((B, max_N), dtype=torch.bool)

    frame_unit_id = torch.full((B, max_T), -1, dtype=torch.long)
    frame_substate = torch.zeros((B, max_T), dtype=torch.long)
    frame_ipa_id = torch.full((B, max_T), -100, dtype=torch.long)
    bnd_on_target = torch.zeros((B, max_T), dtype=torch.float32)
    bnd_off_target = torch.zeros((B, max_T), dtype=torch.float32)
    vocal_target = torch.zeros((B, max_T), dtype=torch.float32)

    for b, x in enumerate(items):
        L = x["mix_wav"].shape[-1]
        T = x["audio_len_10ms"]
        lt = x["token_ids"].shape[0]
        nu = x["num_units"]
        if is_stereo:
            mw = x["mix_wav"]
            cw = x["clean_wav"]
            aw = x["acc_wav"]
            mix_wav[b, :, :L] = mw if mw.ndim == 2 else mw.unsqueeze(0).expand(2, L)
            clean_wav[b, :, :L] = cw if cw.ndim == 2 else cw.unsqueeze(0).expand(2, L)
            acc_wav[b, :, :L] = aw if aw.ndim == 2 else aw.unsqueeze(0).expand(2, L)
        else:
            mix_wav[b, :L] = x["mix_wav"]
            clean_wav[b, :L] = x["clean_wav"]
            acc_wav[b, :L] = x["acc_wav"]
        audio_lens[b] = T
        token_ids[b, :lt] = x["token_ids"]
        token_mask[b, :lt] = True
        jamo_ids[b, :nu] = x["jamo_ids"]
        byte_ids[b, :nu] = x["byte_ids"]
        byte_lens[b, :nu] = x["byte_lens"]
        unit_mask[b, :nu] = True
        frame_unit_id[b, :T] = x["frame_unit_id"]
        frame_substate[b, :T] = x["frame_substate"]
        if "frame_ipa_id" in x:
            frame_ipa_id[b, :T] = x["frame_ipa_id"]
        bnd_on_target[b, :T] = x["bnd_on_target"]
        bnd_off_target[b, :T] = x["bnd_off_target"]
        vocal_target[b, :T] = x["vocal_target"]

    return {
        "ids": [x["id"] for x in items],
        "mix_wav": mix_wav,
        "clean_wav": clean_wav,
        "acc_wav": acc_wav,
        "audio_lens_10ms": audio_lens,
        "is_exact": torch.tensor([x["is_exact"] for x in items], dtype=torch.bool),
        "has_offset_gt": torch.tensor([x.get("has_offset_gt", x["is_exact"]) for x in items], dtype=torch.bool),
        "distill_only": torch.tensor([x.get("distill_only", False) for x in items], dtype=torch.bool),
        "domain_ids": torch.tensor([x["domain_id"] for x in items], dtype=torch.long),
        "token_ids": token_ids,
        "token_mask": token_mask,
        "unit_tok_spans": [x["unit_tok_spans"] for x in items],
        "jamo_ids": jamo_ids,
        "byte_ids": byte_ids,
        "byte_lens": byte_lens,
        "unit_mask": unit_mask,
        "line_unit_spans": [x["line_unit_spans"] for x in items],
        "line_meta_prior": [x["line_meta_prior"] for x in items],
        "frame_unit_id": frame_unit_id,
        "frame_substate": frame_substate,
        "frame_ipa_id": frame_ipa_id,
        "bnd_on_target": bnd_on_target,
        "bnd_off_target": bnd_off_target,
        "vocal_target": vocal_target,
        "gt_on_frames": [x["gt_on_frames"] for x in items],
        "gt_off_frames": [x["gt_off_frames"] for x in items],
        "sung_unit_indices": [x["sung_unit_indices"] for x in items],
    }
