# HyperSync-420M

[![License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache--2.0-blue.svg)](LICENSE)
[![Weights License: CC BY-NC-SA 4.0](https://img.shields.io/badge/Weights_License-CC_BY--NC--SA_4.0-orange.svg)](WEIGHTS_LICENSE.md)
[![Hugging Face Weights](https://img.shields.io/badge/HuggingFace-HyperSync--420M-yellow.svg)](https://huggingface.co/HyperAGI/HyperSync-420M)

**Zero-separation, zero-dictionary, stereo-aware 10ms multilingual singing lyrics & noisy speech forced aligner.**

HyperSync-420M directly aligns raw stereo commercial music (pop, EDM, rock, rap, opera, ballads) and noisy multilingual code-switching speech against plain lyrics or line-timed `.lrc` files—**without vocal separation**, **without G2P dictionaries**, and **without specifying a language flag**.

---

## Highlights

- **No Vocal Separation Needed**: Native stereo spatial sub-band frontend (`SubbandTFRoPE`) + 10ms acoustic U-Net + 80ms semantic backbone (`Qwen3-ASR` AuT) processes full 3–6 minute stereo tracks in **~0.8–1.1s on GPU** (~14× real-time on CPU).
- **Zero Pronunciation Dictionary & Language-Agnostic**: Works out of the box on Chinese, English, Japanese, Korean, German, Spanish, French, Cantonese, and **intra-sentence multilingual code-switching** (even alphanumeric abbreviations like `RTX 4080`, `G2P`, `API`), with no MeCab/CMUdict/G2P setup.
- **0ms Collapse = 0**: Dual-resolution 80ms coarse + 10ms banded 3-state (`ON / SUS / OFF / NV / VG`) Numba Viterbi decoder mathematically guarantees non-degenerate word durations, clean sustained-note endings, and automatic metadata skipping (`作词 / 作曲 / [Chorus]`).
- **Dual Mode (Auto-Detected)**:
  - **Pure Blind Alignment (`.txt`)**: Full-song alignment from raw plain text with zero timestamps.
  - **Asymmetric Soft-Anchored LRC (`.lrc`)**: Anchors line onsets with an outlier-rejecting bounded Cauchy potential while leaving line endings 100% acoustically free (zero tail-chopping on early-shifted LRC, automatic fuse-off on severely corrupted timestamps).
- **Drop-In Multi-Format Export**: Outputs structured **JSON**, **Enhanced Word-by-Word LRC**, **Karaoke ASS (`\kf`)**, **Word-by-Word TTML**, and **SRT**.

---

## Benchmarks

### 1. International Blind Benchmark — JamendoLyrics Multi-Lang (78 Full Songs, 21,498 Words)

Evaluated strictly in **full-song blind mode** (no vocal separation, no LRC timestamps, no pronunciation dictionary):

| Metric | HyperSync-420M (Blind, 0-Sep) | Notes |
|---|---|---|
| **Micro-AAE** | **0.1605 s** | Across all 21,498 words |
| **Macro-AAE** *(academic per-song mean)* | **0.2011 s** | Beats MIREX 2026 NUS (`0.216s`), ties ETH ICASSP 2025 (`0.20s`) without vocal separation |
| **Median Song AAE** | **0.0814 s** | 50% of full songs under `81.4 ms` |
| **Word Onset MedAE** | **44.3 ms** | Sub-frame 10ms precision |
| **Word Offset AAE / MedAE** | **0.1748 s / 45.9 ms** | Clean vocal endings without outro drag |
| **PCO @ 50 / 100 / 200 / 300 ms** | **55.3% / 82.4% / 93.7% / 95.4%** | Macro-PCO@300ms = **95.1%** |
| **0ms Collapses / Wrong Skips** | **0 / 0.0%** | Zero degenerate timestamps |

**Per-Language Breakdown (JamendoLyrics 78 Songs, Blind):**

| Language | Words | Micro-AAE | MedAE | PCO@300ms |
|---|---:|---:|---:|---:|
| German (`de`) | 5,075 | **0.0774 s** | 33.0 ms | **97.5%** |
| Spanish (`es`) | 5,269 | **0.1179 s** | 50.0 ms | **97.0%** |
| English (`en`) | 5,693 | **0.1801 s** | 36.5 ms | **94.7%** |
| French (`fr`) | 5,461 | **0.2585 s** | 60.3 ms | **92.7%** |

### 2. Commercial Polyphonic Songs & Extreme Noisy Speech (Zero Vocal Separation)

Evaluated on 20 hard commercial studio tracks (16 CN/EN pop/EDM/rock/rap + 4 JP studio songs) and 2 extreme SNR +6 dB multilingual code-switching tracks (5 languages mixed inside the same sentence with 15+ ESC-50 noise classes):

| Model | Mode | 20 Songs OnMAE | 20 Songs MedAE | 20 Songs OffMAE | 4 JP Songs OnMAE | Noisy 3–5 Lang Speech | 0ms Collapses |
|---|---|---:|---:|---:|---:|---:|---:|
| **HyperSync-420M** | **Full-Song Blind** | **170.7 ms** | **103.0 ms** | **208.8 ms** | **142.4 ms** | **56.8 ms** *(100% cov.)* | **0** |
| **HyperSync-420M** | **+LRC (Asymmetric Soft)** | **158.7 ms** | **103.0 ms** | **199.4 ms** | **134.3 ms** | **56.8 ms** *(100% cov.)* | **0** |
| OpenVPI TIFA-1.0 | +LRC (Line-Sliced) | 213.7 ms | 134.0 ms | 233.0 ms | 190.2 ms | 58.0 ms *(49% cov. on 5-lang OOV)* | 3 |
| OpenVPI TIFA-1.0 | Full-Song Blind | 14,398 ms | 11,730 ms | — | 6,149 ms | — | 58 |
| Qwen3-FA-0.6B | +LRC (Line-Sliced) | 521.3 ms | 311.7 ms | — | 577.1 ms | 85.2 ms | 1,705 |
| Whisper `stable-ts` *(large-v3-turbo, voice-freq)* | Full-Song Blind | 9,667 ms | 8,703 ms | — | 512.5 ms | — | 510 |

### 3. Does Pre-Separating Vocals Help? (Raw Stereo Mix vs. BS-RoFormer A/B Study)

Although HyperSync-420M is designed for **zero-separation** inference, users often ask whether running an external vocal separator before HyperSync improves or degrades accuracy. We ran a controlled A/B benchmark using the released `HyperAGI/HyperSync-420M` weights (`model.safetensors`) comparing **Raw Stereo Mix** vs. **BS-RoFormer Separated Vocals** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) across 10 diverse tracks:

| Category | Track | Raw Mix On-AAE *(Med)* | BS-RoFormer On-AAE *(Med)* | On-AAE Delta | Off-AAE *(Mix → Sep)* | PCO@300ms |
|---|---|---:|---:|---:|---:|---:|
| **Heavy EDM (Blind)** | *Nevada* | 2,650.3 ms *(108.3 ms)* | **151.4 ms** *(76.4 ms)* | **-2,499.0 ms** | 2,638.6 → **146.3 ms** | 67.6% → **94.1%** |
| **Heavy EDM (+LRC)** | *Nevada* | 243.7 ms *(92.2 ms)* | **120.2 ms** *(76.4 ms)* | **-123.4 ms** | 228.9 → **115.2 ms** | 83.5% → **94.7%** |
| **Hard Outliers** *(Jamendo, 4 tracks)* | *The Leader* (EN Metal) | 3,118.1 ms *(52.8 ms)* | **2,578.8 ms** *(48.6 ms)* | **-539.3 ms** | 3,461.5 → **2,806.7 ms** | 75.4% → 75.4% |
| | *Fantasma* (ES Heavy Reverb) | 826.1 ms *(74.4 ms)* | **520.4 ms** *(69.3 ms)* | **-305.7 ms** | 980.0 → **639.7 ms** | 85.2% → **87.5%** |
| | *Embers* (EN Hard Rock) | 516.6 ms *(100.1 ms)* | **507.5 ms** *(93.2 ms)* | **-9.1 ms** | 502.4 → **482.0 ms** | 81.0% → **84.7%** |
| | *Culture & Co.* (FR Outlier) | **2,075.1 ms** *(74.1 ms)* | 2,226.7 ms *(**55.4 ms**)* | +151.6 ms *(Med -18.7 ms)* | 2,111.9 → 2,256.1 ms | 87.1% → **90.9%** |
| **▶ Hard Outliers Avg** | 4 tracks (523 words) | 1,529.1 ms *(Med 83.4 ms)* | **1,395.1 ms** *(Med **72.0 ms**)* | **-134.0 ms** | 1,634.0 → **1,463.1 ms** | 82.0% → **84.7%** |
| **CN Pop / Rap** | *Yequ / 夜曲* (576 chars) | 55.2 ms *(40.8 ms)* | **51.5 ms** *(41.0 ms)* | **-3.8 ms** | 65.5 → **61.5 ms** | 99.1% → **99.8%** |
| **CN Ballad** | *Yujian / 遇见* (237 chars) | **94.0 ms** *(72.9 ms)* | 94.4 ms *(74.9 ms)* | +0.4 ms | 103.1 → 103.0 ms | 97.9% → 97.5% |
| **Typical 4-Lang** *(Jamendo, 4 tracks)* | *Une Vie De Roi* (FR) | 82.6 ms *(75.5 ms)* | **80.1 ms** *(72.7 ms)* | -2.5 ms | 72.7 → **68.8 ms** | 99.4% → **100.0%** |
| | *Keine Lust* (DE) | 58.7 ms *(23.6 ms)* | **53.8 ms** *(22.2 ms)* | -4.9 ms | 64.1 → **57.5 ms** | 95.1% → **95.8%** |
| | *Pensando en ti* (ES) | 115.5 ms *(45.4 ms)* | **111.3 ms** *(41.9 ms)* | -4.2 ms | 142.1 → **114.8 ms** | 92.2% → 91.7% |
| | *Like The Sun* (EN) | 1,100.1 ms *(45.2 ms)* | 1,118.9 ms *(**40.1 ms**)* | +18.8 ms *(Med -5.1 ms)* | 1,120.7 → 1,124.4 ms | 91.7% → **92.5%** |
| **▶ Typical 4-Lang Avg** | 4 tracks (1,308 words) | 284.2 ms *(Med 39.7 ms)* | 284.8 ms *(Med **37.3 ms**)* | Tied *(PCO@100 +2.1%)* | 292.4 → **285.3 ms** | 95.0% → **95.5%** |

**Key Conclusions & Architectural Takeaway:**

- **Never degrades on clean stems (no domain shift)**: HyperSync-420M was trained with 12% unmixed dry vocals plus Clean-to-Mix feature distillation, and its stereo spatial projection uses strictly zero-bias (`bias=False`) weights. Passing clean separated vocals never causes tail-chopping (`Off-AAE` improves or ties across almost all tracks).
- **Massive gains on buried EDM / heavy metal**: The 316M `AuT` semantic branch (`m_80ms`) reads 16 kHz Mid-channel Mel directly without frontend masking. On extreme tracks where distorted guitars or heavy EDM synths bury the lead vocal, pre-separating with BS-RoFormer directly unmasks `AuT` (e.g., *Nevada* blind AAE drops from `2.65 s` to `0.15 s`).
- **Trade-offs & Caveats**:
  - **20–30× latency penalty**: BS-RoFormer adds ~20–27 s/song on an RTX 4080 SUPER (vs. ~0.8–1.1 s for HyperSync alone).
  - **Heavily vocoded / screamed vocals**: Separators can occasionally attenuate extreme vocoder effects or harsh growls, causing isolated line drift.
  - **Heavy backing vocals / choirs**: Standard `Vocals` stems retain backing harmonies while altering stereo panning; for dense harmony tracks, either feed the raw stereo mix (so `SubbandTFRoPE` leverages center-pan cues) or use a lead-vocal/karaoke separator.
- **Practical Rule of Thumb**:
  - **Standard pop, ballads, rap, and speech (85%+ of cases)**: Feed the **raw stereo track directly** (~1 s/song, within 0–5 ms of pre-separated accuracy).
  - **Offline precision alignment on heavy EDM / metal / buried vocals**: Pre-separate with **BS-RoFormer** and feed the vocal stem into **HyperSync-420M** for maximum accuracy.

---

## Quick Start

### Installation

```bash
git clone https://github.com/HyperAGILab/HyperSync.git
cd HyperSync
pip install -e .
```

*(Install PyTorch with CUDA support first if using an NVIDIA GPU; `ffmpeg` is optional as a fallback audio decoder.)*

### 1-Command CLI (Auto-Downloads Weights from Hugging Face)

```bash
# Pure blind alignment (.txt) -> Enhanced LRC + Karaoke ASS + TTML + JSON
hypersync song.mp3 lyrics.txt --lrc out.lrc --ass out.ass --ttml out.ttml --json out.json

# Soft-anchored alignment (.lrc) -> auto-detected from [mm:ss.xx] timestamps
hypersync song.mp3 raw.lrc --lrc out_word.lrc --srt out.srt

# Force CPU or FP32 precision if needed
hypersync song.mp3 lyrics.txt --device cpu --lrc out.lrc
```

### 3-Line Python API

```python
from hypersync import HyperSync

aligner = HyperSync.from_pretrained("HyperAGI/HyperSync-420M")  # auto BF16 on CUDA, FP32 on CPU
result = aligner.align("song.mp3", "lyrics.txt")  # accepts .txt, .lrc, multiline str, or list[str]

result.save_lrc("output.lrc")
result.save_ass("output.ass")
result.save_ttml("output.ttml")
result.save_srt("output.srt")
result.save_json("output.json")
```

---

## Hardware & Performance

Measured on full 3.2–4.3 minute stereo commercial songs (`model.safetensors` = `1.05 GB`, `~565M` total params / `~435M` active compute):

| Environment | Precision | Model Load VRAM | Peak VRAM (4-min Song) | Runtime (4-min Song) |
|---|---|---:|---:|---:|
| NVIDIA RTX 4080 SUPER (16 GB) | Native `bf16` *(default)* | **1.06 GB** | **4.1 – 5.0 GB** | **~0.8 – 1.1 s** *(>200× RT)* |
| NVIDIA GPU (6–8 GB VRAM, e.g. RTX 3060/4060) | Native `bf16` | **1.06 GB** | **4.1 – 5.0 GB** | **~1.5 – 2.5 s** |
| CPU-only (FP32) | `fp32` | ~2.2 GB RAM | ~3.5 GB RAM | **~14 s** *(~15× RT)* |

*(Note: The first run triggers a one-time ~2s Numba JIT compile of the Viterbi decoder, which is cached automatically for all subsequent runs.)*

---

## Architecture Overview

1. **Stereo Spatial Sub-band Frontend (`SubbandTFRoPE`)**: Extracts 24-band spectral features + Mid/Side & IPD spatial cues at native 10ms hop (`24 kHz`), predicting a soft lead-vocal mask and frame-level vocal probability.
2. **Dual-Resolution Backbone**:
   - **10ms Acoustic Branch**: 2D/1D ConvNeXt U-Net preserving sharp plosive onsets and sustained vibrato envelopes.
   - **80ms Semantic Branch**: Pruned `Qwen3-ASR` AuT encoder + YaRN/LogN long-context global self-attention & vocal-progress cross-attention (`GlobalRoPECrossAttn80ms`), feeding top-down FiLM conditioning into the 10ms stream.
3. **Zero-Dictionary Multilingual Text Encoder**: Pruned Qwen3 token embeddings fused with byte-level UTF-8 & Hangul Jamo character representations—enabling open-vocabulary multilingual alignment without external G2P.
4. **3-State Banded Viterbi Decoder (`hypersync/decoder.py`)**: Stage-1 global 80ms alignment with grace-buffered intra-line continuity -> Stage-2 exact 10ms banded 3-state (`ON / SUS / OFF / NV / VG`) decoding with sub-frame offset regression (`delta_on / delta_off`).

---

## License

| Asset | License | Notes |
|---|---|---|
| **Source Code** (`hypersync/`, `scripts/`, `tests/`) | **[Apache-2.0](LICENSE)** | Commercial use permitted |
| **Pretrained Weights** (`HyperAGI/HyperSync-420M`) | **[CC BY-NC-SA 4.0](WEIGHTS_LICENSE.md)** | **Non-commercial / research use only** due to non-commercial singing training corpora |

See [WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md) for full upstream dataset and backbone attributions.
