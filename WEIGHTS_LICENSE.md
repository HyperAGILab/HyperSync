# Model Weights License (CC BY-NC-SA 4.0)

While the source code in this repository is licensed under the **Apache License 2.0**, the pretrained **HyperSync-420M** model weights (`model.safetensors`) distributed on [Hugging Face (`HyperAGI/HyperSync-420M`)](https://huggingface.co/HyperAGI/HyperSync-420M) are licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**.

## Important Notice on Commercial Use
- **Code (`Apache-2.0`)**: You may freely use, modify, and train your own models commercially using this codebase (provided you train exclusively on commercially licensed datasets).
- **Pretrained Weights (`CC BY-NC-SA 4.0`)**: Restricted to **non-commercial research, evaluation, and personal use**, because several upstream singing voice corpora used during training carry non-commercial academic licenses.

## Upstream Attribution
- **Audio & Text Initialization Backbone**: `Qwen/Qwen3-ForcedAligner-0.6B` & `Qwen/Qwen3-ASR` (Apache-2.0)
- **Public Singing & Mixing Corpora**:
  - `GTSinger` (9-language singing & paired speech, CC BY-NC-SA 4.0)
  - `Silasimo/SynthGT` (English singing forced alignment corpus, CC BY-NC-SA 4.0)
  - `Opencpop` & `M4Singer` (Mandarin singing corpora, non-commercial research)
  - `CSD` (Children's Song Dataset, CC BY-NC-SA 4.0)
  - `MUSDB18` & `Slakh2100` (Multi-track accompaniment mixing pools)
  - `MTG-Jamendo` (Non-overlapping artist-filtered stereo tracks, strictly disjoint from JamendoLyrics test set, CC BY-NC-SA 4.0)
- **Public Speech Corpora**:
  - `AISHELL-1` (Apache-2.0), `LibriSpeech` (CC BY 4.0), `MLS` (CC BY 4.0), `ASCEND` (CC BY-NC-SA 4.0)

For full legal terms of CC BY-NC-SA 4.0, see: https://creativecommons.org/licenses/by-nc-sa/4.0/
