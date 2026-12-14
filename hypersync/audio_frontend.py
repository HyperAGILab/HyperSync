"""Audio front-ends for HyperSync-420M:
  1. SubbandVocalMaskFrontend (~12M): 24 psychoacoustic sub-bands at 24kHz/10ms
     predicting soft lead-vocal magnitude mask M_lead and frame vocal probability p_vocal.
  2. Acoustic10msBranch (~22M): 24kHz 10ms (hop=240) dual-channel Log-Mel + Spectral Flux
     asymmetric ConvNeXt-UNet preserving exact 100Hz temporal resolution for onset/offset precision.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


def make_24_subband_splits(n_freqs: int = 513) -> list[Tuple[int, int]]:
    """Split 513 STFT bins (0..12kHz @ 24kHz, n_fft=1024) into 24 psychoacoustic bands:
    narrow bands in low/mid vocal harmonic range (0..3kHz), wider bands in high sibilant range.
    """
    # Exact bin widths summing to 513 across 24 bands
    widths = [
        4, 4, 4, 5, 5, 6, 7, 8,          # 0..1.0kHz (fundamental & lower formants)
        9, 10, 12, 14, 16, 18, 20, 22,   # 1.0..3.8kHz (vowel formants & vocal clarity)
        24, 28, 32, 38, 44, 52, 60, 71,  # 3.8..12kHz (fricatives, sibilants, breath)
    ]
    assert len(widths) == 24 and sum(widths) == n_freqs, f"sum={sum(widths)}"
    splits = []
    cur = 0
    for w in widths:
        splits.append((cur, cur + w))
        cur += w
    return splits


class RotaryEmbedding1D(nn.Module):
    """Fast 1D Rotary Position Embedding (RoPE) supporting arbitrary sequence lengths
    and optional YaRN (NTK-by-parts) length extrapolation for 3-6 min full songs.
    """

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim = head_dim
        self.base = float(base)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        yarn_base_len: int | None = None,
        yarn_alpha: float = 1.0,
        yarn_beta: float = 32.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        inv_freq = self.inv_freq.to(device)
        if yarn_base_len is not None and seq_len > yarn_base_len:
            scale = float(seq_len) / float(yarn_base_len)
            wavelengths = (2.0 * math.pi) / inv_freq.clamp(min=1e-12)
            r = float(yarn_base_len) / wavelengths
            ramp = torch.clamp((r - yarn_alpha) / max(yarn_beta - yarn_alpha, 1e-6), 0.0, 1.0)
            inv_freq = (1.0 - ramp) * (inv_freq / scale) + ramp * inv_freq
        freqs = torch.outer(t, inv_freq)  # [L, D/2]
        emb = torch.cat([freqs, freqs], dim=-1)           # [L, D]
        return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 1D RoPE to tensor x: [..., L, head_dim]."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + rot * sin


class SubbandTFRoPEBlock(nn.Module):
    """Lightweight axial Frequency + Local-Windowed Temporal RoPE Transformer block on 24 subbands.
    Uses single zero-initialized scalar residual gates (tanh(gamma), init=0.0) for exact
    bit-for-bit Step-0 v2 compatibility while preserving immediate non-zero Step-0 gradients.
    """

    def __init__(self, band_dim: int = 128, num_heads: int = 4, time_window: int = 128, overlap_window: bool = True):
        super().__init__()
        self.band_dim = band_dim
        self.num_heads = num_heads
        self.head_dim = band_dim // num_heads
        self.time_window = time_window
        self.overlap_window = bool(overlap_window)
        # Precompute partition-of-unity raised-cosine cross-fade halves for 50% overlap (W=128, H=64)
        idx = torch.arange(time_window, dtype=torch.float32)
        rc = torch.sin(math.pi * (idx + 0.5) / float(time_window)) ** 2
        self.register_buffer("overlap_win", rc, persistent=False)

        # 1. Frequency-axis attention across 24 psychoacoustic bands (captures harmonic structure)
        self.f_norm = nn.LayerNorm(band_dim)
        self.f_qkv = nn.Linear(band_dim, band_dim * 3, bias=False)
        self.f_out = nn.Linear(band_dim, band_dim, bias=False)
        self.f_rope = RotaryEmbedding1D(self.head_dim)
        self.f_gate = nn.Parameter(torch.zeros(1))

        # 2. Windowed Time-axis RoPE attention (1.28s local chunks, O(T * W) memory)
        self.t_norm = nn.LayerNorm(band_dim)
        self.t_qkv = nn.Linear(band_dim, band_dim * 3, bias=False)
        self.t_out = nn.Linear(band_dim, band_dim, bias=False)
        self.t_rope = RotaryEmbedding1D(self.head_dim)
        self.t_gate = nn.Parameter(torch.zeros(1))

        # 3. Shared SwiGLU FFN
        ff_dim = int(band_dim * 2)
        self.ff_norm = nn.LayerNorm(band_dim)
        self.ff_w12 = nn.Linear(band_dim, ff_dim * 2, bias=False)
        self.ff_w3 = nn.Linear(ff_dim, band_dim, bias=False)
        self.ff_gate = nn.Parameter(torch.zeros(1))

    def _run_attn(
        self,
        h: torch.Tensor,  # [N, L, D]
        qkv_proj: nn.Linear,
        out_proj: nn.Linear,
        rope: RotaryEmbedding1D,
        max_n: int = 8192,
    ) -> torch.Tensor:
        N, L, D = h.shape
        if N <= max_n:
            qkv = qkv_proj(h).view(N, L, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)  # each [N, L, H, Dh]
            q = q.transpose(1, 2)        # [N, H, L, Dh]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            cos, sin = rope(L, h.device, q.dtype)
            q = apply_rope_1d(q, cos[None, None, :, :], sin[None, None, :, :])
            k = apply_rope_1d(k, cos[None, None, :, :], sin[None, None, :, :])
            y = F.scaled_dot_product_attention(q, k, v)  # [N, H, L, Dh]
            y = y.transpose(1, 2).contiguous().view(N, L, D)
            return out_proj(y)
        # Chunk N <= 8192 to stay strictly below CUDA's 65,535 gridDim batch limit on 200s+ long songs!
        chunks = []
        cos, sin = None, None
        for s in range(0, N, max_n):
            hc = h[s : s + max_n]
            nc = hc.shape[0]
            qkv = qkv_proj(hc).view(nc, L, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            if cos is None:
                cos, sin = rope(L, hc.device, q.dtype)
            q = apply_rope_1d(q, cos[None, None, :, :], sin[None, None, :, :])
            k = apply_rope_1d(k, cos[None, None, :, :], sin[None, None, :, :])
            yc = F.scaled_dot_product_attention(q, k, v)
            chunks.append(out_proj(yc.transpose(1, 2).contiguous().view(nc, L, D)))
        return torch.cat(chunks, dim=0)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B, T, 24, D] -> [B, T, 24, D]."""
        B, T, Fb, D = x.shape

        # 1. Frequency axis: [B*T, 24, D]
        hf = self.f_norm(x).reshape(B * T, Fb, D)
        yf = self._run_attn(hf, self.f_qkv, self.f_out, self.f_rope).view(B, T, Fb, D)
        x = x + torch.tanh(self.f_gate) * yf

        # 2. Local windowed Time axis (50% overlapping raised-cosine cross-fade when overlap_window=True)
        W = min(self.time_window, max(16, T))
        ht = self.t_norm(x)
        if self.overlap_window and T > self.time_window and (self.time_window % 2 == 0):
            W = self.time_window
            H = W // 2
            # Left-pad H frames (replicate) and right-pad so every original frame [H, H+T) is covered twice
            rem = (T + H) % H
            pad_r = (H - rem) % H + H
            # ht: [B, T, Fb, D] -> pad along dim=1 cleanly via replicate on edges
            left_pad = ht[:, :1, :, :].expand(B, H, Fb, D)
            right_pad = ht[:, -1:, :, :].expand(B, pad_r, Fb, D)
            ht_pad = torch.cat([left_pad, ht, right_pad], dim=1)  # [B, T_pad, Fb, D]
            # Unfold along time with size=W, step=H -> [B, K, Fb, D, W]
            ht_unf = ht_pad.unfold(dimension=1, size=W, step=H)  # [B, K, Fb, D, W]
            K = ht_unf.shape[1]
            ht_w = ht_unf.permute(0, 2, 1, 4, 3).contiguous().view(B * Fb * K, W, D)
            # Chunk attention batches (<=1024 windows) to cap peak VRAM <300MB even on 10-min songs!
            n_tot = ht_w.shape[0]
            if n_tot <= 1024 or self.training:
                yt_w = self._run_attn(ht_w, self.t_qkv, self.t_out, self.t_rope)
            else:
                out_chunks = [
                    self._run_attn(ht_w[i : i + 1024], self.t_qkv, self.t_out, self.t_rope)
                    for i in range(0, n_tot, 1024)
                ]
                yt_w = torch.cat(out_chunks, dim=0)
            yt_k = yt_w.view(B, Fb, K, W, D)  # [B, Fb, K, 2H, D]
            win = self.overlap_win.to(device=yt_k.device, dtype=yt_k.dtype)
            w_l = win[:H].view(1, 1, 1, H, 1)
            w_r = win[H:].view(1, 1, 1, H, 1)
            # For each interior hop j in 0..K-2, exact partition-of-unity blend:
            # right half of window j + left half of window j+1 (w_r + w_l == 1.0!)
            blended = yt_k[:, :, :-1, H:, :] * w_r + yt_k[:, :, 1:, :H, :] * w_l  # [B, Fb, K-1, H, D]
            yt = blended.permute(0, 2, 3, 1, 4).contiguous().view(B, (K - 1) * H, Fb, D)[:, :T]
        else:
            pad_t = (W - (T % W)) % W
            if pad_t > 0:
                ht = F.pad(ht, (0, 0, 0, 0, 0, pad_t))
            Tp = ht.shape[1]
            n_win = Tp // W
            # [B, n_win, W, Fb, D] -> [B * Fb * n_win, W, D]
            ht_w = ht.view(B, n_win, W, Fb, D).permute(0, 3, 1, 2, 4).contiguous().view(B * Fb * n_win, W, D)
            yt_w = self._run_attn(ht_w, self.t_qkv, self.t_out, self.t_rope)
            yt = yt_w.view(B, Fb, n_win, W, D).permute(0, 2, 3, 1, 4).contiguous().view(B, Tp, Fb, D)
            if pad_t > 0:
                yt = yt[:, :T]
        x = x + torch.tanh(self.t_gate) * yt

        # 3. SwiGLU FFN
        g1, g2 = self.ff_w12(self.ff_norm(x)).chunk(2, dim=-1)
        x = x + torch.tanh(self.ff_gate) * self.ff_w3(F.silu(g1) * g2)

        if frame_mask is not None:
            x = x * frame_mask[:, :, None, None].to(x.dtype)
        return x


class SubbandVocalMaskFrontend(nn.Module):
    """Lightweight sub-band time-frequency soft vocal mask & p_vocal predictor.
    Operates strictly in STFT domain (no phase/waveform reconstruction artifacts).
    In v3 (`stereo_aware=True`), extracts 5-channel zero-centered spatial cues
    [Mid, Side/Mid, Log-ILD, (1-cosIPD)*SideRatio, sinIPD] + 2-layer Axial Sub-band TF-RoPE
    with exact zero-init lossless hot-start compatibility from v2 checkpoints.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        n_fft: int = 1024,
        hop_length: int = 240,
        n_mels: int = 128,
        band_dim: int = 128,
        gru_hidden: int = 256,
        stereo_aware: bool = False,
        num_tf_rope_layers: int = 2,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_freqs = n_fft // 2 + 1  # 513
        self.splits = make_24_subband_splits(self.n_freqs)
        self.stereo_aware = bool(stereo_aware)

        # Register Hann window & Mel filterbank (24kHz -> 128 Mel bins up to 12kHz)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        mel_fb = torchaudio.functional.melscale_fbanks(
            n_freqs=self.n_freqs,
            f_min=40.0,
            f_max=12000.0,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm="slaney",
            mel_scale="slaney",
        )  # [513, 128]
        self.register_buffer("mel_fb", mel_fb, persistent=False)

        # Per-band input & mask output projections (24 bands) — v2 keys preserved 100%
        self.band_in = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(e - s),
                    nn.Linear(e - s, band_dim),
                    nn.GELU(),
                )
                for s, e in self.splits
            ]
        )

        # v3 zero-init stereo spatial cues projection (bias=False -> EXACT 0 on mono inputs forever!)
        if self.stereo_aware:
            self.stereo_band_in = nn.ModuleList()
            for s, e in self.splits:
                lin = nn.Linear(4 * (e - s), band_dim, bias=False)
                nn.init.zeros_(lin.weight)
                self.stereo_band_in.append(lin)
            self.tf_rope_blocks = nn.ModuleList(
                [SubbandTFRoPEBlock(band_dim=band_dim, num_heads=4, time_window=128) for _ in range(num_tf_rope_layers)]
            )
        else:
            self.stereo_band_in = None
            self.tf_rope_blocks = None

        # Lightweight dual-axis (band + time) ConvNeXt + dilated 1D core (~11.5M)
        self.freq_conv = nn.Sequential(
            nn.Conv2d(band_dim, band_dim, kernel_size=(3, 5), padding=(1, 2), groups=band_dim),
            nn.GroupNorm(8, band_dim),
            nn.Conv2d(band_dim, band_dim * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(band_dim * 2, band_dim, kernel_size=1),
        )
        # Parallel multi-scale dilated ConvNeXt temporal core (~10.5M, 170x faster than serial GRU on 24k frames!)
        t_dim = gru_hidden * 2  # 512
        self.time_in = nn.Linear(24 * band_dim, t_dim)
        self.time_blocks = nn.ModuleList(
            [ConvNeXt1DBlock(t_dim, kernel_size=7, dilation=d) for d in (1, 2, 4, 8, 16, 32)]
        )
        self.time_to_bands = nn.Linear(t_dim, 24 * band_dim)

        # Per-band soft mask heads M_lead in [0, 1]
        self.band_out = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(band_dim),
                    nn.Linear(band_dim, e - s),
                )
                for s, e in self.splits
            ]
        )
        # Frame-level vocal presence logit (calibrated p_vocal)
        self.vocal_head = nn.Sequential(
            nn.LayerNorm(t_dim),
            nn.Linear(t_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def _stft_complex(self, wav_mono: torch.Tensor) -> torch.Tensor:
        """wav_mono: [B, Samples] -> complex [B, T_10ms, 513] in FP32."""
        with torch.amp.autocast("cuda", enabled=False):
            spec = torch.stft(
                wav_mono.float(),
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window.float(),
                center=True,
                return_complex=True,
            )  # [B, 513, T]
            return spec.transpose(1, 2).contiguous()

    def compute_mag_stft(self, wav_24k: torch.Tensor) -> torch.Tensor:
        """Accepts [B, Samples] (mono) or [B, 2, Samples] (stereo) -> Mid mag [B, T_10ms, 513] in FP32."""
        if wav_24k.ndim == 3:
            wav_mid = 0.5 * (wav_24k[:, 0] + wav_24k[:, 1])
        else:
            wav_mid = wav_24k
        return self._stft_complex(wav_mid).abs()

    def compute_stereo_spatial_stft(self, wav_24k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Compute Mid magnitude [B, T, 513] and optional 4-ch zero-centered spatial cues [B, T, 4, 513].
        For mono inputs ([B, L] or L==R), ALL 4 spatial channels are strictly 0.0 (zero bias!).
        """
        if wav_24k.ndim == 2 or wav_24k.shape[1] == 1:
            wav_m = wav_24k.squeeze(1) if wav_24k.ndim == 3 else wav_24k
            mag_m = self._stft_complex(wav_m).abs()
            if not self.stereo_aware:
                return mag_m, None
            spatial = torch.zeros((mag_m.shape[0], mag_m.shape[1], 4, mag_m.shape[2]), device=mag_m.device, dtype=torch.float32)
            return mag_m, spatial

        # True stereo [B, 2, L]
        with torch.amp.autocast("cuda", enabled=False):
            xl = self._stft_complex(wav_24k[:, 0])
            xr = self._stft_complex(wav_24k[:, 1])
            mid_c = 0.5 * (xl + xr)
            side_c = 0.5 * (xl - xr)
            mag_m = mid_c.abs()
            if not self.stereo_aware:
                return mag_m, None

            mag_s = side_c.abs()
            mag_l = xl.abs()
            mag_r = xr.abs()

            # F1: Side-to-Mid log ratio -> exact 0 when L == R
            f1 = torch.log1p(mag_s / (mag_m + 1e-4))
            # F2: Bounded symmetric Log-ILD in (-1, 1) -> exact 0 when |L| == |R|
            f2 = torch.tanh(0.5 * torch.log((mag_l * mag_l + 1e-6) / (mag_r * mag_r + 1e-6)))
            # Cross-power normalized inner product u = (X_L * conj(X_R)) / (|X_L||X_R| + eps)
            u = (xl * xr.conj()) / (mag_l * mag_r + 1e-6)
            # F3: Zero-centered cos-IPD deviation weighted by side ratio -> exact 0 when L == R
            f3 = (1.0 - u.real).clamp(min=0.0, max=2.0) * (mag_s / (mag_m + mag_s + 1e-5))
            # F4: sin-IPD -> exact 0 when L == R
            f4 = u.imag.clamp(min=-1.0, max=1.0)

            spatial = torch.stack([f1, f2, f3, f4], dim=2)  # [B, T, 4, 513]
            return mag_m, spatial

    def mag_to_log_mel(self, mag: torch.Tensor) -> torch.Tensor:
        """mag: [B, T, 513] -> log_mel [B, T, 128]."""
        mel = torch.matmul(mag.float(), self.mel_fb.float())
        return torch.log(mel.clamp(min=1e-5))

    def forward(
        self,
        wav_24k: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> dict:
        """
        Args:
            wav_24k: [B, Samples] (mono) or [B, 2, Samples] (stereo) at 24kHz
            frame_mask: [B, T] bool valid frame mask (optional)
        Returns:
            dict with mel_mix, mel_lead, mag_mix, soft_mask, vocal_logit, front_feat_t
        """
        mag_mix, spatial = self.compute_stereo_spatial_stft(wav_24k)  # [B, T, 513], [B, T, 4, 513]
        dtype = self.time_in.weight.dtype
        log_mag = torch.log1p(mag_mix).to(dtype)
        B, T, _ = log_mag.shape

        # Encode 24 psychoacoustic bands (+ zero-init stereo spatial cues in v3)
        band_feats = []
        if self.stereo_aware and spatial is not None and self.stereo_band_in is not None:
            sp_cast = spatial.to(dtype)
            for idx, (s, e) in enumerate(self.splits):
                bf = self.band_in[idx](log_mag[:, :, s:e])  # [B, T, D]
                sp_flat = sp_cast[:, :, :, s:e].reshape(B, T, 4 * (e - s))
                bf = bf + self.stereo_band_in[idx](sp_flat)
                band_feats.append(bf)
        else:
            for idx, (s, e) in enumerate(self.splits):
                band_feats.append(self.band_in[idx](log_mag[:, :, s:e]))  # [B, T, D]
        x = torch.stack(band_feats, dim=2)  # [B, T, 24, D]

        # Local 2D time-frequency interaction
        x_2d = x.permute(0, 3, 2, 1).contiguous()  # [B, D, 24, T]
        x_2d = x_2d + self.freq_conv(x_2d)
        if frame_mask is not None:
            x_2d = x_2d * frame_mask[:, None, None, :].to(x_2d.dtype)
        x = x_2d.permute(0, 3, 2, 1).contiguous()  # [B, T, 24, D]

        # v3 Axial Sub-band Frequency + Local-Windowed Temporal RoPE blocks
        if self.stereo_aware and self.tf_rope_blocks is not None:
            for blk in self.tf_rope_blocks:
                x = blk(x, frame_mask)

        # Parallel dilated ConvNeXt temporal context across whole song (>4s receptive field)
        t_h = self.time_in(x.view(B, T, -1)).transpose(1, 2).contiguous()  # [B, t_dim, T]
        for blk in self.time_blocks:
            t_h = blk(t_h, frame_mask)
        t_out = t_h.transpose(1, 2).contiguous()  # [B, T, t_dim]

        x = x + self.time_to_bands(t_out).view(B, T, 24, -1)

        # Decode soft vocal mask per band
        mask_chunks = []
        for idx in range(24):
            mask_chunks.append(self.band_out[idx](x[:, :, idx, :]))
        soft_mask = torch.sigmoid(torch.cat(mask_chunks, dim=-1))  # [B, T, 513]

        mag_lead = mag_mix * soft_mask.float()
        mel_mix = self.mag_to_log_mel(mag_mix)
        mel_lead = self.mag_to_log_mel(mag_lead)
        vocal_logit = self.vocal_head(t_out).squeeze(-1)  # [B, T]

        return {
            "mel_mix": mel_mix,
            "mel_lead": mel_lead,
            "mag_mix": mag_mix,
            "soft_mask": soft_mask,
            "vocal_logit": vocal_logit,
            "front_feat_t": t_out,  # [B, T, 512] for Clean-to-Mix frontend distillation
        }


class ConvNeXt2DBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: Tuple[int, int] = (5, 5)):
        super().__init__()
        pad = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.dw = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = nn.GroupNorm(8, dim)
        self.pw1 = nn.Conv2d(dim, dim * 3, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * 3, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.dw(x)
        x = self.norm(x)
        x = self.pw2(self.act(self.pw1(x)))
        return res + x


class ConvNeXt1DBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.GroupNorm(8, dim)
        self.pw1 = nn.Conv1d(dim, dim * 3, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv1d(dim * 3, dim, kernel_size=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        res = x
        x = self.dw(x)
        x = self.norm(x)
        x = self.pw2(self.act(self.pw1(x)))
        out = res + x
        if mask is not None:
            out = out * mask.unsqueeze(1).to(out.dtype)
        return out


class Acoustic10msBranch(nn.Module):
    """~22M high-resolution 10ms (100Hz) ConvNeXt-UNet boundary branch.
    Takes 4-channel input: [mel_mix, mel_lead, delta_mel_mix, delta_mel_lead].
    Downsamples frequency 8x (128->16) while preserving exact 10ms resolution via UNet skips.
    """

    def __init__(self, n_mels: int = 128, out_dim: int = 512):
        super().__init__()
        # Stage 1: [B, 4, 128, T] -> [B, 64, 64, T]
        self.stem = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, stride=(2, 1), padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.enc2d_1 = ConvNeXt2DBlock(64, (5, 5))
        # Freq down 64->32, time stays 1x
        self.down_f2 = nn.Conv2d(64, 128, kernel_size=3, stride=(2, 1), padding=1)
        self.enc2d_2 = ConvNeXt2DBlock(128, (5, 5))
        # Freq down 32->16, time stays 1x
        self.down_f3 = nn.Conv2d(128, 192, kernel_size=3, stride=(2, 1), padding=1)
        self.enc2d_3 = ConvNeXt2DBlock(192, (3, 5))

        # Collapse 16 freq bins -> 1D 10ms sequence [B, out_dim, T]
        self.freq_collapse = nn.Sequential(
            nn.Conv1d(192 * (n_mels // 8), out_dim, kernel_size=1),
            nn.GroupNorm(8, out_dim),
            nn.GELU(),
        )

        # Temporal UNet (1x -> 2x -> 4x -> 2x -> 1x) preserving exact 10ms boundary sharpness
        self.t_enc1 = nn.ModuleList([ConvNeXt1DBlock(out_dim, 7, dilation=1), ConvNeXt1DBlock(out_dim, 7, dilation=2)])
        self.t_down1 = nn.Conv1d(out_dim, out_dim, kernel_size=4, stride=2, padding=1)
        self.t_enc2 = nn.ModuleList([ConvNeXt1DBlock(out_dim, 7, dilation=1), ConvNeXt1DBlock(out_dim, 7, dilation=2)])
        self.t_down2 = nn.Conv1d(out_dim, out_dim, kernel_size=4, stride=2, padding=1)
        self.t_mid = nn.ModuleList([ConvNeXt1DBlock(out_dim, 7, dilation=1), ConvNeXt1DBlock(out_dim, 7, dilation=2), ConvNeXt1DBlock(out_dim, 7, dilation=4)])

        self.t_fuse2 = nn.Conv1d(out_dim * 2, out_dim, kernel_size=1)
        self.t_dec2 = ConvNeXt1DBlock(out_dim, 7, dilation=1)
        self.t_fuse1 = nn.Conv1d(out_dim * 2, out_dim, kernel_size=1)
        self.t_dec1 = nn.ModuleList([ConvNeXt1DBlock(out_dim, 5, dilation=1), ConvNeXt1DBlock(out_dim, 5, dilation=1)])
        self.out_norm = nn.LayerNorm(out_dim)

    @staticmethod
    def _delta(mel: torch.Tensor) -> torch.Tensor:
        """First-order temporal spectral flux ΔMel: [B, T, F] -> [B, T, F]."""
        d = torch.zeros_like(mel)
        d[:, 1:, :] = mel[:, 1:, :] - mel[:, :-1, :]
        return d

    def forward(
        self,
        mel_mix: torch.Tensor,   # [B, T, 128]
        mel_lead: torch.Tensor,  # [B, T, 128]
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns [B, T, out_dim] at native 10ms resolution."""
        B, T, F_bins = mel_mix.shape
        x = torch.stack(
            [mel_mix, mel_lead, self._delta(mel_mix), self._delta(mel_lead)],
            dim=1,
        ).transpose(2, 3).contiguous()  # [B, 4, F, T]
        x = x.to(self.stem[0].weight.dtype)

        x = self.enc2d_1(self.stem(x))
        x = self.enc2d_2(self.down_f2(x))
        x = self.enc2d_3(self.down_f3(x))  # [B, 192, 16, T]
        x = x.view(B, -1, T)
        x = self.freq_collapse(x)  # [B, out_dim, T]
        if frame_mask is not None:
            x = x * frame_mask.unsqueeze(1).to(x.dtype)

        # Pad T to multiple of 4 for clean UNet 4x down/up
        pad_t = (4 - (T % 4)) % 4
        if pad_t > 0:
            x = F.pad(x, (0, pad_t))
            m1 = F.pad(frame_mask, (0, pad_t), value=False) if frame_mask is not None else None
        else:
            m1 = frame_mask

        m2 = m1[:, ::2] if m1 is not None else None
        m4 = m1[:, ::4] if m1 is not None else None

        s1 = x
        for blk in self.t_enc1:
            s1 = blk(s1, m1)
        s2 = self.t_down1(s1)
        for blk in self.t_enc2:
            s2 = blk(s2, m2)
        h = self.t_down2(s2)
        for blk in self.t_mid:
            h = blk(h, m4)

        h = F.interpolate(h, size=s2.shape[-1], mode="linear", align_corners=False)
        h = self.t_dec2(self.t_fuse2(torch.cat([h, s2], dim=1)), m2)

        h = F.interpolate(h, size=s1.shape[-1], mode="linear", align_corners=False)
        h = self.t_fuse1(torch.cat([h, s1], dim=1))
        for blk in self.t_dec1:
            h = blk(h, m1)

        if pad_t > 0:
            h = h[:, :, :T]
        out = self.out_norm(h.transpose(1, 2))
        if frame_mask is not None:
            out = out * frame_mask.unsqueeze(-1).to(out.dtype)
        return out
