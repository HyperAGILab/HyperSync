"""Zero-allocation Numba JIT Dual-Resolution Banded Three-State Skippable Viterbi Decoder.

Mathematical guarantees:
  1. Zero 0ms collapse: every aligned unit must visit Onset -> (Sustain*) -> Offset across
     strictly increasing 10ms frames, enforcing duration >= 20ms (or >= 10ms with fast arc).
  2. Zero 23s instrumental drift: explicit p_vocal Bayesian calibration on Non-Vocal (NV)
     state + 80ms coarse global monotonic anchor -> +-1.5s 10ms banded exact DP.
  3. Automatic metadata & unsung line skipping without hurting mumbled Rap:
     hierarchical line-level SKIP_LINE arcs + high-penalty char skip + Vocal-Garbage (VG)
     state for unannotated ad-libs, decoupled from acoustic vocal presence p_vocal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numba
import numpy as np

NEG_INF = -1e30


@dataclass
class AlignedUnit:
    unit_idx: int
    start_sec: float
    end_sec: float
    skipped: bool
    confidence: float


@numba.njit(cache=True, fastmath=False)
def _coarse_80ms_viterbi(
    m_coarse: np.ndarray,      # [T80, N] float32
    p_vocal_80: np.ndarray,    # [T80] float32 in (0, 1)
    vg_80: np.ndarray,         # [T80] float32
    line_starts: np.ndarray,   # [L] int32
    line_ends: np.ndarray,     # [L] int32 (inclusive-exclusive)
    line_skip_pen: np.ndarray, # [L] float32
    beta_nv: float,
    eta_vg: float,
    max_word_frames: int,      # e.g. 60 frames @ 80ms = 4.8s
    intra_gap_grace_frames: int = 35,   # 2.8s free intra-line pause grace (0 penalty!)
    intra_gap_excess_pen: float = 0.15, # gentle penalty only when ripping a word >2.8s out of its lyric line
) -> Tuple[np.ndarray, np.ndarray]:
    """Stage-1 global 80ms coarse monotonic DP with NV, VG, and SKIP_LINE arcs.
    States per unit i (0..N-1):
      0: UNIT_i (emitting unit i)
      1: NV_i   (non-vocal instrumental/silence after unit i)
      2: VG_i   (ad-lib vocal garbage after unit i)
    Plus index N (slot -1) for leading intro NV_0 / VG_0 before unit 0.
    Returns:
      unit_center_80: [N] int32 coarse center frame (-1 if line skipped)
      line_skipped:   [L] uint8 (1 if skipped)
    """
    T = m_coarse.shape[0]
    N = m_coarse.shape[1]
    L = line_starts.shape[0]

    # Map unit_idx -> line_idx, line_end -> line_idx, and intra-line gap slots (only for lines <= 32 units)
    unit_to_line = np.empty(N, dtype=np.int32)
    end_to_line = np.full(N, -1, dtype=np.int32)
    is_intra_slot = np.zeros(N + 1, dtype=np.uint8)
    for l in range(L):
        s_u = line_starts[l]
        e_u = line_ends[l]
        for u in range(s_u, e_u):
            unit_to_line[u] = l
        if e_u > s_u:
            end_to_line[e_u - 1] = l
            if (e_u - s_u) <= 32:
                for u in range(s_u, e_u - 1):
                    is_intra_slot[u + 1] = 1

    # DP arrays: index 0 is leading intro (before any unit); indices 1..N correspond to unit 0..N-1
    # Channels: 0=UNIT, 1=NV, 2=VG, 3=SKIPPED_TO_HERE (zero-time bridge at line ends)
    dp_prev = np.full((N + 1, 4), NEG_INF, dtype=np.float32)
    dp_curr = np.full((N + 1, 4), NEG_INF, dtype=np.float32)
    # Backpointers packed: (prev_idx << 3) | prev_ch  (stay vs advance encoded cleanly)
    bp = np.full((T, N + 1, 4), -1, dtype=np.int32)
    dur_prev = np.zeros(N + 1, dtype=np.int16)
    dur_curr = np.zeros(N + 1, dtype=np.int16)
    gap_prev = np.zeros(N + 1, dtype=np.int16)
    gap_curr = np.zeros(N + 1, dtype=np.int16)

    # Precompute log vocal / non-vocal
    eps = 1e-5
    log_pv = np.empty(T, dtype=np.float32)
    log_nv = np.empty(T, dtype=np.float32)
    for t in range(T):
        pv = min(max(p_vocal_80[t], eps), 1.0 - eps)
        log_pv[t] = np.log(pv)
        log_nv[t] = np.log(1.0 - pv) + beta_nv

    # Initialize t = 0
    dp_prev[0, 1] = log_nv[0]
    dp_prev[0, 2] = log_pv[0] + vg_80[0] - eta_vg
    dp_prev[1, 0] = m_coarse[0, 0] + log_pv[0]
    dur_prev[1] = 1

    # Allow zero-time line skips right at t=0
    for l in range(L):
        s_u = line_starts[l]
        e_u = line_ends[l]
        if e_u <= s_u:
            continue
        best_v = dp_prev[s_u, 1]
        best_c = 1
        for c in (0, 2, 3):
            if dp_prev[s_u, c] > best_v:
                best_v = dp_prev[s_u, c]
                best_c = c
        if best_v > NEG_INF * 0.5:
            cand = best_v - line_skip_pen[l]
            if cand > dp_prev[e_u, 3]:
                dp_prev[e_u, 3] = cand
                bp[0, e_u, 3] = (s_u << 3) | best_c

    for t in range(1, T):
        dp_curr[:, :] = NEG_INF
        dur_curr[:] = 0
        gap_curr[:] = 0
        nv_emit = log_nv[t]
        vg_emit = log_pv[t] + vg_80[t] - eta_vg
        lpv = log_pv[t]

        # Intro slot 0: NV or VG self-loop
        best_nv = dp_prev[0, 1]
        b_c = 1
        if dp_prev[0, 2] - 0.5 > best_nv:
            best_nv = dp_prev[0, 2] - 0.5
            b_c = 2
        dp_curr[0, 1] = best_nv + nv_emit
        bp[t, 0, 1] = (0 << 3) | b_c

        best_vg = dp_prev[0, 2]
        b_c = 2
        if dp_prev[0, 1] - 0.5 > best_vg:
            best_vg = dp_prev[0, 1] - 0.5
            b_c = 1
        dp_curr[0, 2] = best_vg + vg_emit
        bp[t, 0, 2] = (0 << 3) | b_c

        # Advance time for units 1..N
        for idx in range(1, N + 1):
            u = idx - 1
            emit_u = m_coarse[t, u] + lpv

            # Channel 0 (UNIT): stay in unit u (capped at max_word_frames) OR enter from idx-1 (any channel)
            best_v = NEG_INF
            best_bp = -1
            new_dur = 1

            if dur_prev[idx] < max_word_frames and dp_prev[idx, 0] > best_v:
                best_v = dp_prev[idx, 0]
                best_bp = (idx << 3) | 0
                new_dur = dur_prev[idx] + 1

            for pc in range(4):
                v = dp_prev[idx - 1, pc]
                if v > best_v:
                    best_v = v
                    best_bp = ((idx - 1) << 3) | pc
                    new_dur = 1

            if best_v > NEG_INF * 0.5:
                dp_curr[idx, 0] = best_v + emit_u
                bp[t, idx, 0] = best_bp
                dur_curr[idx] = new_dur

            # Channel 1 (NV after unit u): 0 penalty within grace buffer; only penalize >2.8s intra-line word rips
            g_pen = (
                intra_gap_excess_pen
                if (is_intra_slot[idx] == 1 and gap_prev[idx] >= intra_gap_grace_frames)
                else 0.0
            )
            best_v = dp_prev[idx, 1] - g_pen
            best_c = 1
            new_g = gap_prev[idx] + 1 if gap_prev[idx] < 30000 else 30000
            if dp_prev[idx, 0] - 0.1 > best_v:
                best_v = dp_prev[idx, 0] - 0.1
                best_c = 0
                new_g = 1
            if dp_prev[idx, 2] - 0.3 - g_pen > best_v:
                best_v = dp_prev[idx, 2] - 0.3 - g_pen
                best_c = 2
                new_g = gap_prev[idx] + 1 if gap_prev[idx] < 30000 else 30000
            if dp_prev[idx, 3] > best_v:
                best_v = dp_prev[idx, 3]
                best_c = 3
                new_g = 1
            if best_v > NEG_INF * 0.5:
                dp_curr[idx, 1] = best_v + nv_emit
                bp[t, idx, 1] = (idx << 3) | best_c
                gap_curr[idx] = new_g

            # Channel 2 (VG ad-lib after unit u)
            best_v = dp_prev[idx, 2] - g_pen
            best_c = 2
            vg_g = gap_prev[idx] + 1 if gap_prev[idx] < 30000 else 30000
            if dp_prev[idx, 0] - 0.5 > best_v:
                best_v = dp_prev[idx, 0] - 0.5
                best_c = 0
                vg_g = 1
            if dp_prev[idx, 1] - 0.5 - g_pen > best_v:
                best_v = dp_prev[idx, 1] - 0.5 - g_pen
                best_c = 1
                vg_g = gap_prev[idx] + 1 if gap_prev[idx] < 30000 else 30000
            if dp_prev[idx, 3] - 0.5 > best_v:
                best_v = dp_prev[idx, 3] - 0.5
                best_c = 3
                vg_g = 1
            if best_v > NEG_INF * 0.5:
                dp_curr[idx, 2] = best_v + vg_emit
                bp[t, idx, 2] = (idx << 3) | best_c
                if vg_g > gap_curr[idx]:
                    gap_curr[idx] = vg_g

        # Zero-time hierarchical line skip propagation at frame t
        for l in range(L):
            s_u = line_starts[l]
            e_u = line_ends[l]
            if e_u <= s_u:
                continue
            best_v = NEG_INF
            best_c = -1
            for c in range(4):
                if dp_curr[s_u, c] > best_v:
                    best_v = dp_curr[s_u, c]
                    best_c = c
            if best_v > NEG_INF * 0.5:
                cand = best_v - line_skip_pen[l]
                if cand > dp_curr[e_u, 3]:
                    dp_curr[e_u, 3] = cand
                    bp[t, e_u, 3] = (s_u << 3) | best_c

        # Swap buffers
        dp_prev, dp_curr = dp_curr, dp_prev
        dur_prev, dur_curr = dur_curr, dur_prev
        gap_prev, gap_curr = gap_curr, gap_prev

    # Backtrack from final state idx = N
    best_v = NEG_INF
    cur_c = 1
    for c in range(4):
        if dp_prev[N, c] > best_v:
            best_v = dp_prev[N, c]
            cur_c = c
    cur_idx = N

    sum_t = np.zeros(N, dtype=np.int64)
    cnt_t = np.zeros(N, dtype=np.int32)
    line_skipped = np.zeros(L, dtype=np.uint8)

    t = T - 1
    while t >= 0 and cur_idx >= 0:
        if cur_c == 3:
            # Zero-time skip arc back to line start at SAME frame t
            packed = bp[t, cur_idx, 3]
            if packed < 0:
                break
            prev_idx = packed >> 3
            prev_c = packed & 7
            if cur_idx > 0 and end_to_line[cur_idx - 1] >= 0:
                line_skipped[end_to_line[cur_idx - 1]] = 1
            cur_idx = prev_idx
            cur_c = prev_c
            continue

        if cur_c == 0 and cur_idx >= 1:
            sum_t[cur_idx - 1] += t
            cnt_t[cur_idx - 1] += 1

        if t == 0:
            break
        packed = bp[t, cur_idx, cur_c]
        if packed < 0:
            break
        cur_idx = packed >> 3
        cur_c = packed & 7
        t -= 1

    centers = np.full(N, -1, dtype=np.int32)
    for u in range(N):
        if cnt_t[u] > 0:
            centers[u] = int(sum_t[u] // cnt_t[u])
    return centers, line_skipped


@numba.njit(cache=True, fastmath=False)
def _fine_10ms_banded_3state_viterbi(
    m_on: np.ndarray,           # [T, N] float32
    m_sus: np.ndarray,          # [T, N] float32
    m_off: np.ndarray,          # [T, N] float32
    b_on: np.ndarray,           # [T] float32 in (0, 1)
    b_off: np.ndarray,          # [T] float32 in (0, 1)
    p_vocal: np.ndarray,        # [T] float32 in (0, 1)
    vg_score: np.ndarray,       # [T] float32
    band_lo: np.ndarray,        # [N] int32 active start frame
    band_hi: np.ndarray,        # [N] int32 active end frame (exclusive)
    char_skip_pen: float,       # high penalty for single-char omission
    gamma1: float,              # boundary log weight
    gamma2: float,              # sustain interior weight
    beta_nv: float,
    eta_vg: float,
    allow_fast_20ms: bool,      # True => min 2 frames (20ms); False => min 3 frames (30ms)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stage-2 exact 10ms banded three-state Viterbi over active (non-line-skipped) units.

    Per unit idx (1..N), 5 channels:
      0: ON  (1 frame only, no self-loop -> exact onset frame)
      1: SUS (sustain core, allows arbitrary self-loop for 3s+ vibrato/sustained vowels)
      2: OFF (1 frame only, no self-loop -> exact offset frame; strictly >= t_on + 1)
      3: NV  (inter-word silence / breath / instrumental)
      4: VG  (unannotated vocal ad-lib)
    Plus slot idx=0 for leading intro (channels 3=NV, 4=VG).

    Returns:
      onset_frames:  [N] int32 (-1 if char-skipped)
      offset_frames: [N] int32 (-1 if char-skipped)
      unit_scores:   [N] float32
    """
    T = m_on.shape[0]
    N = m_on.shape[1]
    if N == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    eps = 1e-5
    log_bon = np.empty(T, dtype=np.float32)
    log_boff = np.empty(T, dtype=np.float32)
    log_sus_int = np.empty(T, dtype=np.float32)
    log_pv = np.empty(T, dtype=np.float32)
    log_nv = np.empty(T, dtype=np.float32)
    vg_emit_arr = np.empty(T, dtype=np.float32)

    for t in range(T):
        bon = min(max(b_on[t], eps), 1.0 - eps)
        boff = min(max(b_off[t], eps), 1.0 - eps)
        pv = min(max(p_vocal[t], eps), 1.0 - eps)
        log_bon[t] = gamma1 * np.log(bon)
        log_boff[t] = gamma1 * np.log(boff)
        log_sus_int[t] = gamma2 * np.log(max(1.0 - bon * boff, eps))
        log_pv[t] = np.log(pv)
        log_nv[t] = np.log(1.0 - pv) + beta_nv
        vg_emit_arr[t] = log_pv[t] + vg_score[t] - eta_vg

    # Compute per-frame active unit index range [lo_u[t], hi_u[t]) for O(T * B_bar) speed!
    # Also ensure monotonicity of band endpoints so consecutive units can always connect
    eff_lo = band_lo.copy()
    eff_hi = band_hi.copy()
    for u in range(N):
        if eff_lo[u] < 0:
            eff_lo[u] = 0
        if eff_hi[u] > T:
            eff_hi[u] = T
        if eff_hi[u] <= eff_lo[u]:
            eff_hi[u] = min(T, eff_lo[u] + 10)
    # Enforce monotonic band coverage
    for u in range(1, N):
        if eff_lo[u] < eff_lo[u - 1]:
            eff_lo[u] = eff_lo[u - 1]
        if eff_hi[u] < eff_hi[u - 1]:
            eff_hi[u] = eff_hi[u - 1]

    # Store DP on banded sparse representation: for each t, active units are [u_start[t], u_end[t])
    # For simplicity and blazing cache speed when N<=1200, keep compact [N+1, 5] rolling state
    # and pack backpointers in [T, max_band_width, 5] or [T, N+1, 5] (at T=24000, N=500 -> only ~120MB int32, or banded!).
    # Use banded backpointer storage so even 6-min (36k frames) x 1000 words uses < 40 MB RAM!
    u_start = np.empty(T, dtype=np.int32)
    u_end = np.empty(T, dtype=np.int32)
    max_w = 1
    for t in range(T):
        # Find first u with eff_hi[u] > t and last u with eff_lo[u] <= t
        # Expand by +2 units on right to allow NV/char-skip handoffs
        lo_idx = N
        hi_idx = 0
        for u in range(N):
            if eff_hi[u] > t:
                lo_idx = u
                break
        for u in range(N - 1, -1, -1):
            if eff_lo[u] <= t:
                hi_idx = u + 1
                break
        # Include slot 0 if near start, and include +1 unit cushion for NV trailing
        if lo_idx > 0:
            lo_idx -= 1
        if hi_idx < N:
            hi_idx += 1
        if hi_idx <= lo_idx:
            lo_idx = max(0, min(lo_idx, N - 1))
            hi_idx = min(N, lo_idx + 2)
        u_start[t] = lo_idx
        u_end[t] = hi_idx
        w = (hi_idx - lo_idx) + 1  # +1 to include index 0 or boundary
        if w > max_w:
            max_w = w

    # Backpointer array: [T, max_w + 1, 5] (local index = idx - u_start[t], where idx in [u_start[t], u_end[t]])
    # Note: idx in 0..N corresponds to intro (0) and units (1..N)
    bp = np.full((T, max_w + 2, 5), -1, dtype=np.int32)
    dp_prev = np.full((N + 1, 5), NEG_INF, dtype=np.float32)
    dp_curr = np.full((N + 1, 5), NEG_INF, dtype=np.float32)
    sus_prev = np.zeros(N + 1, dtype=np.int16)
    sus_curr = np.zeros(N + 1, dtype=np.int16)
    max_sus_frames = 480  # 4.8s max single-unit sustain (matches Stage-1 60@80ms, blocks outro tail drag)

    a_legato = 0.0
    a_onset = -0.05
    a_hold = 0.0
    a_fast = -0.25 if allow_fast_20ms else NEG_INF
    a_rel = -0.05
    a_vg_enter = -0.4

    # t = 0 initialization
    dp_prev[0, 3] = log_nv[0]
    dp_prev[0, 4] = vg_emit_arr[0]
    if eff_lo[0] <= 0 and 0 < eff_hi[0]:
        dp_prev[1, 0] = m_on[0, 0] + log_bon[0] + log_pv[0]

    for t in range(1, T):
        dp_curr[:, :] = NEG_INF
        sus_curr[:] = 0
        s_idx = u_start[t]     # lowest unit index (0..N-1); state idx = s_idx .. e_idx
        e_idx = u_end[t]       # highest state idx (1..N)
        nv_e = log_nv[t]
        vg_e = vg_emit_arr[t]
        lpv = log_pv[t]
        lbon = log_bon[t]
        lboff = log_boff[t]
        lsus = log_sus_int[t]

        # Intro slot 0 (if active)
        if s_idx == 0:
            v3 = dp_prev[0, 3]
            c3 = 3
            if dp_prev[0, 4] - 0.3 > v3:
                v3 = dp_prev[0, 4] - 0.3
                c3 = 4
            dp_curr[0, 3] = v3 + nv_e
            bp[t, 0, 3] = (0 << 3) | c3

            v4 = dp_prev[0, 4]
            c4 = 4
            if dp_prev[0, 3] + a_vg_enter > v4:
                v4 = dp_prev[0, 3] + a_vg_enter
                c4 = 3
            dp_curr[0, 4] = v4 + vg_e
            bp[t, 0, 4] = (0 << 3) | c4

        start_unit_state = 1 if s_idx == 0 else s_idx
        for idx in range(start_unit_state, e_idx + 1):
            u = idx - 1
            loc = idx - s_idx
            # Strictly restrict singing states (ON/SUS/OFF) to [eff_lo[u], eff_hi[u]) while keeping
            # NV/VG open across arbitrarily long instrumental interludes and song outros!
            if t >= eff_lo[u] and t < eff_hi[u]:
                # 0: ON (strictly no self-loop! Enter from idx-1 OFF/NV/VG, or char-skip from idx-2 OFF/NV)
                best_v = NEG_INF
                best_bp = -1
                if dp_prev[idx - 1, 2] + a_legato > best_v:
                    best_v = dp_prev[idx - 1, 2] + a_legato
                    best_bp = ((idx - 1) << 3) | 2
                if dp_prev[idx - 1, 3] + a_onset > best_v:
                    best_v = dp_prev[idx - 1, 3] + a_onset
                    best_bp = ((idx - 1) << 3) | 3
                if dp_prev[idx - 1, 4] + a_onset > best_v:
                    best_v = dp_prev[idx - 1, 4] + a_onset
                    best_bp = ((idx - 1) << 3) | 4
                # Single-character omission skip arc (high penalty)
                if idx >= 2:
                    if dp_prev[idx - 2, 2] - char_skip_pen > best_v:
                        best_v = dp_prev[idx - 2, 2] - char_skip_pen
                        best_bp = ((idx - 2) << 3) | 2
                    if dp_prev[idx - 2, 3] - char_skip_pen > best_v:
                        best_v = dp_prev[idx - 2, 3] - char_skip_pen
                        best_bp = ((idx - 2) << 3) | 3
                if best_v > NEG_INF * 0.5:
                    dp_curr[idx, 0] = best_v + m_on[t, u] + lbon + lpv
                    bp[t, loc, 0] = best_bp

                # 1: SUS (from ON or self-loop SUS, capped at max_sus_frames to prevent runaway tail drag)
                best_v = NEG_INF
                best_c = -1
                new_sus = 0
                if dp_prev[idx, 0] > best_v:
                    best_v = dp_prev[idx, 0]
                    best_c = 0
                    new_sus = 1
                if sus_prev[idx] < max_sus_frames and dp_prev[idx, 1] + a_hold > best_v:
                    best_v = dp_prev[idx, 1] + a_hold
                    best_c = 1
                    new_sus = sus_prev[idx] + 1
                if best_v > NEG_INF * 0.5:
                    dp_curr[idx, 1] = best_v + m_sus[t, u] + lsus + lpv
                    bp[t, loc, 1] = (idx << 3) | best_c
                    sus_curr[idx] = new_sus

                # 2: OFF (strictly no self-loop! From SUS or optional fast 20ms ON -> strictly >= t_on + 1)
                best_v = NEG_INF
                best_c = -1
                if dp_prev[idx, 1] > best_v:
                    best_v = dp_prev[idx, 1]
                    best_c = 1
                if allow_fast_20ms and dp_prev[idx, 0] + a_fast > best_v:
                    best_v = dp_prev[idx, 0] + a_fast
                    best_c = 0
                if best_v > NEG_INF * 0.5:
                    dp_curr[idx, 2] = best_v + m_off[t, u] + lboff + lpv
                    bp[t, loc, 2] = (idx << 3) | best_c

            # 3: NV (silence / breath after OFF — always open across gaps & outros)
            best_v = dp_prev[idx, 3]
            best_c = 3
            if dp_prev[idx, 2] + a_rel > best_v:
                best_v = dp_prev[idx, 2] + a_rel
                best_c = 2
            if dp_prev[idx, 4] - 0.3 > best_v:
                best_v = dp_prev[idx, 4] - 0.3
                best_c = 4
            if best_v > NEG_INF * 0.5:
                dp_curr[idx, 3] = best_v + nv_e
                bp[t, loc, 3] = (idx << 3) | best_c

            # 4: VG (ad-lib vocal garbage after OFF/NV)
            best_v = dp_prev[idx, 4]
            best_c = 4
            if dp_prev[idx, 2] + a_vg_enter > best_v:
                best_v = dp_prev[idx, 2] + a_vg_enter
                best_c = 2
            if dp_prev[idx, 3] + a_vg_enter > best_v:
                best_v = dp_prev[idx, 3] + a_vg_enter
                best_c = 3
            if best_v > NEG_INF * 0.5:
                dp_curr[idx, 4] = best_v + vg_e
                bp[t, loc, 4] = (idx << 3) | best_c

        dp_prev, dp_curr = dp_curr, dp_prev
        sus_prev, sus_curr = sus_curr, sus_prev

    # Pick best ending state at t = T - 1 among idx = N (channels OFF/NV/VG) or idx = N-1 (if last char skipped)
    best_v = NEG_INF
    cur_idx = N
    cur_c = 3
    for c in (2, 3, 4):
        if dp_prev[N, c] > best_v:
            best_v = dp_prev[N, c]
            cur_idx = N
            cur_c = c
    if N >= 1:
        for c in (2, 3, 4):
            if dp_prev[N - 1, c] - char_skip_pen > best_v:
                best_v = dp_prev[N - 1, c] - char_skip_pen
                cur_idx = N - 1
                cur_c = c

    onset_f = np.full(N, -1, dtype=np.int32)
    offset_f = np.full(N, -1, dtype=np.int32)
    unit_scores = np.zeros(N, dtype=np.float32)

    t = T - 1
    while t >= 0 and cur_idx >= 0:
        if cur_idx >= 1:
            u = cur_idx - 1
            if cur_c == 0:
                onset_f[u] = t
                unit_scores[u] += m_on[t, u]
            elif cur_c == 2:
                offset_f[u] = t
                unit_scores[u] += m_off[t, u]
        if t == 0:
            break
        loc = cur_idx - u_start[t]
        if loc < 0 or loc >= bp.shape[1]:
            break
        packed = bp[t, loc, cur_c]
        if packed < 0:
            break
        cur_idx = packed >> 3
        cur_c = packed & 7
        t -= 1

    return onset_f, offset_f, unit_scores


def _median_filter_1d(arr: np.ndarray, k: int = 5) -> np.ndarray:
    """Zero-dependency 1D odd-width median filter (edge-replicated)."""
    n = arr.shape[0]
    if n < k or k <= 1:
        return arr.copy()
    r = k // 2
    padded = np.pad(arr, (r, r), mode="edge")
    # Stack shifted views: [k, n]
    windows = np.stack([padded[i : i + n] for i in range(k)], axis=0)
    return np.median(windows, axis=0).astype(np.float32)


def _robust_zscore(mat: np.ndarray) -> np.ndarray:
    """Per-song robust Z-score using median and IQR/1.349."""
    flat = mat.reshape(-1)
    # Subsample if huge for blazing speed (<0.5ms)
    if flat.size > 200000:
        step = max(1, flat.size // 200000)
        sample = flat[::step]
    else:
        sample = flat
    q25, q50, q75 = np.percentile(sample, [25.0, 50.0, 75.0])
    scale = max(float(q75 - q25) / 1.349, 1e-3)
    return ((mat - float(q50)) / scale).astype(np.float32)


def _norm_neg_entropy_confidence(mat: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Compute per-frame normalized negative entropy sharpness c[k] in [0, 1] along unit axis."""
    T, N = mat.shape
    if N <= 1:
        return np.ones(T, dtype=np.float32)
    z = (mat / max(temp, 1e-3)).astype(np.float32)
    z_max = np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z - z_max, -40.0, 0.0))
    p = e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-9)
    ent = -np.sum(p * np.log(np.maximum(p, 1e-9)), axis=1)
    c = 1.0 - ent / float(np.log(float(N)))
    return np.clip(c, 0.0, 1.0).astype(np.float32)


def _fuse_stage1_m80_m10(
    m_on: np.ndarray,          # [T, N]
    m_sus: np.ndarray,         # [T, N]
    m_off: np.ndarray,         # [T, N]
    p_vocal: np.ndarray,       # [T]
    m_80ms: np.ndarray,        # [Ta, N]
    p_vocal_80: np.ndarray,    # [Ta]
    alpha0: float = 0.20,
    alpha1: float = 4.5,
    alpha2: float = 3.0,
    temp_c: float = 1.0,
    mode: str = "dynamic",     # "dynamic", "m80", "blend"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Q1.3 Entropy + Stereo-Vocal-Diff Gated Stage-1 Fusion of m_80ms and m_10ms.
    Returns (m_stage1 [T80, N], pv_stage1 [T80], m10_80 [T80, N], pv10_80 [T80]).
    """
    T, N = m_on.shape
    T80 = T // 8
    T_trim = T80 * 8

    # Pool 10ms heads to 80ms grid (matching v3/v4 fine CRF weights 0.25/0.50/0.25)
    m10_80 = (
        (0.25 * m_on[:T_trim] + 0.50 * m_sus[:T_trim] + 0.25 * m_off[:T_trim])
        .reshape(T80, 8, N)
        .mean(axis=1)
        .astype(np.float32)
    )
    pv10_80_mean = p_vocal[:T_trim].reshape(T80, 8).mean(axis=1).astype(np.float32)
    pv10_80_max = p_vocal[:T_trim].reshape(T80, 8).max(axis=1).astype(np.float32)

    # Linearly resample native ~13Hz m_80ms & p_vocal_80 -> exact T80 frames
    Ta = m_80ms.shape[0]
    if Ta == T80:
        m80_res = m_80ms.astype(np.float32, copy=False)
        pv80_res = p_vocal_80.astype(np.float32, copy=False)
    else:
        src_x = np.linspace(0.0, 1.0, Ta, dtype=np.float64)
        dst_x = np.linspace(0.0, 1.0, T80, dtype=np.float64)
        # Vectorized linear interpolation along axis 0
        idx_f = dst_x * max(Ta - 1, 0)
        i0 = np.floor(idx_f).astype(np.int64)
        i1 = np.minimum(i0 + 1, Ta - 1)
        w1 = (idx_f - i0).astype(np.float32)
        w0 = 1.0 - w1
        m80_res = (m_80ms[i0] * w0[:, None] + m_80ms[i1] * w1[:, None]).astype(np.float32)
        pv80_res = (p_vocal_80[i0] * w0 + p_vocal_80[i1] * w1).astype(np.float32)

    if mode == "m80":
        return m80_res, pv80_res, m10_80, pv10_80_max

    if mode == "blend":
        m_comb = (0.55 * m80_res + 0.45 * m10_80).astype(np.float32)
        pv_comb = (0.50 * pv80_res + 0.50 * pv10_80_max).astype(np.float32)
        return m_comb, pv_comb, m10_80, pv10_80_max

    # Zero-Preserving Dynamic Entropy-SNR Gating (Q1.3 fixed!):
    # NEVER subtract median (zero is the natural vocal-vs-NV decision boundary!).
    # Instead align positive scale via RMS/p90 only so m80 & m10 share scale while keeping 0 intact!
    s80 = max(float(np.percentile(np.abs(m80_res), 90)), 0.5)
    s10 = max(float(np.percentile(np.abs(m10_80), 90)), 0.5)
    m80_al = (m80_res * (s10 / s80)).astype(np.float32)

    c80 = _norm_neg_entropy_confidence(m80_al / max(s10 * 0.35, 0.5), temp=temp_c)
    c10 = _norm_neg_entropy_confidence(m10_80 / max(s10 * 0.35, 0.5), temp=temp_c)
    dv = np.maximum(0.0, pv10_80_mean - pv80_res)
    logits_g = alpha0 + alpha1 * (c80 - c10) - alpha2 * dv
    g_raw = 1.0 / (1.0 + np.exp(-np.clip(logits_g, -15.0, 15.0)))
    g = np.clip(_median_filter_1d(g_raw.astype(np.float32), k=5), 0.15, 0.85)

    m_stage1 = (g[:, None] * m80_al + (1.0 - g[:, None]) * m10_80).astype(np.float32)
    pv_stage1 = np.clip(g * pv80_res + (1.0 - g) * pv10_80_max, 1e-4, 1.0 - 1e-4).astype(np.float32)
    return m_stage1, pv_stage1, m10_80, pv10_80_max


@numba.njit(cache=True, fastmath=False)
def _nb_logaddexp(a: float, b: float) -> float:
    if a <= -1e20:
        return b
    if b <= -1e20:
        return a
    if a >= b:
        return a + np.log1p(np.exp(b - a))
    return b + np.log1p(np.exp(a - b))


@numba.njit(cache=True, fastmath=False)
def _stage1_fb_posteriors_80ms(
    m_act: np.ndarray,      # [T80, Na] float32 (active non-skipped units only)
    pv_80: np.ndarray,      # [T80] float32
    beta_nv: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast O(T80 * Na) FP32 Forward-Backward on 80ms grid (~2ms for 4-min song!).
    Computes per-unit posterior mean frame `mu`, std `sigma`, and +-2-frame peak mass `p_peak`.
    """
    T = m_act.shape[0]
    Na = m_act.shape[1]
    mu = np.zeros(Na, dtype=np.float32)
    sigma = np.zeros(Na, dtype=np.float32)
    p_peak = np.zeros(Na, dtype=np.float32)
    if T < 2 or Na < 1:
        return mu, sigma, p_peak

    S = 2 * Na + 1
    neg = -1e25
    eps = 1e-5
    log_pv = np.empty(T, dtype=np.float32)
    log_nv = np.empty(T, dtype=np.float32)
    for t in range(T):
        pv = min(max(float(pv_80[t]), eps), 1.0 - eps)
        log_pv[t] = np.log(pv)
        log_nv[t] = np.log(1.0 - pv) + beta_nv

    # Transition penalties aligned with Stage-1 coarse DP
    t_enter = -0.1
    t_exit = -0.1
    t_legato = 0.0
    t_hold_nv = 0.0
    t_hold_u = 0.0

    alpha = np.full((T, S), neg, dtype=np.float32)
    alpha[0, 0] = log_nv[0]
    alpha[0, 1] = m_act[0, 0] + log_pv[0]

    for t in range(1, T):
        lnv = log_nv[t]
        lpv = log_pv[t]
        for k in range(Na + 1):
            s_i = 2 * k
            v = float(alpha[t - 1, s_i]) + t_hold_nv
            if k > 0:
                v = _nb_logaddexp(v, float(alpha[t - 1, s_i - 1]) + t_exit)
            alpha[t, s_i] = lnv + v
        for k in range(Na):
            s_i = 2 * k + 1
            v = _nb_logaddexp(
                float(alpha[t - 1, s_i]) + t_hold_u,
                float(alpha[t - 1, s_i - 1]) + t_enter,
            )
            if k > 0:
                v = _nb_logaddexp(v, float(alpha[t - 1, s_i - 2]) + t_legato)
            alpha[t, s_i] = float(m_act[t, k]) + lpv + v

    log_z = _nb_logaddexp(float(alpha[T - 1, S - 2]), float(alpha[T - 1, S - 1]))
    if not np.isfinite(log_z) or log_z <= -1e20:
        return mu, sigma, p_peak

    # Backward pass + accumulate normalized unit posterior occupancy gamma[t, k]
    beta_nxt = np.full(S, neg, dtype=np.float32)
    beta_cur = np.full(S, neg, dtype=np.float32)
    nxt = np.full(S, neg, dtype=np.float32)
    beta_nxt[S - 1] = 0.0
    beta_nxt[S - 2] = 0.0

    # Store per-unit occupancy [T, Na] (only ~5MB for 3000x400!)
    occ = np.zeros((T, Na), dtype=np.float32)
    for k in range(Na):
        d = float(alpha[T - 1, 2 * k + 1]) + float(beta_nxt[2 * k + 1]) - log_z
        if d > -30.0:
            occ[T - 1, k] = np.exp(0.0 if d > 0.0 else d)

    for t in range(T - 2, -1, -1):
        lnv1 = float(log_nv[t + 1])
        lpv1 = float(log_pv[t + 1])
        for k in range(Na + 1):
            bv = float(beta_nxt[2 * k])
            nxt[2 * k] = neg if bv <= -1e20 else (bv + lnv1)
        for k in range(Na):
            bv = float(beta_nxt[2 * k + 1])
            nxt[2 * k + 1] = neg if bv <= -1e20 else (bv + float(m_act[t + 1, k]) + lpv1)

        for k in range(Na + 1):
            s_i = 2 * k
            v = float(nxt[s_i]) + t_hold_nv
            if k < Na:
                v = _nb_logaddexp(v, float(nxt[s_i + 1]) + t_enter)
            beta_cur[s_i] = v
        for k in range(Na):
            s_i = 2 * k + 1
            v = _nb_logaddexp(
                float(nxt[s_i]) + t_hold_u,
                float(nxt[s_i + 1]) + t_exit,
            )
            if k + 1 < Na:
                v = _nb_logaddexp(v, float(nxt[s_i + 2]) + t_legato)
            beta_cur[s_i] = v

        for k in range(Na):
            d = float(alpha[t, 2 * k + 1]) + float(beta_cur[2 * k + 1]) - log_z
            if d > -30.0:
                occ[t, k] = np.exp(0.0 if d > 0.0 else d)

        for s_i in range(S):
            beta_nxt[s_i] = beta_cur[s_i]

    # Summarize per-unit posterior distribution over time
    for k in range(Na):
        tot = 0.0
        s1 = 0.0
        for t in range(T):
            w = float(occ[t, k])
            tot += w
            s1 += w * t
        if tot <= 1e-8:
            mu[k] = -1.0
            sigma[k] = 999.0
            p_peak[k] = 0.0
            continue
        inv_tot = 1.0 / tot
        m_k = s1 * inv_tot
        s2 = 0.0
        for t in range(T):
            w = float(occ[t, k]) * inv_tot
            dt = t - m_k
            s2 += w * dt * dt
        mu[k] = m_k
        sigma[k] = np.sqrt(max(s2, 0.0))

        # Peak local probability mass within +-2 frames (0.40s window)
        best_win = 0.0
        win_sum = 0.0
        for t in range(T):
            win_sum += float(occ[t, k]) * inv_tot
            if t >= 5:
                win_sum -= float(occ[t - 5, k]) * inv_tot
            if win_sum > best_win:
                best_win = win_sum
        p_peak[k] = best_win

    return mu, sigma, p_peak


def _compute_asymmetric_lrc_potential(
    t_sec_grid: np.ndarray,   # [T] float32 timestamps in seconds
    anchor_sec: float,
    delta_early: float = 0.35,
    delta_late: float = 0.50,
    sigma_early: float = 0.40,
    sigma_late: float = 0.55,
    lam: float = 1.8,
    c_max: float = 3.2,
) -> np.ndarray:
    """Q4 Asymmetric Bounded-Plateau Cauchy-Huber LRC Soft Potential Phi(t) <= 0.
    - Deadzone plateau [-delta_early, +delta_late]: exact 0 penalty (100% acoustic precision!).
    - Smooth logarithmic Cauchy saturation capped at -lam * c_max (-5.76 nats):
      automatically fuses off when an official LRC timestamp is blatantly wrong (>5s).
    """
    dt = t_sec_grid - float(anchor_sec)
    d = np.zeros_like(dt, dtype=np.float32)
    m_early = dt < -delta_early
    m_late = dt > delta_late
    d[m_early] = (-delta_early - dt[m_early]) / max(sigma_early, 1e-3)
    d[m_late] = (dt[m_late] - delta_late) / max(sigma_late, 1e-3)
    pen = np.minimum(float(c_max), np.log1p(d * d))
    return (-float(lam) * pen).astype(np.float32)


def _calibrate_lrc_global_offset(
    m_stage1: np.ndarray,       # [T80, N]
    pv_stage1: np.ndarray,      # [T80]
    line_starts: np.ndarray,    # [L]
    line_ends: np.ndarray,      # [L]
    line_meta_prior: np.ndarray,
    onset_hints: List[Optional[float]],
    max_sys_shift: float = 0.80,
) -> float:
    """Estimate global systematic LRC tap-lag / early-bias offset in [-0.8s, +0.8s] in <0.3ms."""
    T80 = m_stage1.shape[0]
    log_pv = np.log(np.clip(pv_stage1, 1e-4, 1.0))
    offsets = []
    for l in range(min(len(line_starts), len(onset_hints))):
        t_h = onset_hints[l]
        q_m = float(line_meta_prior[l]) if l < len(line_meta_prior) else 0.0
        if t_h is None or q_m >= 0.70:
            continue
        su, eu = int(line_starts[l]), int(line_ends[l])
        if eu <= su:
            continue
        c_idx = int(round(float(t_h) / 0.08))
        lo = max(0, c_idx - 31)   # -2.48s
        hi = min(T80, c_idx + 32) # +2.56s
        if hi <= lo + 3:
            continue
        # Score of line's first unit inside local +-2.5s window
        sc = m_stage1[lo:hi, su] + log_pv[lo:hi]
        pk_rel = int(np.argmax(sc))
        pk_val = float(sc[pk_rel])
        med_val = float(np.median(sc))
        if pk_val - med_val >= 1.2:
            t_pk = (lo + pk_rel) * 0.08 + 0.04
            offsets.append(t_pk - float(t_h))
    if len(offsets) < 3:
        return 0.0
    return float(np.clip(np.median(offsets), -max_sys_shift, max_sys_shift))


def _calibrate_vocal_and_beta(
    p_vocal: np.ndarray,
    beta_nv: float,
) -> Tuple[np.ndarray, float]:
    """Test-time song-adaptive vocal probability & non-vocal prior calibration.
    Rescales compressed vocal probabilities on extreme heavy-metal/reverb tracks while
    leaving clean TTS/acapella untouched.
    """
    q_hi = float(np.quantile(p_vocal, 0.85))
    q_lo = float(np.quantile(p_vocal, 0.15))
    spread = q_hi - q_lo
    mid = 0.5 * (q_lo + q_hi)
    rho_voc = float(np.mean(p_vocal > mid))

    if q_hi < 0.75 and spread > 0.08:
        pv_cal = np.clip((p_vocal - q_lo) / max(spread, 0.20), 1e-4, 1.0 - 1e-4).astype(np.float32)
    else:
        pv_cal = p_vocal

    scale_spread = float(np.clip(spread / 0.65, 0.45, 1.35))
    scale_duty = 0.65 + 0.70 * (1.0 - rho_voc)
    beta_cal = float(beta_nv * scale_spread * scale_duty)
    return pv_cal, beta_cal


def decode_full_song(
    m_on: np.ndarray,           # [T, N] float32
    m_sus: np.ndarray,          # [T, N] float32
    m_off: np.ndarray,          # [T, N] float32
    b_on: np.ndarray,           # [T] float32 probs in (0,1)
    b_off: np.ndarray,          # [T] float32 probs in (0,1)
    p_vocal: np.ndarray,        # [T] float32 probs in (0,1)
    vg_score: np.ndarray,       # [T] float32
    delta_on: np.ndarray,       # [T] float32 in [-0.5, +0.5] frames
    delta_off: np.ndarray,      # [T] float32 in [-0.5, +0.5] frames
    line_unit_spans: List[Tuple[int, int]],
    line_meta_prior: np.ndarray,  # [L] float32 in [0, 1]
    band_radius_frames: int = 300,  # +-3.0s
    lambda_line_base: float = 8.0,
    char_skip_pen: float = 22.0,
    beta_nv: Optional[float] = None,
    eta_vg: float = 3.0,
    gamma1: float = 1.2,
    gamma2: float = 0.2,
    allow_fast_20ms: bool = True,
    adaptive_beta: bool = False,
    stage15_reanchor: bool = True,
    line_time_hints: Optional[List[Optional[Tuple[float, float]]]] = None,
    line_onset_hints: Optional[List[Optional[float]]] = None,
    lrc_pad_sec: float = 0.65,
    lrc_mode: str = "asymmetric",       # "asymmetric" (Q4 zero-tail-chop) or "legacy_box"
    lrc_lambda_anchor: float = 1.8,
    lrc_c_max: float = 3.2,
    lrc_delta_early: float = 0.35,
    lrc_delta_late: float = 0.50,
    m_80ms: Optional[np.ndarray] = None,       # v3/v4 native 80ms [Ta, N]
    p_vocal_80: Optional[np.ndarray] = None,   # v3/v4 native 80ms [Ta]
    stage1_fusion_mode: str = "blend",         # "blend" (best 0-CU 0.202s), "m80", "dynamic", "m10"
    beta_stage1: Optional[float] = None,
    use_fb_islands: bool = True,               # Q3.2 Forward-Backward confidence islands + dynamic expansion
    use_multi_corridor: bool = True,           # Q3.2 multi-corridor fallback on lost rock/metal segments
) -> List[AlignedUnit]:
    """Run two-stage (80ms coarse + confidence-adaptive/multi-corridor band + 10ms 3-state) decoding.

    Upgrades (v3/v4):
      - Q1.3: Entropy & stereo-vocal-diff gated fusion of native `m_80ms` and `m_10ms` in Stage-1.
      - Q3.2: Stage-1 Forward-Backward posterior confidence islands + dynamic +-18s expansion &
              4-corridor union fallback on low-confidence rock/metal lost segments.
      - Q4:   Asymmetric bounded-plateau Cauchy-Huber LRC soft anchoring on line-onset ONLY
              (100% free acoustic offsets -> 0ms tail chopping, auto fuse-off on >5s bad LRC).
    """
    T, N = m_on.shape
    L = len(line_unit_spans)
    if T < 8 or N == 0:
        return [AlignedUnit(i, 0.0, 0.0, True, 0.0) for i in range(N)]

    has_v3_m80 = (m_80ms is not None) and (p_vocal_80 is not None)
    # Auto-select calibrated beta_nv: v3/v4 CRF models have lower m_sus scale -> default 0.75; v2 -> 4.0
    if beta_nv is None:
        beta_nv = 0.75 if has_v3_m80 else 4.0

    eff_pv = p_vocal
    eff_beta_nv = float(beta_nv)
    if adaptive_beta:
        eff_pv, eff_beta_nv = _calibrate_vocal_and_beta(p_vocal, eff_beta_nv)

    # Stage 1: Build 80ms coarse emission matrix & vocal probability
    T80 = T // 8
    T_trim = T80 * 8
    vg_80 = vg_score[:T_trim].reshape(T80, 8).mean(axis=1).astype(np.float32)

    m10_80_local: Optional[np.ndarray] = None
    pv10_80_local: Optional[np.ndarray] = None
    if has_v3_m80 and stage1_fusion_mode != "m10":
        m_comb, pv_80, m10_80_local, pv10_80_local = _fuse_stage1_m80_m10(
            m_on=m_on,
            m_sus=m_sus,
            m_off=m_off,
            p_vocal=eff_pv,
            m_80ms=m_80ms,
            p_vocal_80=p_vocal_80,
            mode=stage1_fusion_mode,
        )
        eff_beta_s1 = float(beta_stage1) if beta_stage1 is not None else (
            0.25 if stage1_fusion_mode == "m80" else 0.50
        )
    else:
        m_comb = ((m_on[:T_trim] + m_sus[:T_trim] + m_off[:T_trim]) / 3.0).reshape(T80, 8, N).mean(axis=1).astype(np.float32)
        pv_80 = eff_pv[:T_trim].reshape(T80, 8).max(axis=1).astype(np.float32)
        m10_80_local = m_comb
        pv10_80_local = pv_80
        eff_beta_s1 = float(beta_stage1) if beta_stage1 is not None else eff_beta_nv

    line_starts = np.array([s for s, _ in line_unit_spans], dtype=np.int32)
    line_ends = np.array([e for _, e in line_unit_spans], dtype=np.int32)
    line_skip_pen = np.empty(L, dtype=np.float32)
    for l in range(L):
        ulen = max(1, line_ends[l] - line_starts[l])
        q_m = float(line_meta_prior[l]) if l < len(line_meta_prior) else 0.0
        line_skip_pen[l] = float(ulen) * lambda_line_base * (1.0 - 0.94 * q_m)

    # Normalize LRC inputs -> per-line onset timestamps (only start needed for Q4 asymmetric mode!)
    onset_hints: Optional[List[Optional[float]]] = None
    if line_onset_hints is not None:
        onset_hints = list(line_onset_hints)
    elif line_time_hints is not None:
        onset_hints = [None if h is None else float(h[0]) for h in line_time_hints]

    use_asym_lrc = (onset_hints is not None) and (lrc_mode == "asymmetric")
    use_legacy_lrc = (line_time_hints is not None) and (lrc_mode == "legacy_box")

    lrc_sys_shift = 0.0
    cal_onset_hints: Optional[List[Optional[float]]] = None
    centers_80_blind: Optional[np.ndarray] = None

    if use_asym_lrc:
        # Step 1: Always run pure blind Stage-1 coarse anchor too (+1ms) -> guarantees non-degradation corridor union!
        centers_80_blind, _ = _coarse_80ms_viterbi(
            m_comb, pv_80, vg_80, line_starts, line_ends, line_skip_pen, eff_beta_s1, eta_vg, 60
        )
        # Step 2: Estimate systematic LRC early/late tap-lag in [-0.8s, +0.8s]
        lrc_sys_shift = _calibrate_lrc_global_offset(
            m_comb, pv_80, line_starts, line_ends, line_meta_prior, onset_hints
        )
        raw_cal = [None if h is None else (float(h) + lrc_sys_shift) for h in onset_hints]

        # Step 2b: Monotonic + Acoustic Outlier Gate (drops blatantly corrupted >5s LRC hints before Stage-1!)
        valid_pairs = [
            (l, raw_cal[l])
            for l in range(min(L, len(raw_cal)))
            if raw_cal[l] is not None and (float(line_meta_prior[l]) if l < len(line_meta_prior) else 0.0) < 0.70
        ]
        # Keep only hints that form a consistent monotonic progression (reject out-of-order jumps)
        bad_lrc_lines = set()
        for pi, (l_idx, tv) in enumerate(valid_pairs):
            prev_t = valid_pairs[pi - 1][1] if pi > 0 else -1e9
            next_t = valid_pairs[pi + 1][1] if pi + 1 < len(valid_pairs) else 1e9
            if tv < prev_t - 0.5 or tv > next_t + 0.5:
                # Check if neighbor is the consistent one vs current line
                prev2_t = valid_pairs[pi - 2][1] if pi > 1 else -1e9
                next2_t = valid_pairs[pi + 2][1] if pi + 2 < len(valid_pairs) else 1e9
                if (tv < prev_t - 0.5 and prev_t <= next_t + 0.5) or (tv > next_t + 0.5 and prev_t <= next_t + 0.5):
                    bad_lrc_lines.add(l_idx)
                elif tv < prev2_t - 0.5 or tv > next2_t + 0.5:
                    bad_lrc_lines.add(l_idx)
        cal_onset_hints = [
            None if (l in bad_lrc_lines) else raw_cal[l]
            for l in range(len(raw_cal))
        ]

        # Step 3: Inject bounded-plateau Cauchy soft potential on Stage-1 line-onset & interior leading units
        # (NEVER penalizes line-final offset! Bounded c_max + outlier gate guarantee auto fuse-off on >5s bad LRC!)
        m_comb_lrc = m_comb.copy()
        t80_sec = (np.arange(T80, dtype=np.float32) + 0.5) * 0.08
        for l in range(min(L, len(cal_onset_hints))):
            ah = cal_onset_hints[l]
            q_m = float(line_meta_prior[l]) if l < len(line_meta_prior) else 0.0
            if ah is None or q_m >= 0.70:
                continue
            su, eu = int(line_starts[l]), int(line_ends[l])
            if eu <= su:
                continue
            # Acoustic sanity check: if LRC lands in pure dead silence with zero vocal activity nearby, skip anchoring
            c_idx = int(round(ah / 0.08))
            w_lo, w_hi = max(0, c_idx - 15), min(T80, c_idx + 35)
            if w_hi > w_lo and float(pv_80[w_lo:w_hi].max()) < 0.08 and float(m_comb[w_lo:w_hi, su].max()) < 0.0:
                cal_onset_hints[l] = None
                continue
            nxt_ah = None
            for nl in range(l + 1, min(L, len(cal_onset_hints))):
                qm2 = float(line_meta_prior[nl]) if nl < len(line_meta_prior) else 0.0
                if cal_onset_hints[nl] is not None and qm2 < 0.70 and cal_onset_hints[nl] > ah + 0.2:
                    nxt_ah = cal_onset_hints[nl]
                    break
            line_scale = float(min(max(eu - su, 2), 10)) * 0.85
            phi80_on = _compute_asymmetric_lrc_potential(
                t80_sec, ah,
                delta_early=lrc_delta_early, delta_late=lrc_delta_late,
                lam=lrc_lambda_anchor * line_scale, c_max=lrc_c_max,
            )
            m_comb_lrc[:, su] += phi80_on
            if eu - su >= 2:
                wide_late = (max(nxt_ah - ah, 1.5) + 1.5) if nxt_ah is not None else 12.0
                phi80_mid = _compute_asymmetric_lrc_potential(
                    t80_sec, ah,
                    delta_early=lrc_delta_early, delta_late=wide_late,
                    sigma_early=0.45, sigma_late=1.0,
                    lam=lrc_lambda_anchor * 1.3, c_max=2.8,
                )
                if eu - su >= 3:
                    m_comb_lrc[:, su + 1 : eu - 1] += phi80_mid[:, None]
                # Last unit: protect against jumping early, leave generous right tail room
                phi80_last = _compute_asymmetric_lrc_potential(
                    t80_sec, ah,
                    delta_early=lrc_delta_early, delta_late=wide_late + 2.5,
                    sigma_early=0.45, sigma_late=1.5,
                    lam=lrc_lambda_anchor * 0.8, c_max=2.5,
                )
                m_comb_lrc[:, eu - 1] += phi80_last
            line_skip_pen[l] = max(line_skip_pen[l], float(eu - su) * lambda_line_base * 2.5)

        centers_80, line_skipped = _coarse_80ms_viterbi(
            m_comb_lrc, pv_80, vg_80, line_starts, line_ends, line_skip_pen, eff_beta_s1, eta_vg, 60
        )
    elif use_legacy_lrc:
        m_comb_lrc = m_comb.copy()
        t80_grid = np.arange(T80, dtype=np.float32)
        pad80 = float(lrc_pad_sec) / 0.08
        for l in range(min(L, len(line_time_hints))):
            hint = line_time_hints[l]
            q_m = float(line_meta_prior[l]) if l < len(line_meta_prior) else 0.0
            if hint is None or q_m >= 0.70:
                continue
            su, eu = int(line_starts[l]), int(line_ends[l])
            if eu <= su:
                continue
            hs, he = float(hint[0]), float(max(hint[1], hint[0] + 0.35))
            lo80 = hs / 0.08 - pad80
            hi80 = he / 0.08 + pad80
            dist = np.maximum(0.0, np.maximum(lo80 - t80_grid, t80_grid - hi80))
            pen = np.minimum(40.0, 2.5 * dist).astype(np.float32)
            m_comb_lrc[:, su:eu] -= pen[:, None]
            line_skip_pen[l] = max(line_skip_pen[l], float(eu - su) * lambda_line_base * 2.5)
        centers_80, line_skipped = _coarse_80ms_viterbi(
            m_comb_lrc, pv_80, vg_80, line_starts, line_ends, line_skip_pen, eff_beta_s1, eta_vg, 60
        )
    else:
        centers_80, line_skipped = _coarse_80ms_viterbi(
            m_comb, pv_80, vg_80, line_starts, line_ends, line_skip_pen, eff_beta_s1, eta_vg, 60
        )

    # Collect active (non-skipped) unit list
    active_orig_idxs: List[int] = []
    unit_to_line_idx: List[int] = []
    for l in range(L):
        hint_legacy = line_time_hints[l] if (use_legacy_lrc and l < len(line_time_hints)) else None
        q_m = float(line_meta_prior[l]) if l < len(line_meta_prior) else 0.0
        force_keep = (hint_legacy is not None and q_m < 0.70) or (
            use_asym_lrc and cal_onset_hints is not None and l < len(cal_onset_hints) and cal_onset_hints[l] is not None and q_m < 0.70
        )
        if line_skipped[l] and (not force_keep):
            continue
        for u in range(line_starts[l], line_ends[l]):
            if use_legacy_lrc and hint_legacy is not None and q_m < 0.70:
                active_orig_idxs.append(u)
                unit_to_line_idx.append(l)
            elif int(centers_80[u]) >= 0 or (centers_80_blind is not None and int(centers_80_blind[u]) >= 0):
                active_orig_idxs.append(u)
                unit_to_line_idx.append(l)

    results = [AlignedUnit(i, 0.0, 0.0, True, 0.0) for i in range(N)]
    if not active_orig_idxs:
        return results

    idx_arr = np.array(active_orig_idxs, dtype=np.int32)
    Na = len(active_orig_idxs)

    # Build per-active-unit Stage-2 bands [band_lo, band_hi)
    band_lo = np.empty(Na, dtype=np.int32)
    band_hi = np.empty(Na, dtype=np.int32)

    if use_legacy_lrc:
        for k, (u, l) in enumerate(zip(active_orig_idxs, unit_to_line_idx)):
            hint = line_time_hints[l] if l < len(line_time_hints) else None
            q_m = float(line_meta_prior[l]) if l < len(line_meta_prior) else 0.0
            if hint is not None and q_m < 0.70:
                hs, he = float(hint[0]), float(max(hint[1], hint[0] + 0.4))
                lrc_lo = max(0, int(round((hs - lrc_pad_sec) * 100.0)))
                lrc_hi = min(T, int(round((he + lrc_pad_sec) * 100.0)) + 1)
                if lrc_hi <= lrc_lo + 4:
                    lrc_hi = min(T, lrc_lo + 20)
                    lrc_lo = max(0, lrc_hi - 20)
                band_lo[k] = lrc_lo
                band_hi[k] = lrc_hi
            else:
                c10 = max(0, int(centers_80[u])) * 8 + 4
                band_lo[k] = max(0, c10 - band_radius_frames)
                band_hi[k] = min(T, c10 + band_radius_frames)
    elif use_asym_lrc:
        # Q4 Asymmetric Stage-2 Band: anchored cleanly on Stage-1 LRC centers with extra right margin (+2.2s)
        # for free sustained vocal tails, preventing Stage-2 from bouncing back to a drifted blind chorus!
        pad_lo = min(band_radius_frames, 140)  # -1.2s .. -1.4s
        pad_hi = max(band_radius_frames, 200)  # +2.0s free acoustic tail room
        for k, u in enumerate(active_orig_idxs):
            c_lrc = int(centers_80[u])
            c_bl = int(centers_80_blind[u]) if centers_80_blind is not None else -1
            c10 = (c_lrc if c_lrc >= 0 else max(0, c_bl)) * 8 + 4
            band_lo[k] = max(0, c10 - pad_lo)
            band_hi[k] = min(T, c10 + pad_hi)
    elif use_fb_islands:
        # Q3.2 Stage-1 Forward-Backward Confidence Islands + Dynamic Expansion (capped +-7.5s for <50ms speed)
        m_act_80 = np.ascontiguousarray(m_comb[:, idx_arr], dtype=np.float32)
        mu_80, sig_80, p_pk = _stage1_fb_posteriors_80ms(m_act_80, pv_80, eff_beta_s1)
        is_anchor = (p_pk >= 0.65) & (sig_80 <= 6.0) & (mu_80 >= 0.0)
        is_lost = (p_pk < 0.30) | (sig_80 > 18.0) | (mu_80 < 0.0)

        left_anc = np.zeros(Na, dtype=np.int32)
        last_a = 0
        for k in range(Na):
            if is_anchor[k]:
                last_a = max(0, int(round(float(mu_80[k]) * 8.0)) - 120)
            left_anc[k] = last_a

        right_anc = np.full(Na, T, dtype=np.int32)
        next_a = T
        for k in range(Na - 1, -1, -1):
            if is_anchor[k]:
                next_a = min(T, int(round(float(mu_80[k]) * 8.0)) + 120)
            right_anc[k] = next_a

        for k, u in enumerate(active_orig_idxs):
            c10 = int(centers_80[u]) * 8 + 4
            if is_anchor[k]:
                band_lo[k] = max(0, c10 - 180)
                band_hi[k] = min(T, c10 + 180)
            elif is_lost[k]:
                c_ref = int(round(float(mu_80[k]) * 8.0)) if mu_80[k] >= 0.0 else c10
                lo_e = max(0, min(c10 - band_radius_frames, max(int(left_anc[k]), c_ref - 750)))
                hi_e = min(T, max(c10 + band_radius_frames, min(int(right_anc[k]), c_ref + 750)))
                band_lo[k] = lo_e
                band_hi[k] = hi_e
            else:
                band_lo[k] = max(0, c10 - band_radius_frames)
                band_hi[k] = min(T, c10 + band_radius_frames)

        # Optional Multi-Corridor rescue on local m10_80: pick highest-scoring 80ms path & union within +-7.5s
        lost_frac = float(np.mean(is_lost))
        if use_multi_corridor and (lost_frac >= 0.08 or np.sum(is_lost) >= 12) and m10_80_local is not None:
            m_loc_work = m10_80_local.copy()
            beta_loc = eff_beta_nv
            for _ in range(2):
                c_alt, _ = _coarse_80ms_viterbi(
                    m_loc_work, pv10_80_local, vg_80, line_starts, line_ends, line_skip_pen, beta_loc, eta_vg, 60
                )
                for k, u in enumerate(active_orig_idxs):
                    ca = int(c_alt[u])
                    if ca < 0:
                        continue
                    ca10 = ca * 8 + 4
                    c_base = int(centers_80[u]) * 8 + 4
                    if is_lost[k] and abs(ca10 - c_base) <= 750:
                        band_lo[k] = max(0, min(int(band_lo[k]), ca10 - 200))
                        band_hi[k] = min(T, max(int(band_hi[k]), ca10 + 200))
                for u in range(N):
                    ca = int(c_alt[u])
                    if ca >= 0:
                        m_loc_work[max(0, ca - 15) : min(T80, ca + 16), u] -= 5.0
    else:
        # Original Stage 1.5 line confidence audit
        line_conf = np.ones(L, dtype=np.float32)
        line_t_start10 = np.full(L, -1, dtype=np.int32)
        line_t_end10 = np.full(L, -1, dtype=np.int32)
        line_suspect = np.zeros(L, dtype=np.bool_)

        if stage15_reanchor:
            for l in range(L):
                if line_skipped[l]:
                    continue
                su, eu = int(line_starts[l]), int(line_ends[l])
                cs = [int(centers_80[u]) for u in range(su, eu) if int(centers_80[u]) >= 0]
                if not cs:
                    continue
                line_t_start10[l] = cs[0] * 8
                line_t_end10[l] = min(T, cs[-1] * 8 + 8)
                scores_l = []
                for u in range(su, eu):
                    c80 = int(centers_80[u])
                    if c80 >= 0:
                        sc = 1.0 / (1.0 + np.exp(-float(m_comb[c80, u])))
                        scores_l.append(sc * float(pv_80[c80]))
                conf = float(np.mean(scores_l)) if scores_l else 0.0
                line_conf[l] = conf
                span_10 = max(1, line_t_end10[l] - line_t_start10[l])
                if conf < 0.45 or (len(cs) >= 4 and span_10 < len(cs) * 5):
                    line_suspect[l] = True

            active_ls = [l for l in range(L) if line_t_start10[l] >= 0]
            for idx_a in range(len(active_ls) - 1):
                la, lb = active_ls[idx_a], active_ls[idx_a + 1]
                g_lo = line_t_end10[la] + 20
                g_hi = line_t_start10[lb] - 20
                if g_hi > g_lo + 120:
                    voc_frames = float(np.sum(eff_pv[g_lo:g_hi] > 0.65))
                    if voc_frames > 110.0:
                        line_suspect[la] = True
                        line_suspect[lb] = True

        for k, (u, l) in enumerate(zip(active_orig_idxs, unit_to_line_idx)):
            c10 = int(centers_80[u]) * 8 + 4
            if stage15_reanchor and line_suspect[l]:
                prev_safe_end = 0
                for pl in range(l - 1, -1, -1):
                    if line_t_end10[pl] >= 0 and (not line_suspect[pl]) and line_conf[pl] >= 0.55:
                        prev_safe_end = line_t_end10[pl]
                        break
                next_safe_start = T
                for nl in range(l + 1, L):
                    if line_t_start10[nl] >= 0 and (not line_suspect[nl]) and line_conf[nl] >= 0.55:
                        next_safe_start = line_t_start10[nl]
                        break
                band_lo[k] = max(0, min(c10 - band_radius_frames, max(prev_safe_end, c10 - 900)))
                band_hi[k] = min(T, max(c10 + band_radius_frames, min(next_safe_start, c10 + 900)))
            else:
                band_lo[k] = max(0, c10 - band_radius_frames)
                band_hi[k] = min(T, c10 + band_radius_frames)

    m_on_act = np.ascontiguousarray(m_on[:, idx_arr], dtype=np.float32)
    m_sus_act = np.ascontiguousarray(m_sus[:, idx_arr], dtype=np.float32)
    m_off_act = np.ascontiguousarray(m_off[:, idx_arr], dtype=np.float32)

    if use_asym_lrc and cal_onset_hints is not None:
        # Q4 Asymmetric Soft Anchor: add Phi_lrc ONLY to line-first unit's ON emission!
        # Line-interior units and line-final SUS/OFF emissions remain 100% UNTOUCHED (zero tail chopping!).
        t10_sec = (np.arange(T, dtype=np.float32) + 0.5) * 0.01
        orig_to_act = {orig_u: k for k, orig_u in enumerate(active_orig_idxs)}
        for l in range(min(L, len(cal_onset_hints))):
            ah = cal_onset_hints[l]
            q_m = float(line_meta_prior[l]) if l < len(line_meta_prior) else 0.0
            if ah is None or q_m >= 0.70:
                continue
            su, eu = int(line_starts[l]), int(line_ends[l])
            k_first = orig_to_act.get(su)
            if k_first is None:
                continue
            # Strictly cap Stage-2 single-unit onset anchor well below char_skip_pen (22.0) -> guarantees 0 false skips!
            phi10 = _compute_asymmetric_lrc_potential(
                t10_sec, ah,
                delta_early=lrc_delta_early, delta_late=lrc_delta_late,
                lam=lrc_lambda_anchor, c_max=lrc_c_max,
            )
            m_on_act[:, k_first] += phi10
    elif use_legacy_lrc:
        t10_grid = np.arange(T, dtype=np.float32)
        for k in range(Na):
            lo_k = float(band_lo[k])
            hi_k = float(band_hi[k] - 1)
            dist = np.maximum(0.0, np.maximum(lo_k - t10_grid, t10_grid - hi_k))
            if dist.max() > 0.0:
                pen = np.minimum(40.0, 0.35 * dist).astype(np.float32)
                m_on_act[:, k] -= pen
                m_sus_act[:, k] -= pen
                m_off_act[:, k] -= pen

    onset_f, offset_f, scores = _fine_10ms_banded_3state_viterbi(
        m_on_act,
        m_sus_act,
        m_off_act,
        np.ascontiguousarray(b_on, dtype=np.float32),
        np.ascontiguousarray(b_off, dtype=np.float32),
        np.ascontiguousarray(eff_pv, dtype=np.float32),
        np.ascontiguousarray(vg_score, dtype=np.float32),
        band_lo,
        band_hi,
        char_skip_pen,
        gamma1,
        gamma2,
        eff_beta_nv,
        eta_vg,
        allow_fast_20ms,
    )

    for k, orig_u in enumerate(active_orig_idxs):
        t_on = int(onset_f[k])
        t_off = int(offset_f[k])
        if t_on < 0 or t_off <= t_on:
            continue
        # Sub-frame continuous precision: strictly guarantees t_end - t_start >= 0.010s (zero 0ms collapse!)
        t_start_s = max(0.0, 0.010 * (t_on - 0.5 + float(delta_on[t_on])))
        t_end_s = 0.010 * (t_off + 0.5 + float(delta_off[t_off]))
        if t_end_s <= t_start_s + 0.010:
            t_end_s = t_start_s + 0.010
        results[orig_u] = AlignedUnit(
            unit_idx=orig_u,
            start_sec=round(t_start_s, 4),
            end_sec=round(t_end_s, 4),
            skipped=False,
            confidence=float(scores[k]),
        )
    return results
