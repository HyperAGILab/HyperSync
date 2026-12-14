"""FP32 numerically stable loss functions for HyperSync-420M.

All log-space and DP losses run with autocast disabled (strict FP32) to prevent
BF16 catastrophic absorption over 24,000+ frame full-song sequences.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False


def binary_focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
    pos_weight: float = 4.0,
) -> torch.Tensor:
    """Stable FP32 focal loss for sparse 10ms onset/offset boundary heatmaps."""
    logits = logits.float()
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    mod = (1.0 - p_t).clamp(min=1e-6) ** gamma
    weight = 1.0 + (pos_weight - 1.0) * targets
    loss = mod * weight * bce
    if mask is not None:
        m = mask.float()
        return (loss * m).sum() / m.sum().clamp(min=1.0)
    return loss.mean()


def local_1d_binary_emd_loss(
    boundary_logits: torch.Tensor,  # [B, T]
    gt_frames: List[torch.Tensor],  # list of [N_b] float frame indices for exact samples
    is_exact: torch.Tensor,         # [B] bool (ONLY exact 10ms samples update boundary head!)
    window_radius: int = 15,        # +-150ms local window
    sigma: float = 1.2,
) -> torch.Tensor:
    """Vectorized Local 1D Wasserstein-1 (Earth Mover's Distance) over normalized boundary CDFs.
    Forces predicted onset/offset peaks to collapse sharply onto true 10ms boundaries (~500x faster than loop).
    """
    device = boundary_logits.device
    probs = torch.sigmoid(boundary_logits.float())
    B, T = probs.shape
    if T < 3:
        return probs.sum() * 0.0

    b_chunks: List[torch.Tensor] = []
    tau_chunks: List[torch.Tensor] = []
    is_ex_cpu = is_exact.detach().cpu().tolist()
    for b in range(B):
        if not is_ex_cpu[b]:
            continue
        ts = gt_frames[b]
        if ts.numel() == 0:
            continue
        ts_f = ts.to(device=device, dtype=torch.float32)
        c = torch.floor(ts_f + 0.5).long()
        valid = (c >= 0) & (c < T)
        if valid.any():
            ts_v = ts_f[valid]
            b_chunks.append(torch.full((ts_v.shape[0],), b, device=device, dtype=torch.long))
            tau_chunks.append(ts_v)

    if not tau_chunks:
        return probs.sum() * 0.0

    b_idx = torch.cat(b_chunks, dim=0)     # [M]
    taus = torch.cat(tau_chunks, dim=0)    # [M]
    centers = torch.floor(taus + 0.5).long()  # [M]

    # Build [M, 2R+1] positions and boundary validity mask matching [max(0, c-R), min(T, c+R+1))
    offs = torch.arange(-window_radius, window_radius + 1, device=device, dtype=torch.long)  # [W]
    pos = centers.unsqueeze(1) + offs.unsqueeze(0)  # [M, W]
    in_bounds = (pos >= 0) & (pos < T)              # [M, W]
    win_len = in_bounds.sum(dim=1)                  # [M]
    keep = win_len >= 3
    if not keep.any():
        return probs.sum() * 0.0

    b_idx = b_idx[keep]
    taus = taus[keep]
    pos = pos[keep]
    in_bounds = in_bounds[keep]
    win_len = win_len[keep].float()
    in_f = in_bounds.float()

    pos_safe = pos.clamp(0, T - 1)
    p_win = probs[b_idx.unsqueeze(1), pos_safe] * in_f  # [M, W]
    p_num = (p_win + 1e-6) * in_f
    p_pdf = p_num / (p_win.sum(dim=1, keepdim=True) + 1e-6 * win_len.unsqueeze(1))

    y_win = torch.exp(-0.5 * ((pos.float() - taus.unsqueeze(1)) / sigma) ** 2) * in_f
    y_pdf = y_win / y_win.sum(dim=1, keepdim=True).clamp(min=1e-6)

    # Because out-of-bounds slots have 0 mass in both p_pdf and y_pdf, masked CDF diff is exact!
    cdf_diff = torch.abs(torch.cumsum(p_pdf, dim=1) - torch.cumsum(y_pdf, dim=1)) * in_f
    per_win_mean = cdf_diff.sum(dim=1) / win_len
    return per_win_mean.mean()


def bounded_shift_invariant_weak_loss(
    m_on: torch.Tensor,               # [T, N]
    m_sus: torch.Tensor,              # [T, N]
    vocal_logit: torch.Tensor,        # [T]
    weak_on_frames: torch.Tensor,     # [K_sung] integer/float frame indices (aligned to sung_unit_indices)
    weak_off_frames: torch.Tensor,    # [K_sung]
    line_spans: List[Tuple[int, int]],
    sung_unit_indices: Optional[List[int]] = None,
    shift_min: int = -3,              # -30ms
    shift_max: int = 8,               # +80ms (typical human tap lag)
    slack: int = 2,                   # +-20ms tolerance margin
) -> torch.Tensor:
    """Bounded shift-invariant Slack-Box loss for weakly-labeled commercial karaoke lyrics.
    Searches integer shift delta in [-30ms, +80ms] per line (no grad) to neutralize
    human tap-lag before computing onset+sustain alignment loss (offset is left unmasked
    so artificial gap=0 karaoke labels never corrupt natural sustain/breath endings).
    Properly maps all_units indices to sung_unit_indices so injected dirty metadata lines
    are cleanly skipped without IndexError or timestamp mis-indexing.
    """
    T, N = m_on.shape
    device = m_on.device
    n_weak = int(weak_on_frames.numel())
    if T == 0 or N == 0 or n_weak == 0:
        return m_on.sum() * 0.0

    if sung_unit_indices is not None:
        u_to_k = {int(ui): k for k, ui in enumerate(sung_unit_indices) if 0 <= int(ui) < N and k < n_weak}
    else:
        u_to_k = {k: k for k in range(min(N, n_weak))}

    loss_sum = torch.tensor(0.0, device=device, dtype=torch.float32)
    n_valid = 0

    for s_u, e_u in line_spans:
        s_c = max(0, int(s_u))
        e_c = min(N, int(e_u))
        if e_c <= s_c:
            continue
        pairs = [(ui, u_to_k[ui]) for ui in range(s_c, e_c) if ui in u_to_k]
        if not pairs:
            continue
        ons_vals = [float(weak_on_frames[k].item()) for _, k in pairs]
        # Zero-grad discrete shift search per line
        best_delta = 0
        best_score = -1e18
        with torch.no_grad():
            for delta in range(shift_min, shift_max + 1):
                sc = 0.0
                for (ui, _), on_f in zip(pairs, ons_vals):
                    c = int(round(on_f)) - delta
                    lo = max(0, c - slack)
                    hi = min(T, c + slack + 1)
                    if hi > lo:
                        sc += float(m_on[lo:hi, ui].max().item())
                if sc > best_score:
                    best_score = sc
                    best_delta = delta

        # Differentiable Slack-Box positive pulling + clip-wide negative contrast
        # Symmetric LogSumExp over [lo_on:hi_on] for ALL units guarantees loss_u >= 0.0 ALWAYS
        # (eliminates the LogSumExp-vs-Mean Dirac spike reward hack that drove loss_3state negative!).
        for (ui, _), on_f in zip(pairs, ons_vals):
            c_on = int(round(on_f)) - best_delta
            lo_on = max(0, c_on - slack)
            hi_on = min(T, c_on + slack + 1)
            if hi_on <= lo_on:
                continue
            all_logits = torch.logsumexp(m_on[lo_on:hi_on, :], dim=0)  # [N]
            pos_logit = all_logits[ui]
            loss_u = -pos_logit + torch.logsumexp(all_logits, dim=0)
            loss_sum = loss_sum + loss_u
            n_valid += 1

    if n_valid == 0:
        return m_on.sum() * 0.0
    return loss_sum / float(n_valid)


NEG_INF = -1e9
_NEG_THRESH = -5e8


if _HAS_NUMBA:
    @njit(cache=True)
    def _nb_logaddexp2(a: float, b: float) -> float:
        if a <= _NEG_THRESH:
            return b
        if b <= _NEG_THRESH:
            return a
        if a >= b:
            return a + math.log1p(math.exp(b - a))
        return b + math.log1p(math.exp(a - b))

    @njit(cache=True)
    def _nb_hmm_one(
        psi: np.ndarray,       # [T, S] float32
        T: int,
        S: int,
        trans: np.ndarray,     # [5] float32
        gamma_out: np.ndarray, # [T, S] float32 (written in-place)
        gt_out: np.ndarray,    # [5] float32 (written in-place)
    ) -> float:
        t_enter = float(trans[0])
        t_exit = float(trans[1])
        t_legato = float(trans[2])
        t_hold_nv = float(trans[3])
        t_hold_u = float(trans[4])
        neg = -1e9
        N = (S - 1) // 2

        alpha = np.full((T, S), neg, dtype=np.float32)
        alpha[0, 0] = psi[0, 0]
        if S > 1:
            alpha[0, 1] = psi[0, 1]

        for t in range(1, T):
            # Even states 2k (k=0..N)
            for k in range(N + 1):
                s_idx = 2 * k
                v = float(alpha[t - 1, s_idx]) + t_hold_nv
                if k > 0:
                    v = _nb_logaddexp2(v, float(alpha[t - 1, s_idx - 1]) + t_exit)
                alpha[t, s_idx] = np.float32(float(psi[t, s_idx]) + v)
            # Odd states 2k+1 (k=0..N-1)
            for k in range(N):
                s_idx = 2 * k + 1
                v = _nb_logaddexp2(
                    float(alpha[t - 1, s_idx]) + t_hold_u,
                    float(alpha[t - 1, s_idx - 1]) + t_enter,
                )
                if k > 0:
                    v = _nb_logaddexp2(v, float(alpha[t - 1, s_idx - 2]) + t_legato)
                alpha[t, s_idx] = np.float32(float(psi[t, s_idx]) + v)

        if S >= 2:
            log_z = _nb_logaddexp2(float(alpha[T - 1, S - 2]), float(alpha[T - 1, S - 1]))
        else:
            log_z = float(alpha[T - 1, 0])

        for i in range(5):
            gt_out[i] = 0.0
        if not math.isfinite(log_z) or log_z <= _NEG_THRESH:
            for t in range(T):
                for s in range(S):
                    gamma_out[t, s] = 0.0
            return log_z

        beta_nxt = np.full(S, neg, dtype=np.float32)
        beta_cur = np.full(S, neg, dtype=np.float32)
        nxt = np.full(S, neg, dtype=np.float32)
        beta_nxt[S - 1] = 0.0
        if S >= 2:
            beta_nxt[S - 2] = 0.0

        # t = T - 1 posterior occupancy
        for s in range(S):
            a_v = float(alpha[T - 1, s])
            b_v = float(beta_nxt[s])
            if a_v > _NEG_THRESH and b_v > _NEG_THRESH:
                d = a_v + b_v - log_z
                if d > 0.0:
                    d = 0.0
                elif d < -40.0:
                    d = -40.0
                gamma_out[T - 1, s] = np.float32(math.exp(d))
            else:
                gamma_out[T - 1, s] = 0.0

        g0 = 0.0
        g1 = 0.0
        g2 = 0.0
        g3 = 0.0
        g4 = 0.0

        for t in range(T - 2, -1, -1):
            for s in range(S):
                bv = float(beta_nxt[s])
                pv = float(psi[t + 1, s])
                nxt[s] = np.float32(neg if (bv <= _NEG_THRESH or pv <= _NEG_THRESH) else (bv + pv))

            # Expected transition counts
            if S >= 3:
                for k in range(N):
                    # 2k -> 2k+1 (enter)
                    la = float(alpha[t, 2 * k])
                    lb = float(nxt[2 * k + 1])
                    if la > _NEG_THRESH and lb > _NEG_THRESH:
                        d = la + lb + t_enter - log_z
                        if d > -40.0:
                            g0 += math.exp(0.0 if d > 0.0 else d)
                    # 2k+1 -> 2k+2 (exit)
                    la = float(alpha[t, 2 * k + 1])
                    lb = float(nxt[2 * k + 2])
                    if la > _NEG_THRESH and lb > _NEG_THRESH:
                        d = la + lb + t_exit - log_z
                        if d > -40.0:
                            g1 += math.exp(0.0 if d > 0.0 else d)
                    # 2k+1 -> 2k+3 (legato)
                    if k + 1 < N:
                        lb2 = float(nxt[2 * k + 3])
                        if la > _NEG_THRESH and lb2 > _NEG_THRESH:
                            d = la + lb2 + t_legato - log_z
                            if d > -40.0:
                                g2 += math.exp(0.0 if d > 0.0 else d)
                    # 2k+1 -> 2k+1 (hold_u)
                    lb_u = float(nxt[2 * k + 1])
                    if la > _NEG_THRESH and lb_u > _NEG_THRESH:
                        d = la + lb_u + t_hold_u - log_z
                        if d > -40.0:
                            g4 += math.exp(0.0 if d > 0.0 else d)
                for k in range(N + 1):
                    # 2k -> 2k (hold_nv)
                    la = float(alpha[t, 2 * k])
                    lb = float(nxt[2 * k])
                    if la > _NEG_THRESH and lb > _NEG_THRESH:
                        d = la + lb + t_hold_nv - log_z
                        if d > -40.0:
                            g3 += math.exp(0.0 if d > 0.0 else d)

            # Backward beta_cur
            for k in range(N + 1):
                s_idx = 2 * k
                v = float(nxt[s_idx]) + t_hold_nv
                if k < N:
                    v = _nb_logaddexp2(v, float(nxt[s_idx + 1]) + t_enter)
                beta_cur[s_idx] = np.float32(v)
            for k in range(N):
                s_idx = 2 * k + 1
                v = _nb_logaddexp2(
                    float(nxt[s_idx]) + t_hold_u,
                    float(nxt[s_idx + 1]) + t_exit,
                )
                if k + 1 < N:
                    v = _nb_logaddexp2(v, float(nxt[s_idx + 2]) + t_legato)
                beta_cur[s_idx] = np.float32(v)

            # Posterior occupancy at frame t
            for s in range(S):
                a_v = float(alpha[t, s])
                b_v = float(beta_cur[s])
                if a_v > _NEG_THRESH and b_v > _NEG_THRESH:
                    d = a_v + b_v - log_z
                    if d > 0.0:
                        d = 0.0
                    elif d < -40.0:
                        d = -40.0
                    gamma_out[t, s] = np.float32(math.exp(d))
                else:
                    gamma_out[t, s] = 0.0

            # Swap beta_nxt and beta_cur
            for s in range(S):
                beta_nxt[s] = beta_cur[s]

        gt_out[0] = np.float32(g0)
        gt_out[1] = np.float32(g1)
        gt_out[2] = np.float32(g2)
        gt_out[3] = np.float32(g3)
        gt_out[4] = np.float32(g4)
        return log_z

    @njit(parallel=True, cache=True)
    def _nb_hmm_batch(
        psi_pad: np.ndarray,   # [M, T_max, S_max] float32
        t_lens: np.ndarray,    # [M] int64
        s_lens: np.ndarray,    # [M] int64
        trans: np.ndarray,     # [5] float32
    ):
        M, T_max, S_max = psi_pad.shape
        log_zs = np.empty(M, dtype=np.float32)
        gamma_pad = np.zeros((M, T_max, S_max), dtype=np.float32)
        g_trans = np.zeros((M, 5), dtype=np.float32)
        for m in prange(M):
            Tm = int(t_lens[m])
            Sm = int(s_lens[m])
            if Tm < 1 or Sm < 1:
                log_zs[m] = np.float32(0.0)
                continue
            log_zs[m] = np.float32(
                _nb_hmm_one(psi_pad[m, :Tm, :Sm], Tm, Sm, trans, gamma_pad[m, :Tm, :Sm], g_trans[m])
            )
        return log_zs, gamma_pad, g_trans


def _hmm_forward_dp(psi: torch.Tensor, trans: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strict FP32 monotonic HMM Forward DP for single sequence.
    psi: [T, S] where S = 2*N + 1 (even=NV, odd=Unit).
    trans: [5] = [t_enter, t_exit, t_legato, t_hold_nv, t_hold_u].
    Returns (alpha [T, S], logZ scalar).
    """
    T, S = psi.shape
    device = psi.device
    t_enter, t_exit, t_legato, t_hold_nv, t_hold_u = trans[0], trans[1], trans[2], trans[3], trans[4]
    neg = torch.tensor(NEG_INF, device=device, dtype=torch.float32)

    alpha = torch.full((T, S), NEG_INF, device=device, dtype=torch.float32)
    alpha[0, 0] = psi[0, 0]
    if S > 1:
        alpha[0, 1] = psi[0, 1]

    neg_1 = neg.view(1)
    for t in range(1, T):
        prev = alpha[t - 1]
        prev_e = prev[0::2]  # [N+1]
        prev_o = prev[1::2]  # [N]

        # Even states (NV 2k): stay from 2k, or exit from 2k-1
        e_stay = prev_e + t_hold_nv
        e_from_o = torch.cat([neg_1, prev_o + t_exit], dim=0)
        new_e = psi[t, 0::2] + torch.logaddexp(e_stay, e_from_o)

        # Odd states (Unit 2k+1): stay from 2k+1, enter from 2k, or legato from 2k-1
        o_stay = prev_o + t_hold_u
        o_from_e = prev_e[:-1] + t_enter
        if prev_o.shape[0] > 1:
            o_from_o = torch.cat([neg_1, prev_o[:-1] + t_legato], dim=0)
            o_in = torch.logaddexp(torch.logaddexp(o_stay, o_from_e), o_from_o)
        else:
            o_in = torch.logaddexp(o_stay, o_from_e)
        new_o = psi[t, 1::2] + o_in

        alpha[t, 0::2] = new_e
        alpha[t, 1::2] = new_o

    if S >= 2:
        log_z = torch.logaddexp(alpha[T - 1, S - 2], alpha[T - 1, S - 1])
    else:
        log_z = alpha[T - 1, 0]
    return alpha, log_z


def _hmm_backward_and_grad(
    psi: torch.Tensor,
    alpha: torch.Tensor,
    log_z: torch.Tensor,
    trans: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact analytical backward pass for monotonic HMM logZ in strict FP32.
    Returns (gamma = d(logZ)/d(psi) [T, S], d(logZ)/d(trans) [5]).
    """
    T, S = psi.shape
    device = psi.device
    t_enter, t_exit, t_legato, t_hold_nv, t_hold_u = trans[0], trans[1], trans[2], trans[3], trans[4]
    neg = torch.tensor(NEG_INF, device=device, dtype=torch.float32)
    neg_1 = neg.view(1)

    beta = torch.full((T, S), NEG_INF, device=device, dtype=torch.float32)
    beta[T - 1, S - 1] = 0.0
    if S >= 2:
        beta[T - 1, S - 2] = 0.0

    for t in range(T - 2, -1, -1):
        nxt = beta[t + 1] + psi[t + 1]
        nxt_e = nxt[0::2]  # [N+1]
        nxt_o = nxt[1::2]  # [N]

        # From even 2k -> 2k (hold_nv) or 2k+1 (enter)
        be_stay = nxt_e + t_hold_nv
        be_to_o = torch.cat([nxt_o + t_enter, neg_1], dim=0)
        beta[t, 0::2] = torch.logaddexp(be_stay, be_to_o)

        # From odd 2k+1 -> 2k+1 (hold_u), 2k+2 (exit), or 2k+3 (legato)
        bo_stay = nxt_o + t_hold_u
        bo_to_e = nxt_e[1:] + t_exit
        if nxt_o.shape[0] > 1:
            bo_to_o = torch.cat([nxt_o[1:] + t_legato, neg_1], dim=0)
            beta[t, 1::2] = torch.logaddexp(torch.logaddexp(bo_stay, bo_to_e), bo_to_o)
        else:
            beta[t, 1::2] = torch.logaddexp(bo_stay, bo_to_e)

    # State posterior occupancy gamma[t, s] in [0, 1]
    log_gamma = alpha + beta - log_z
    valid = (alpha > NEG_INF * 0.5) & (beta > NEG_INF * 0.5) & torch.isfinite(log_z)
    gamma = torch.where(valid, torch.exp(log_gamma.clamp(min=-40.0, max=0.0)), torch.zeros_like(log_gamma))

    # Expected transition counts = d(logZ)/d(trans)
    g_trans = torch.zeros(5, device=device, dtype=torch.float32)
    if T > 1 and S >= 3 and torch.isfinite(log_z):
        a_t = alpha[:-1]                      # [T-1, S]
        nb_t = beta[1:] + psi[1:]             # [T-1, S]
        ae, ao = a_t[:, 0::2], a_t[:, 1::2]
        nbe, nbo = nb_t[:, 0::2], nb_t[:, 1::2]

        def _exp_cnt(la: torch.Tensor, lb: torch.Tensor, tv: torch.Tensor) -> torch.Tensor:
            v = (la > NEG_INF * 0.5) & (lb > NEG_INF * 0.5)
            return torch.where(v, torch.exp((la + lb + tv - log_z).clamp(min=-40.0, max=0.0)), torch.zeros_like(la)).sum()

        g_trans[0] = _exp_cnt(ae[:, :-1], nbo, t_enter)       # 2k -> 2k+1
        g_trans[1] = _exp_cnt(ao, nbe[:, 1:], t_exit)         # 2k+1 -> 2k+2
        if ao.shape[1] > 1:
            g_trans[2] = _exp_cnt(ao[:, :-1], nbo[:, 1:], t_legato)  # 2k+1 -> 2k+3
        g_trans[3] = _exp_cnt(ae, nbe, t_hold_nv)             # 2k -> 2k
        g_trans[4] = _exp_cnt(ao, nbo, t_hold_u)              # 2k+1 -> 2k+1

    return gamma, g_trans


class _MonotonicHMMPartitionFn(torch.autograd.Function):
    """Differentiable FP32 monotonic HMM log-partition function with O(1) autograd graph memory.
    Uses Numba C-speed analytical forward-backward when available (~500x faster than Python DP loop).
    """

    @staticmethod
    def forward(ctx, psi: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
        device = psi.device
        with torch.no_grad():
            psi_f = psi.float().contiguous()
            trans_f = trans.float().contiguous()
            if _HAS_NUMBA:
                T, S = psi_f.shape
                psi_np = psi_f.detach().cpu().numpy()
                trans_np = trans_f.detach().cpu().numpy()
                gamma_np = np.zeros((T, S), dtype=np.float32)
                gt_np = np.zeros(5, dtype=np.float32)
                lz = _nb_hmm_one(psi_np, T, S, trans_np, gamma_np, gt_np)
                log_z = torch.tensor(lz, device=device, dtype=torch.float32)
                gamma = torch.from_numpy(gamma_np).to(device=device, non_blocking=True)
                g_trans = torch.from_numpy(gt_np).to(device=device, non_blocking=True)
                ctx.use_cached_grad = True
                ctx.save_for_backward(gamma, g_trans)
                return log_z
            alpha, log_z = _hmm_forward_dp(psi_f, trans_f)
        ctx.use_cached_grad = False
        ctx.save_for_backward(psi_f, alpha, log_z, trans_f)
        return log_z

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g_out = grad_out.float()
        if getattr(ctx, "use_cached_grad", False):
            gamma, g_trans = ctx.saved_tensors
            return gamma * g_out, g_trans * g_out
        psi_f, alpha, log_z, trans_f = ctx.saved_tensors
        with torch.no_grad():
            gamma, g_trans = _hmm_backward_and_grad(psi_f, alpha, log_z, trans_f)
        return gamma * g_out, g_trans * g_out


if _HAS_NUMBA:
    @njit(cache=True)
    def _nb_hmm3_one(
        psi: np.ndarray,       # [T, S] float32, S = 4*N + 1 (4k=NV, 4k+1=ON, 4k+2=SUS, 4k+3=OFF, 4N=NV_end)
        T: int,
        S: int,
        trans: np.ndarray,     # [8] float32 row-normalized log-probs:
                               #   0: nv->nv, 1: nv->on, 2: on->sus, 3: on->off,
                               #   4: sus->sus, 5: sus->off, 6: off->next_on, 7: off->next_nv
        gamma_out: np.ndarray, # [T, S] float32 (written in-place)
        gt_out: np.ndarray,    # [8] float32 (written in-place)
    ) -> Tuple[float, float]:
        """Exact FP32 Forward-Backward for 3-State Boundary-Coupled HMM-CRF (isomorphic to Stage-2 Viterbi!).
        Returns (log_z, expected_vocal_frames).
        """
        t_nv_nv = float(trans[0])
        t_nv_on = float(trans[1])
        t_on_sus = float(trans[2])
        t_on_off = float(trans[3])
        t_sus_sus = float(trans[4])
        t_sus_off = float(trans[5])
        t_off_on = float(trans[6])
        t_off_nv = float(trans[7])
        neg = -1e9
        N = (S - 1) // 4

        alpha = np.full((T, S), neg, dtype=np.float32)
        alpha[0, 0] = psi[0, 0]  # NV_0
        if S > 1:
            alpha[0, 1] = psi[0, 1]  # ON_0

        for t in range(1, T):
            # NV states: 4*k (k = 0..N)
            for k in range(N + 1):
                s_nv = 4 * k
                v = float(alpha[t - 1, s_nv]) + t_nv_nv
                if k > 0:
                    # from OFF_{k-1} (4k - 1)
                    v = _nb_logaddexp2(v, float(alpha[t - 1, s_nv - 1]) + t_off_nv)
                p_cur = float(psi[t, s_nv])
                alpha[t, s_nv] = np.float32(neg if (p_cur <= _NEG_THRESH or v <= _NEG_THRESH) else (p_cur + v))

            for k in range(N):
                s_on = 4 * k + 1
                s_sus = 4 * k + 2
                s_off = 4 * k + 3

                # ON_k: from NV_k (no self-loop!) or legato from OFF_{k-1}
                v_on = float(alpha[t - 1, s_on - 1]) + t_nv_on
                if k > 0:
                    v_on = _nb_logaddexp2(v_on, float(alpha[t - 1, s_on - 2]) + t_off_on)
                p_on = float(psi[t, s_on])
                alpha[t, s_on] = np.float32(neg if (p_on <= _NEG_THRESH or v_on <= _NEG_THRESH) else (p_on + v_on))

                # SUS_k: from ON_k or self-loop SUS_k
                v_sus = _nb_logaddexp2(
                    float(alpha[t - 1, s_on]) + t_on_sus,
                    float(alpha[t - 1, s_sus]) + t_sus_sus,
                )
                p_sus = float(psi[t, s_sus])
                alpha[t, s_sus] = np.float32(neg if (p_sus <= _NEG_THRESH or v_sus <= _NEG_THRESH) else (p_sus + v_sus))

                # OFF_k: from ON_k (20ms fast) or SUS_k (no self-loop!)
                v_off = _nb_logaddexp2(
                    float(alpha[t - 1, s_on]) + t_on_off,
                    float(alpha[t - 1, s_sus]) + t_sus_off,
                )
                p_off = float(psi[t, s_off])
                alpha[t, s_off] = np.float32(neg if (p_off <= _NEG_THRESH or v_off <= _NEG_THRESH) else (p_off + v_off))

        if S >= 2:
            # Valid ending at t=T-1: OFF_{N-1} (S-2) or NV_end (S-1)
            log_z = _nb_logaddexp2(float(alpha[T - 1, S - 2]), float(alpha[T - 1, S - 1]))
        else:
            log_z = float(alpha[T - 1, 0])

        for i in range(8):
            gt_out[i] = 0.0
        if not math.isfinite(log_z) or log_z <= _NEG_THRESH:
            for t in range(T):
                for s in range(S):
                    gamma_out[t, s] = 0.0
            return log_z, 0.0

        beta_nxt = np.full(S, neg, dtype=np.float32)
        beta_cur = np.full(S, neg, dtype=np.float32)
        nxt = np.full(S, neg, dtype=np.float32)
        beta_nxt[S - 1] = 0.0
        if S >= 2:
            beta_nxt[S - 2] = 0.0

        exp_voc = 0.0
        for s in range(S):
            a_v = float(alpha[T - 1, s])
            b_v = float(beta_nxt[s])
            if a_v > _NEG_THRESH and b_v > _NEG_THRESH:
                d = a_v + b_v - log_z
                if d > 0.0:
                    d = 0.0
                elif d < -40.0:
                    d = -40.0
                g_val = math.exp(d)
                gamma_out[T - 1, s] = np.float32(g_val)
                if (s & 3) != 0:
                    exp_voc += g_val
            else:
                gamma_out[T - 1, s] = 0.0

        g0 = 0.0
        g1 = 0.0
        g2 = 0.0
        g3 = 0.0
        g4 = 0.0
        g5 = 0.0
        g6 = 0.0
        g7 = 0.0

        for t in range(T - 2, -1, -1):
            for s in range(S):
                bv = float(beta_nxt[s])
                pv = float(psi[t + 1, s])
                nxt[s] = np.float32(neg if (bv <= _NEG_THRESH or pv <= _NEG_THRESH) else (bv + pv))

            # Expected transition counts
            for k in range(N + 1):
                s_nv = 4 * k
                la = float(alpha[t, s_nv])
                if la > _NEG_THRESH:
                    lb = float(nxt[s_nv])
                    if lb > _NEG_THRESH:
                        d = la + lb + t_nv_nv - log_z
                        if d > -40.0:
                            g0 += math.exp(0.0 if d > 0.0 else d)
                    if k < N:
                        lb_on = float(nxt[s_nv + 1])
                        if lb_on > _NEG_THRESH:
                            d = la + lb_on + t_nv_on - log_z
                            if d > -40.0:
                                g1 += math.exp(0.0 if d > 0.0 else d)

            for k in range(N):
                s_on = 4 * k + 1
                s_sus = 4 * k + 2
                s_off = 4 * k + 3

                la_on = float(alpha[t, s_on])
                if la_on > _NEG_THRESH:
                    lb_s = float(nxt[s_sus])
                    if lb_s > _NEG_THRESH:
                        d = la_on + lb_s + t_on_sus - log_z
                        if d > -40.0:
                            g2 += math.exp(0.0 if d > 0.0 else d)
                    lb_o = float(nxt[s_off])
                    if lb_o > _NEG_THRESH:
                        d = la_on + lb_o + t_on_off - log_z
                        if d > -40.0:
                            g3 += math.exp(0.0 if d > 0.0 else d)

                la_sus = float(alpha[t, s_sus])
                if la_sus > _NEG_THRESH:
                    lb_s = float(nxt[s_sus])
                    if lb_s > _NEG_THRESH:
                        d = la_sus + lb_s + t_sus_sus - log_z
                        if d > -40.0:
                            g4 += math.exp(0.0 if d > 0.0 else d)
                    lb_o = float(nxt[s_off])
                    if lb_o > _NEG_THRESH:
                        d = la_sus + lb_o + t_sus_off - log_z
                        if d > -40.0:
                            g5 += math.exp(0.0 if d > 0.0 else d)

                la_off = float(alpha[t, s_off])
                if la_off > _NEG_THRESH:
                    if k + 1 < N:
                        lb_non = float(nxt[s_off + 2])
                        if lb_non > _NEG_THRESH:
                            d = la_off + lb_non + t_off_on - log_z
                            if d > -40.0:
                                g6 += math.exp(0.0 if d > 0.0 else d)
                    lb_nnv = float(nxt[s_off + 1])
                    if lb_nnv > _NEG_THRESH:
                        d = la_off + lb_nnv + t_off_nv - log_z
                        if d > -40.0:
                            g7 += math.exp(0.0 if d > 0.0 else d)

            # Backward beta_cur
            for k in range(N + 1):
                s_nv = 4 * k
                v = float(nxt[s_nv]) + t_nv_nv
                if k < N:
                    v = _nb_logaddexp2(v, float(nxt[s_nv + 1]) + t_nv_on)
                beta_cur[s_nv] = np.float32(v)

            for k in range(N):
                s_on = 4 * k + 1
                s_sus = 4 * k + 2
                s_off = 4 * k + 3

                beta_cur[s_on] = np.float32(
                    _nb_logaddexp2(float(nxt[s_sus]) + t_on_sus, float(nxt[s_off]) + t_on_off)
                )
                beta_cur[s_sus] = np.float32(
                    _nb_logaddexp2(float(nxt[s_sus]) + t_sus_sus, float(nxt[s_off]) + t_sus_off)
                )
                v_off = float(nxt[s_off + 1]) + t_off_nv
                if k + 1 < N:
                    v_off = _nb_logaddexp2(v_off, float(nxt[s_off + 2]) + t_off_on)
                beta_cur[s_off] = np.float32(v_off)

            for s in range(S):
                a_v = float(alpha[t, s])
                b_v = float(beta_cur[s])
                if a_v > _NEG_THRESH and b_v > _NEG_THRESH:
                    d = a_v + b_v - log_z
                    if d > 0.0:
                        d = 0.0
                    elif d < -40.0:
                        d = -40.0
                    g_val = math.exp(d)
                    gamma_out[t, s] = np.float32(g_val)
                    if (s & 3) != 0:
                        exp_voc += g_val
                else:
                    gamma_out[t, s] = 0.0

            for s in range(S):
                beta_nxt[s] = beta_cur[s]

        gt_out[0] = np.float32(g0)
        gt_out[1] = np.float32(g1)
        gt_out[2] = np.float32(g2)
        gt_out[3] = np.float32(g3)
        gt_out[4] = np.float32(g4)
        gt_out[5] = np.float32(g5)
        gt_out[6] = np.float32(g6)
        gt_out[7] = np.float32(g7)
        return log_z, exp_voc

    @njit(parallel=True, cache=True)
    def _nb_hmm3_batch(
        psi_pad: np.ndarray,  # [M, T_max, S_max]
        t_lens: np.ndarray,   # [M] int64
        s_lens: np.ndarray,   # [M] int64
        trans: np.ndarray,    # [8] float32
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        M = psi_pad.shape[0]
        T_max = psi_pad.shape[1]
        S_max = psi_pad.shape[2]
        log_zs = np.empty(M, dtype=np.float32)
        exp_vocs = np.empty(M, dtype=np.float32)
        gamma_pad = np.zeros((M, T_max, S_max), dtype=np.float32)
        gt_pad = np.zeros((M, 8), dtype=np.float32)
        for m in prange(M):
            Tm = int(t_lens[m])
            Sm = int(s_lens[m])
            if Tm >= 2 and Sm >= 5:
                lz, ev = _nb_hmm3_one(psi_pad[m, :Tm, :Sm], Tm, Sm, trans, gamma_pad[m, :Tm, :Sm], gt_pad[m])
                log_zs[m] = np.float32(lz)
                exp_vocs[m] = np.float32(ev)
            else:
                log_zs[m] = np.float32(-1e9)
                exp_vocs[m] = np.float32(0.0)
        return log_zs, gamma_pad, gt_pad, exp_vocs


class _Batched3StateHMMPartitionFn(torch.autograd.Function):
    """Parallel batched FP32 3-State Boundary-Coupled HMM-CRF logZ + exact analytical gradients."""

    @staticmethod
    def forward(
        ctx,
        psi_pad: torch.Tensor,  # [M, T_max, S_max]
        t_lens: torch.Tensor,   # [M] long
        s_lens: torch.Tensor,   # [M] long
        trans: torch.Tensor,    # [8] row-normalized log-probs
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = psi_pad.device
        with torch.no_grad():
            psi_f = psi_pad.float().contiguous()
            trans_f = trans.float().contiguous()
            tl_np = t_lens.detach().cpu().numpy().astype(np.int64)
            sl_np = s_lens.detach().cpu().numpy().astype(np.int64)
            lz_np, gamma_np, gt_np, ev_np = _nb_hmm3_batch(
                psi_f.detach().cpu().numpy(), tl_np, sl_np, trans_f.detach().cpu().numpy()
            )
            log_zs = torch.from_numpy(lz_np).to(device=device, non_blocking=True)
            gamma_pad = torch.from_numpy(gamma_np).to(device=device, non_blocking=True)
            g_trans_each = torch.from_numpy(gt_np).to(device=device, non_blocking=True)
            exp_vocs = torch.from_numpy(ev_np).to(device=device, non_blocking=True)
        ctx.save_for_backward(gamma_pad, g_trans_each)
        return log_zs, exp_vocs, gamma_pad.detach()

    @staticmethod
    def backward(ctx, grad_lz: torch.Tensor, grad_ev: torch.Tensor, grad_gam: torch.Tensor):
        gamma_pad, g_trans_each = ctx.saved_tensors
        g_out = grad_lz.float()  # [M]
        grad_psi = gamma_pad * g_out.view(-1, 1, 1)
        grad_trans = (g_trans_each * g_out.view(-1, 1)).sum(dim=0)
        return grad_psi, None, None, grad_trans


def _build_3state_crf_psi_pair(
    m_on: torch.Tensor,           # [T, N]
    m_sus: torch.Tensor,          # [T, N]
    m_off: torch.Tensor,          # [T, N]
    bnd_on_logit: torch.Tensor,   # [T]
    bnd_off_logit: torch.Tensor,  # [T]
    vocal_logit: torch.Tensor,    # [T]
    gt_on_frames: torch.Tensor,   # [Ns]
    gt_off_frames: torch.Tensor,  # [Ns]
    sung_unit_indices: List[int],
    crf3_params: dict,
    slack_frames: int = 2,
    has_offset_gt: bool = True,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, float, int]]:
    """Build strictly isomorphic 3-State (NV/ON/SUS/OFF) free & clamped emission tensors [T, 4*Ns+1].
    Returns (psi_free, psi_clamped, gt_total_voc_frames, Ns) or None if infeasible.
    """
    device = m_on.device
    T, N = m_on.shape
    if T < 6 or N < 1 or len(sung_unit_indices) < 1:
        return None

    idx_t = torch.tensor(sung_unit_indices, dtype=torch.long, device=device)
    valid_idx = (idx_t >= 0) & (idx_t < N)
    if valid_idx.sum().item() < 1:
        return None
    idx_t = idx_t[valid_idx]
    ons = gt_on_frames[valid_idx].float()
    offs = gt_off_frames[valid_idx].float()
    Ns = int(idx_t.shape[0])
    # Strictly need >= 2 frames per sung unit (ON + OFF)
    if 2 * Ns > T:
        return None

    S = 4 * Ns + 1
    beta_nv = crf3_params["beta_nv"].float()
    g_on = crf3_params["gamma_on"].float()
    g_off = crf3_params["gamma_off"].float()
    g_sus = crf3_params["gamma_sus"].float()

    log_pv = F.logsigmoid(vocal_logit.float()).clamp(min=-12.0)
    log_nv = F.logsigmoid(-vocal_logit.float()).clamp(min=-12.0) + beta_nv
    log_bon = F.logsigmoid(bnd_on_logit.float()).clamp(min=-10.0)
    log_boff = F.logsigmoid(bnd_off_logit.float()).clamp(min=-10.0)
    log_not_boff = F.logsigmoid(-bnd_off_logit.float()).clamp(min=-10.0)

    psi_free = torch.empty((T, S), device=device, dtype=torch.float32)
    psi_free[:, 0::4] = log_nv.unsqueeze(1).expand(T, Ns + 1)
    psi_free[:, 1::4] = m_on[:, idx_t].float() + (g_on * log_bon + log_pv).unsqueeze(1)
    psi_free[:, 2::4] = m_sus[:, idx_t].float() + (g_sus * log_not_boff + log_pv).unsqueeze(1)
    psi_free[:, 3::4] = m_off[:, idx_t].float() + (g_off * log_boff + log_pv).unsqueeze(1)

    with torch.no_grad():
        on_i = torch.floor(ons + 0.5).long().clamp(0, T - 2).tolist()
        off_i = torch.floor(offs + 0.5).long().clamp(1, T - 1).tolist()
        # Construct guaranteed-valid monotonic 3-state skeleton path (each unit >= 2 frames: ON then OFF)
        a_on = [0] * Ns
        a_off = [0] * Ns
        for k in range(Ns):
            min_on = 0 if k == 0 else a_off[k - 1] + 1
            max_on = T - 2 * (Ns - k)
            s_k = max(min_on, min(on_i[k], max_on))
            min_off = s_k + 1
            max_off = T - 1 - 2 * (Ns - 1 - k)
            e_k = max(min_off, min(off_i[k], max_off))
            a_on[k] = s_k
            a_off[k] = e_k

        gt_voc_frames = float(sum(max(2, a_off[k] - a_on[k] + 1) for k in range(Ns))) if has_offset_gt else -1.0

        allowed = torch.zeros((T, S), device=device, dtype=torch.bool)
        if a_on[0] > 0:
            allowed[: a_on[0], 0] = True
        for k in range(Ns):
            allowed[a_on[k], 4 * k + 1] = True
            if a_off[k] > a_on[k] + 1:
                allowed[a_on[k] + 1 : a_off[k], 4 * k + 2] = True
            allowed[a_off[k], 4 * k + 3] = True
            nxt_s = a_on[k + 1] if (k + 1 < Ns) else T
            if a_off[k] + 1 < nxt_s:
                allowed[a_off[k] + 1 : nxt_s, 4 * (k + 1)] = True

        # Expand tolerance corridor around GT boundaries (wider on offset if offset GT is unverified)
        sl_on = max(0, int(slack_frames))
        sl_off = sl_on if has_offset_gt else max(sl_on, 8)
        if sl_on > 0 or sl_off > 0:
            for k in range(Ns):
                on_lo = max(0, min(on_i[k], a_on[k]) - sl_on)
                on_hi = min(T, max(on_i[k], a_on[k]) + sl_on + 1)
                allowed[on_lo:on_hi, 4 * k + 1] = True

                off_lo = max(0, min(off_i[k], a_off[k]) - sl_off)
                off_hi = min(T, max(off_i[k], a_off[k]) + sl_off + 1)
                allowed[off_lo:off_hi, 4 * k + 3] = True

                sus_lo = max(0, on_lo + 1)
                sus_hi = min(T, off_hi)
                if sus_hi > sus_lo:
                    allowed[sus_lo:sus_hi, 4 * k + 2] = True

                prev_off = a_off[k - 1] if k > 0 else 0
                nv_lo = max(0, prev_off - sl_off)
                nv_hi = min(T, on_hi)
                if nv_hi > nv_lo:
                    allowed[nv_lo:nv_hi, 4 * k] = True
            last_lo = max(0, a_off[-1] - sl_off)
            allowed[last_lo:T, 4 * Ns] = True

    psi_clamped = torch.where(allowed, psi_free, torch.full_like(psi_free, NEG_INF))
    return psi_free, psi_clamped, gt_voc_frames, Ns


def batched_3state_crf_and_dur_loss(
    items: List[Tuple[torch.Tensor, torch.Tensor, float, int]],
    trans_lp: torch.Tensor,  # [8] row-normalized log-probs
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 Isomorphic 3-State Boundary-Coupled CRF NLL + 1st-Order Expected Duration Unbiasedness Loss."""
    if not items or not _HAS_NUMBA:
        z = trans_lp.sum() * 0.0
        return z, z
    device = items[0][0].device
    K = len(items)
    T_max = max(it[0].shape[0] for it in items)
    S_max = max(it[0].shape[1] for it in items)

    psi_pad = torch.zeros((2 * K, T_max, S_max), device=device, dtype=torch.float32)
    t_lens = torch.empty((2 * K,), dtype=torch.long)
    s_lens = torch.empty((2 * K,), dtype=torch.long)
    for k, (pf, pc, _, _) in enumerate(items):
        Tk, Sk = pf.shape
        psi_pad[2 * k, :Tk, :Sk] = pf
        psi_pad[2 * k + 1, :Tk, :Sk] = pc
        t_lens[2 * k] = Tk
        t_lens[2 * k + 1] = Tk
        s_lens[2 * k] = Sk
        s_lens[2 * k + 1] = Sk

    log_zs, exp_vocs, gamma_pad = _Batched3StateHMMPartitionFn.apply(psi_pad, t_lens, s_lens, trans_lp.float())
    zf = log_zs[0::2]
    zc = log_zs[1::2]
    ev_f = exp_vocs[0::2]
    t_f = t_lens[0::2].to(device=device, dtype=torch.float32)
    valid = torch.isfinite(zf) & torch.isfinite(zc) & (zf > _NEG_THRESH) & (zc > _NEG_THRESH)
    if not valid.any():
        z = psi_pad.sum() * 0.0
        return z, z

    nlls = (zf[valid] - zc[valid]).clamp(min=0.0) / t_f[valid]
    loss_crf3 = nlls.mean()

    # 1st-order Expected Duration Unbiasedness Regularizer (Q1.2):
    # Pushes beta_nv & m_sus up/down when free-graph expected vocal frames deviate from exact GT duration!
    dur_terms = []
    for k, (pf, _, gt_vf, ns) in enumerate(items):
        if (not bool(valid[k].item())) or gt_vf <= 0.0 or ns < 1:
            continue
        Tk, Sk = pf.shape
        err_per_unit = (float(ev_f[k].item()) - gt_vf) / float(ns)  # frames/unit (1 frame = 10ms)
        # Smooth-L1 derivative wrt expected duration, scaled gently
        g_dir = max(-1.0, min(1.0, err_per_unit / 2.0))
        if abs(g_dir) < 0.05:
            continue
        gam = gamma_pad[2 * k, :Tk, :Sk].detach()
        voc_mask = torch.ones((Sk,), device=device, dtype=torch.bool)
        voc_mask[0::4] = False
        voc_score = (pf[:, voc_mask] * gam[:, voc_mask]).sum() / float(Tk)
        nv_score = (pf[:, ~voc_mask] * gam[:, ~voc_mask]).sum() / float(Tk)
        # Minimize g_dir * (voc_score - nv_score):
        #   if predicted dur < GT (g_dir < 0) -> boosts voc_score & lowers nv_score (lowers beta_nv!)
        #   if predicted dur > GT (g_dir > 0) -> tightens voc_score & raises beta_nv!
        dur_terms.append(g_dir * (voc_score - nv_score))
    loss_dur = torch.stack(dur_terms).mean() if dur_terms else (psi_pad.sum() * 0.0)
    return loss_crf3, loss_dur


class _BatchedMonotonicHMMPartitionFn(torch.autograd.Function):
    """Parallel batched FP32 monotonic HMM logZ across all sequences in a minibatch using Numba prange."""

    @staticmethod
    def forward(
        ctx,
        psi_pad: torch.Tensor,   # [M, T_max, S_max]
        t_lens: torch.Tensor,    # [M] long (CPU or GPU)
        s_lens: torch.Tensor,    # [M] long (CPU or GPU)
        trans: torch.Tensor,     # [5]
    ) -> torch.Tensor:
        device = psi_pad.device
        with torch.no_grad():
            psi_f = psi_pad.float().contiguous()
            trans_f = trans.float().contiguous()
            tl_np = t_lens.detach().cpu().numpy().astype(np.int64)
            sl_np = s_lens.detach().cpu().numpy().astype(np.int64)
            if _HAS_NUMBA:
                lz_np, gamma_np, gt_np = _nb_hmm_batch(
                    psi_f.detach().cpu().numpy(), tl_np, sl_np, trans_f.detach().cpu().numpy()
                )
                log_zs = torch.from_numpy(lz_np).to(device=device, non_blocking=True)
                gamma_pad = torch.from_numpy(gamma_np).to(device=device, non_blocking=True)
                g_trans_each = torch.from_numpy(gt_np).to(device=device, non_blocking=True)
            else:
                M, T_max, S_max = psi_f.shape
                log_zs = torch.zeros(M, device=device, dtype=torch.float32)
                gamma_pad = torch.zeros_like(psi_f)
                g_trans_each = torch.zeros((M, 5), device=device, dtype=torch.float32)
                for m in range(M):
                    Tm, Sm = int(tl_np[m]), int(sl_np[m])
                    if Tm >= 1 and Sm >= 1:
                        a, lz = _hmm_forward_dp(psi_f[m, :Tm, :Sm], trans_f)
                        g, gt = _hmm_backward_and_grad(psi_f[m, :Tm, :Sm], a, lz, trans_f)
                        log_zs[m] = lz
                        gamma_pad[m, :Tm, :Sm] = g
                        g_trans_each[m] = gt
        ctx.save_for_backward(gamma_pad, g_trans_each)
        return log_zs

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gamma_pad, g_trans_each = ctx.saved_tensors
        g_out = grad_out.float()  # [M]
        grad_psi = gamma_pad * g_out.view(-1, 1, 1)
        grad_trans = (g_trans_each * g_out.view(-1, 1)).sum(dim=0)
        return grad_psi, None, None, grad_trans


def _build_hmm_crf_psi_pair(
    match_mat: torch.Tensor,
    vocal_logit: torch.Tensor,
    gt_on_frames: torch.Tensor,
    gt_off_frames: torch.Tensor,
    sung_unit_indices: List[int],
    slack_frames: int = 2,
    beta_nv: float = 0.25,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Build differentiable (psi_free [T, S], psi_clamped [T, S]) for one sequence."""
    device = match_mat.device
    T, N = match_mat.shape
    if T < 4 or N < 1 or len(sung_unit_indices) < 1:
        return None

    idx_t = torch.tensor(sung_unit_indices, dtype=torch.long, device=device)
    valid_idx = (idx_t >= 0) & (idx_t < N)
    if valid_idx.sum().item() < 1:
        return None
    idx_t = idx_t[valid_idx]
    ons = gt_on_frames[valid_idx].float()
    offs = gt_off_frames[valid_idx].float()
    Ns = int(idx_t.shape[0])
    if Ns > T - 1:
        return None

    S = 2 * Ns + 1
    m_sung = match_mat[:, idx_t].float()  # [T, Ns]
    log_pv = F.logsigmoid(vocal_logit.float()).clamp(min=-12.0)
    log_nv = F.logsigmoid(-vocal_logit.float()).clamp(min=-12.0) + beta_nv

    psi_free = torch.empty((T, S), device=device, dtype=torch.float32)
    psi_free[:, 0::2] = log_nv.unsqueeze(1).expand(T, Ns + 1)
    psi_free[:, 1::2] = m_sung + log_pv.unsqueeze(1)

    with torch.no_grad():
        on_i = torch.floor(ons + 0.5).long().clamp(0, T - 1).tolist()
        off_i = torch.floor(offs + 0.5).long().clamp(0, T - 1).tolist()
        a_on = [0] * Ns
        a_off = [0] * Ns
        for k in range(Ns):
            min_t = 0 if k == 0 else a_off[k - 1] + 1
            max_t = T - (Ns - k)
            s_k = max(min_t, min(on_i[k], max_t))
            e_k = max(s_k, min(off_i[k], max_t))
            a_on[k] = s_k
            a_off[k] = e_k

        allowed = torch.zeros((T, S), device=device, dtype=torch.bool)
        if a_on[0] > 0:
            allowed[: a_on[0], 0] = True
        for k in range(Ns):
            allowed[a_on[k] : a_off[k] + 1, 2 * k + 1] = True
            nxt_start = a_on[k + 1] if (k + 1 < Ns) else T
            if a_off[k] + 1 < nxt_start:
                allowed[a_off[k] + 1 : nxt_start, 2 * k + 2] = True

        sl = max(0, int(slack_frames))
        if sl > 0:
            for k in range(Ns):
                lo = max(0, min(on_i[k], a_on[k]) - sl)
                hi = min(T, max(off_i[k], a_off[k]) + sl + 1)
                allowed[lo:hi, 2 * k + 1] = True
                prev_off = off_i[k - 1] if k > 0 else 0
                nv_lo = max(0, prev_off - sl)
                nv_hi = min(T, on_i[k] + sl + 1)
                if nv_hi > nv_lo:
                    allowed[nv_lo:nv_hi, 2 * k] = True
            last_lo = max(0, off_i[-1] - sl)
            allowed[last_lo:T, 2 * Ns] = True

    psi_clamped = torch.where(allowed, psi_free, torch.full_like(psi_free, NEG_INF))
    return psi_free, psi_clamped


def batched_monotonic_hmm_crf_loss(
    psi_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
    trans: torch.Tensor,
) -> torch.Tensor:
    """Compute mean FP32 Monotonic HMM-CRF NLL across a batch in ONE parallel Numba prange call."""
    if not psi_pairs:
        return trans.sum() * 0.0
    device = psi_pairs[0][0].device
    K = len(psi_pairs)
    T_max = max(p[0].shape[0] for p in psi_pairs)
    S_max = max(p[0].shape[1] for p in psi_pairs)

    psi_pad = torch.zeros((2 * K, T_max, S_max), device=device, dtype=torch.float32)
    t_lens = torch.empty((2 * K,), dtype=torch.long)
    s_lens = torch.empty((2 * K,), dtype=torch.long)
    for k, (pf, pc) in enumerate(psi_pairs):
        Tk, Sk = pf.shape
        psi_pad[2 * k, :Tk, :Sk] = pf
        psi_pad[2 * k + 1, :Tk, :Sk] = pc
        t_lens[2 * k] = Tk
        t_lens[2 * k + 1] = Tk
        s_lens[2 * k] = Sk
        s_lens[2 * k + 1] = Sk

    trans_clamped = trans.float().clamp(min=-5.0, max=2.0)
    log_zs = _BatchedMonotonicHMMPartitionFn.apply(psi_pad, t_lens, s_lens, trans_clamped)
    zf = log_zs[0::2]
    zc = log_zs[1::2]
    t_f = t_lens[0::2].to(device=device, dtype=torch.float32)
    valid = torch.isfinite(zf) & torch.isfinite(zc) & (zf > _NEG_THRESH) & (zc > _NEG_THRESH)
    if not valid.any():
        return psi_pad.sum() * 0.0
    nlls = (zf[valid] - zc[valid]).clamp(min=0.0) / t_f[valid]
    return nlls.mean()


def monotonic_hmm_crf_loss(
    match_mat: torch.Tensor,          # [T, N] unit matching scores
    vocal_logit: torch.Tensor,        # [T] vocal presence logits
    gt_on_frames: torch.Tensor,       # [N_sung] float frame indices in [0, T)
    gt_off_frames: torch.Tensor,      # [N_sung] float frame indices in [0, T)
    sung_unit_indices: List[int],     # indices into [0..N-1] that are actually sung
    trans: torch.Tensor,              # [5] transition scores
    slack_frames: int = 2,            # corridor slack around GT spans
    beta_nv: float = 0.25,
) -> torch.Tensor:
    """Strict FP32 Monotonic HMM-CRF sequence NLL loss: (logZ_free - logZ_clamped) / T."""
    pair = _build_hmm_crf_psi_pair(
        match_mat, vocal_logit, gt_on_frames, gt_off_frames, sung_unit_indices, slack_frames, beta_nv
    )
    if pair is None:
        return match_mat.sum() * 0.0
    psi_free, psi_clamped = pair
    T = psi_free.shape[0]
    trans_clamped = trans.float().clamp(min=-5.0, max=2.0)

    log_z_free = _MonotonicHMMPartitionFn.apply(psi_free, trans_clamped)
    log_z_clamped = _MonotonicHMMPartitionFn.apply(psi_clamped, trans_clamped)

    if not (torch.isfinite(log_z_free) and torch.isfinite(log_z_clamped)):
        return match_mat.sum() * 0.0
    return (log_z_free - log_z_clamped).clamp(min=0.0) / float(T)


class HyperSyncLoss(nn.Module):
    """Unified FP32 loss suite for HyperSync-420M (v2 & v3 with FP32 HMM-CRF + Multi-Level C2M + IPA)."""

    def __init__(
        self,
        w_3state: float = 1.0,
        w_bnd: float = 2.0,
        w_subframe: float = 1.0,
        w_vocal: float = 1.0,
        w_margin: float = 0.5,
        w_distill: float = 1.0,
        w_ctc: float = 0.15,
        w_crf_80: float = 0.6,
        w_crf_fine: float = 0.8,
        w_dur: float = 0.15,
        w_ipa: float = 0.15,
        eta_vg: float = 1.0,
        anti_lazy_margin: float = 1.5,
    ):
        super().__init__()
        self.w_3state = w_3state
        self.w_bnd = w_bnd
        self.w_subframe = w_subframe
        self.w_vocal = w_vocal
        self.w_margin = w_margin
        self.w_distill = w_distill
        self.w_ctc = w_ctc
        self.w_crf_80 = w_crf_80
        self.w_crf_fine = w_crf_fine
        self.w_dur = w_dur
        self.w_ipa = w_ipa
        self.eta_vg = eta_vg
        self.anti_lazy_margin = anti_lazy_margin

    def forward(
        self,
        outputs: dict,
        batch: dict,
        clean_teacher_h: Optional[torch.Tensor] = None,
        ideal_soft_mask: Optional[torch.Tensor] = None,
        clean_teacher_front: Optional[torch.Tensor] = None,
        clean_teacher_aut80: Optional[torch.Tensor] = None,
    ) -> dict:
        """All loss math runs strictly in FP32."""
        with torch.amp.autocast("cuda", enabled=False):
            m_on = outputs["m_on"].float()           # [B, T, N]
            m_sus = outputs["m_sus"].float()         # [B, T, N]
            m_off = outputs["m_off"].float()         # [B, T, N]
            bnd_on_logit = outputs["bnd_on_logit"].float()   # [B, T]
            bnd_off_logit = outputs["bnd_off_logit"].float() # [B, T]
            delta_on = outputs["delta_on"].float()           # [B, T]
            delta_off = outputs["delta_off"].float()         # [B, T]
            vocal_logit = outputs["vocal_logit"].float()     # [B, T]
            vg_score = outputs["vg_score"].float()           # [B, T]
            frame_mask = outputs["frame_mask"]               # [B, T] bool

            B, T, N = m_on.shape
            device = m_on.device
            is_exact = batch["is_exact"]  # [B] bool
            # Optional anti-poisoning masks for self-distilled commercial songs:
            #   has_offset_gt: [B] bool (False if BS-RoFormer gate-chopping suspected -> never corrupt offset!)
            #   distill_only:  [B] bool (True for Tier-Reject real songs -> ONLY Clean-to-Mix feature distillation!)
            has_offset_gt = batch.get("has_offset_gt")
            if has_offset_gt is None:
                has_offset_gt = is_exact
            distill_only = batch.get("distill_only")
            if distill_only is None:
                distill_only = torch.zeros((B,), dtype=torch.bool, device=device)

            # 1. Three-state exact frame supervision + weak bounded shift-invariant loss
            loss_3state = torch.tensor(0.0, device=device)
            loss_margin = torch.tensor(0.0, device=device)
            exact_cnt = 0
            weak_cnt = 0

            frame_unit_id = batch.get("frame_unit_id")       # [B, T]
            frame_substate = batch.get("frame_substate")     # [B, T]
            unit_mask = batch["unit_mask"]                   # [B, N] bool

            for b in range(B):
                if bool(distill_only[b].item()):
                    continue
                t_valid = int(frame_mask[b].sum().item())
                n_valid = int(unit_mask[b].sum().item())
                if t_valid == 0 or n_valid == 0:
                    continue

                if bool(is_exact[b].item()) and frame_unit_id is not None:
                    exact_cnt += 1
                    uid = frame_unit_id[b, :t_valid]        # [t_valid]
                    sub = frame_substate[b, :t_valid]       # [t_valid]
                    off_ok = bool(has_offset_gt[b].item())
                    state_specs = ((1, m_on), (2, m_sus), (3, m_off)) if off_ok else ((1, m_on), (2, m_sus))
                    for state_code, mat in state_specs:
                        sel = (sub == state_code) & (uid >= 0) & (uid < n_valid)
                        if sel.any():
                            logits_sel = torch.cat(
                                [mat[b, :t_valid, :n_valid][sel], (vg_score[b, :t_valid][sel] - self.eta_vg).unsqueeze(-1)],
                                dim=-1,
                            )  # [K, n_valid + 1]
                            targets_sel = uid[sel]
                            loss_3state = loss_3state + F.cross_entropy(logits_sel, targets_sel, label_smoothing=0.05)

                            # Anti-laziness Margin Loss: enforce M_{t,i} >= (s_vg - eta_vg) + margin
                            true_scores = mat[b, :t_valid, :n_valid][sel].gather(1, targets_sel.unsqueeze(1)).squeeze(1)
                            vg_thresh = vg_score[b, :t_valid][sel] - self.eta_vg
                            loss_margin = loss_margin + F.relu(self.anti_lazy_margin + vg_thresh - true_scores).mean()

                    # If audio has unannotated ad-lib/hum frames (sub == 4), train VG slot to win
                    sel_vg = sub == 4
                    if sel_vg.any():
                        logits_vg = torch.cat(
                            [m_sus[b, :t_valid, :n_valid][sel_vg], (vg_score[b, :t_valid][sel_vg] - self.eta_vg).unsqueeze(-1)],
                            dim=-1,
                        )
                        tgt_vg = torch.full((logits_vg.shape[0],), n_valid, dtype=torch.long, device=device)
                        loss_3state = loss_3state + F.cross_entropy(logits_vg, tgt_vg)
                else:
                    weak_cnt += 1
                    loss_3state = loss_3state + bounded_shift_invariant_weak_loss(
                        m_on=m_on[b, :t_valid, :n_valid],
                        m_sus=m_sus[b, :t_valid, :n_valid],
                        vocal_logit=vocal_logit[b, :t_valid],
                        weak_on_frames=batch["gt_on_frames"][b],
                        weak_off_frames=batch["gt_off_frames"][b],
                        line_spans=batch["line_unit_spans"][b],
                        sung_unit_indices=(
                            batch["sung_unit_indices"][b]
                            if batch.get("sung_unit_indices") is not None
                            else None
                        ),
                    )

            denom = max(exact_cnt * 3 + weak_cnt, 1)
            loss_3state = loss_3state / float(denom)
            if exact_cnt > 0:
                loss_margin = loss_margin / float(exact_cnt * 3)

            # 1b. v3/v4 Dual-Scale Strict FP32 Differentiable Monotonic HMM-CRF Sequence Loss
            loss_crf_80 = torch.tensor(0.0, device=device)
            loss_crf_fine = torch.tensor(0.0, device=device)
            loss_dur = torch.tensor(0.0, device=device)
            crf_trans = outputs.get("crf_trans")
            if crf_trans is None:
                crf_trans = torch.tensor([-0.5, -0.5, -0.2, 0.0, 0.0], device=device, dtype=torch.float32)
            crf3_params = outputs.get("crf3_params")

            sung_indices_batch = batch.get("sung_unit_indices")
            if (self.w_crf_80 > 0.0 or self.w_crf_fine > 0.0) and sung_indices_batch is not None:
                pairs_80: List[Tuple[torch.Tensor, torch.Tensor]] = []
                pairs_fine: List[Tuple[torch.Tensor, torch.Tensor]] = []
                items_3st: List[Tuple[torch.Tensor, torch.Tensor, float, int]] = []
                has_m80 = ("m_80ms" in outputs) and ("aut_lens" in outputs)
                for b in range(B):
                    if bool(distill_only[b].item()):
                        continue
                    t_valid = int(frame_mask[b].sum().item())
                    n_valid = int(unit_mask[b].sum().item())
                    s_idxs = sung_indices_batch[b]
                    if t_valid < 10 or n_valid < 1 or len(s_idxs) < 1:
                        continue
                    g_on = batch["gt_on_frames"][b]
                    g_off = batch["gt_off_frames"][b]
                    if g_on.numel() != len(s_idxs):
                        continue
                    exact_b = bool(is_exact[b].item())
                    off_ok_b = bool(has_offset_gt[b].item())

                    # (i) 80ms Global Full-Song Exact CRF (trains Global RoPE + RPB + Cross-Attention!)
                    if self.w_crf_80 > 0.0 and has_m80:
                        aL = int(outputs["aut_lens"][b].item())
                        if aL >= 4:
                            ratio = float(aL) / float(max(t_valid, 1))
                            m80_b = outputs["m_80ms"][b, :aL, :n_valid]
                            v80_b = outputs["vocal_80_logit"][b, :aL]
                            sl_80 = 1 if exact_b else 2
                            pr80 = _build_hmm_crf_psi_pair(
                                match_mat=m80_b,
                                vocal_logit=v80_b,
                                gt_on_frames=g_on * ratio,
                                gt_off_frames=g_off * ratio,
                                sung_unit_indices=s_idxs,
                                slack_frames=sl_80,
                            )
                            if pr80 is not None:
                                pairs_80.append(pr80)

                    # (ii) v4 Isomorphic 3-State Boundary-Coupled CRF (10ms full on Stage A; random 24s 10ms window + 20ms fallback on long Stage B)
                    if self.w_crf_fine > 0.0 and crf3_params is not None and _HAS_NUMBA:
                        sl_3 = 2 if exact_b else 6
                        if t_valid <= 3000:
                            it3 = _build_3state_crf_psi_pair(
                                m_on=m_on[b, :t_valid, :n_valid],
                                m_sus=m_sus[b, :t_valid, :n_valid],
                                m_off=m_off[b, :t_valid, :n_valid],
                                bnd_on_logit=bnd_on_logit[b, :t_valid],
                                bnd_off_logit=bnd_off_logit[b, :t_valid],
                                vocal_logit=vocal_logit[b, :t_valid],
                                gt_on_frames=g_on,
                                gt_off_frames=g_off,
                                sung_unit_indices=s_idxs,
                                crf3_params=crf3_params,
                                slack_frames=sl_3,
                                has_offset_gt=off_ok_b,
                            )
                            if it3 is not None:
                                items_3st.append(it3)
                        else:
                            # Long song (>30s): sample 2 high-res 10ms 24s sub-windows containing sung units for exact 10ms 3-State calibration!
                            win_len = 2400
                            g_on_cpu = g_on.detach().cpu().tolist()
                            g_off_cpu = g_off.detach().cpu().tolist()
                            for w_idx in range(2):
                                # Pick anchor around 1st half / 2nd half sung region
                                mid_u = (len(s_idxs) * (2 * w_idx + 1)) // 4
                                center_f = int(g_on_cpu[min(mid_u, len(s_idxs) - 1)])
                                w_lo = max(0, min(t_valid - win_len, center_f - win_len // 2))
                                w_hi = min(t_valid, w_lo + win_len)
                                sub_s, sub_on, sub_off = [], [], []
                                for ui_k, on_f, off_f in zip(s_idxs, g_on_cpu, g_off_cpu):
                                    if on_f >= w_lo + 4 and off_f <= w_hi - 4:
                                        sub_s.append(ui_k)
                                        sub_on.append(on_f - w_lo)
                                        sub_off.append(off_f - w_lo)
                                if len(sub_s) >= 2:
                                    it3 = _build_3state_crf_psi_pair(
                                        m_on=m_on[b, w_lo:w_hi, :n_valid],
                                        m_sus=m_sus[b, w_lo:w_hi, :n_valid],
                                        m_off=m_off[b, w_lo:w_hi, :n_valid],
                                        bnd_on_logit=bnd_on_logit[b, w_lo:w_hi],
                                        bnd_off_logit=bnd_off_logit[b, w_lo:w_hi],
                                        vocal_logit=vocal_logit[b, w_lo:w_hi],
                                        gt_on_frames=torch.tensor(sub_on, device=device, dtype=torch.float32),
                                        gt_off_frames=torch.tensor(sub_off, device=device, dtype=torch.float32),
                                        sung_unit_indices=sub_s,
                                        crf3_params=crf3_params,
                                        slack_frames=sl_3,
                                        has_offset_gt=off_ok_b,
                                    )
                                    if it3 is not None:
                                        items_3st.append(it3)
                            # Also run 40ms full-song 2-state CRF across entire 150-240s span to prevent global drift
                            stride = max(4, int(math.ceil(t_valid / 2400.0)))
                            t_trim = (t_valid // stride) * stride
                            if t_trim >= stride * 4:
                                t_f = t_trim // stride
                                m_comb = (0.25 * m_on[b, :t_trim, :n_valid] + 0.50 * m_sus[b, :t_trim, :n_valid] + 0.25 * m_off[b, :t_trim, :n_valid])
                                m_pool = m_comb.view(t_f, stride, n_valid).mean(dim=1)
                                v_pool = vocal_logit[b, :t_trim].view(t_f, stride).mean(dim=1)
                                prf = _build_hmm_crf_psi_pair(
                                    match_mat=m_pool, vocal_logit=v_pool,
                                    gt_on_frames=g_on / float(stride), gt_off_frames=g_off / float(stride),
                                    sung_unit_indices=s_idxs, slack_frames=max(1, int(round((2 if exact_b else 6) / stride))),
                                )
                                if prf is not None:
                                    pairs_fine.append(prf)
                    elif self.w_crf_fine > 0.0:
                        # Legacy v3 Fine-Scale (20ms..40ms adaptive so T_f <= 2,400) 2-State FP32 HMM-CRF
                        stride = max(2, int(math.ceil(t_valid / 2400.0)))
                        t_trim = (t_valid // stride) * stride
                        if t_trim >= stride * 4:
                            t_f = t_trim // stride
                            m_comb = (
                                0.25 * m_on[b, :t_trim, :n_valid]
                                + 0.50 * m_sus[b, :t_trim, :n_valid]
                                + 0.25 * m_off[b, :t_trim, :n_valid]
                            )
                            m_pool = m_comb.view(t_f, stride, n_valid).mean(dim=1)
                            v_pool = vocal_logit[b, :t_trim].view(t_f, stride).mean(dim=1)
                            sl_f = max(1, int(round((2 if exact_b else 6) / stride)))
                            prf = _build_hmm_crf_psi_pair(
                                match_mat=m_pool,
                                vocal_logit=v_pool,
                                gt_on_frames=g_on / float(stride),
                                gt_off_frames=g_off / float(stride),
                                sung_unit_indices=s_idxs,
                                slack_frames=sl_f,
                            )
                            if prf is not None:
                                pairs_fine.append(prf)

                if pairs_80:
                    loss_crf_80 = batched_monotonic_hmm_crf_loss(pairs_80, crf_trans)
                if items_3st and crf3_params is not None:
                    l_crf3, loss_dur = batched_3state_crf_and_dur_loss(items_3st, crf3_params["trans_lp"])
                    loss_crf_fine = loss_crf_fine + l_crf3
                if pairs_fine:
                    l_pf = batched_monotonic_hmm_crf_loss(pairs_fine, crf_trans)
                    loss_crf_fine = loss_crf_fine + (0.35 * l_pf if items_3st else l_pf)

            # 2. Boundary Focal + 1D Binary EMD (STRICTLY exact/Tier-Gold onset & verified non-chopped offset ONLY!)
            active_exact_on = is_exact & (~distill_only)
            active_exact_off = is_exact & has_offset_gt & (~distill_only)
            exact_on_mask = frame_mask & active_exact_on.unsqueeze(1)
            exact_off_mask = frame_mask & active_exact_off.unsqueeze(1)
            loss_bnd = bnd_on_logit.sum() * 0.0
            bnd_terms = 0
            if exact_on_mask.any():
                l_foc_on = binary_focal_loss_with_logits(bnd_on_logit, batch["bnd_on_target"], mask=exact_on_mask)
                l_emd_on = local_1d_binary_emd_loss(bnd_on_logit, batch["gt_on_frames"], active_exact_on)
                loss_bnd = loss_bnd + 0.5 * (l_foc_on + l_emd_on)
                bnd_terms += 1
            if exact_off_mask.any():
                l_foc_off = binary_focal_loss_with_logits(bnd_off_logit, batch["bnd_off_target"], mask=exact_off_mask)
                l_emd_off = local_1d_binary_emd_loss(bnd_off_logit, batch["gt_off_frames"], active_exact_off)
                loss_bnd = loss_bnd + 0.5 * (l_foc_off + l_emd_off)
                bnd_terms += 1
            if bnd_terms > 1:
                loss_bnd = loss_bnd * 0.5

            # 3. Sub-frame regression loss [-0.5, +0.5] frames (exact/Tier-Gold ONLY; respects has_offset_gt!)
            loss_sub = torch.tensor(0.0, device=device)
            sub_cnt = 0
            for b in range(B):
                if not bool(active_exact_on[b].item()):
                    continue
                pairs = [(batch["gt_on_frames"][b], delta_on[b])]
                if bool(active_exact_off[b].item()):
                    pairs.append((batch["gt_off_frames"][b], delta_off[b]))
                for tau_list, pred_delta in pairs:
                    if tau_list.numel() == 0:
                        continue
                    idx_int = torch.floor(tau_list + 0.5).long().clamp(0, T - 1)
                    target_res = (tau_list.float() - idx_int.float()).clamp(-0.5, 0.5)
                    loss_sub = loss_sub + F.smooth_l1_loss(pred_delta[idx_int], target_res, beta=0.1)
                    sub_cnt += 1
            if sub_cnt > 0:
                loss_sub = loss_sub / float(sub_cnt)

            # 4. Vocal presence loss (guides calibrated NV garbage state!)
            vocal_target = batch["vocal_target"].float()  # [B, T] in [0, 1]
            voc_mask = frame_mask & (~distill_only).unsqueeze(1)
            if voc_mask.any():
                loss_vocal = binary_focal_loss_with_logits(vocal_logit, vocal_target, mask=voc_mask, gamma=1.5, pos_weight=1.5)
            else:
                loss_vocal = vocal_logit.sum() * 0.0

            # Also supervise 80ms vocal presence logit if v3 enabled
            if "vocal_80_logit" in outputs and "aut_mask" in outputs and voc_mask.any():
                v80_logits = outputs["vocal_80_logit"].float()
                a_mask = outputs["aut_mask"]
                v80_tgt = torch.zeros_like(v80_logits)
                for b in range(B):
                    tL = int(frame_mask[b].sum().item())
                    aL = int(a_mask[b].sum().item())
                    if tL > 0 and aL > 0:
                        seg = F.interpolate(vocal_target[b : b + 1, :tL].unsqueeze(1), size=aL, mode="linear", align_corners=False)
                        v80_tgt[b, :aL] = seg.squeeze(0).squeeze(0)
                a_voc_mask = a_mask & (~distill_only).unsqueeze(1)
                if a_voc_mask.any():
                    loss_vocal = loss_vocal + 0.5 * binary_focal_loss_with_logits(
                        v80_logits, v80_tgt, mask=a_voc_mask, gamma=1.5, pos_weight=1.5
                    )

            # 5. Multi-level Clean-to-Mix distillation loss (soft mask L1 + frontend L1 + fused Cos + AuT-80ms Cos)
            loss_distill = torch.tensor(0.0, device=device)
            if ideal_soft_mask is not None:
                m_f = frame_mask.unsqueeze(-1).float()
                l_mask = (torch.abs(outputs["soft_mask"].float() - ideal_soft_mask.float()) * m_f).sum() / (
                    m_f.sum() * outputs["soft_mask"].shape[-1] + 1e-6
                )
                loss_distill = loss_distill + l_mask
            if clean_teacher_h is not None:
                h_mix = outputs["h_fused_raw"].float()
                h_cln = clean_teacher_h.detach().float()
                cos_sim = F.cosine_similarity(h_mix, h_cln, dim=-1)
                l_cos = ((1.0 - cos_sim) * frame_mask.float()).sum() / frame_mask.float().sum().clamp(min=1.0)
                loss_distill = loss_distill + l_cos
            if clean_teacher_front is not None and "front_feat_t" in outputs:
                f_mix = F.layer_norm(outputs["front_feat_t"].float(), (outputs["front_feat_t"].shape[-1],))
                f_cln = F.layer_norm(clean_teacher_front.detach().float(), (clean_teacher_front.shape[-1],))
                m_f = frame_mask.unsqueeze(-1).float()
                l_front = (torch.abs(f_mix - f_cln) * m_f).sum() / (m_f.sum() * f_mix.shape[-1] + 1e-6)
                loss_distill = loss_distill + 0.5 * l_front
            if clean_teacher_aut80 is not None and "h_aut_80ms" in outputs and "aut_lens" in outputs:
                a_mix = outputs["h_aut_80ms"].float()
                a_cln = clean_teacher_aut80.detach().float()
                Ta_min = min(a_mix.shape[1], a_cln.shape[1])
                a_mask = torch.arange(Ta_min, device=device).unsqueeze(0) < outputs["aut_lens"].unsqueeze(1)
                cos_a = F.cosine_similarity(a_mix[:, :Ta_min], a_cln[:, :Ta_min], dim=-1)
                l_aut = ((1.0 - cos_a) * a_mask.float()).sum() / a_mask.float().sum().clamp(min=1.0)
                loss_distill = loss_distill + 0.75 * l_aut

            # 6. Optional auxiliary multilingual CTC loss
            loss_ctc = torch.tensor(0.0, device=device)
            if "ctc_logits" in outputs and batch.get("ctc_targets") is not None:
                log_probs = F.log_softmax(outputs["ctc_logits"].float(), dim=-1).transpose(0, 1)  # [T, B, V]
                loss_ctc = F.ctc_loss(
                    log_probs,
                    batch["ctc_targets"],
                    batch["audio_lens_10ms"],
                    batch["ctc_target_lens"],
                    blank=0,
                    zero_infinity=True,
                )

            # 7. Optional training-only multilingual Phoneme/IPA frame + text-unit auxiliary loss
            loss_ipa = torch.tensor(0.0, device=device)
            if "ipa_logits" in outputs and batch.get("frame_ipa_id") is not None:
                ipa_logits_f = outputs["ipa_logits"].float()
                ipa_tgt = batch["frame_ipa_id"]  # [B, T] long, -100 where unlabeled
                T_ipa = min(ipa_logits_f.shape[1], ipa_tgt.shape[1])
                ipa_logits_f = ipa_logits_f[:, :T_ipa]
                ipa_tgt = ipa_tgt[:, :T_ipa]
                if (ipa_tgt >= 0).any():
                    loss_ipa = F.cross_entropy(
                        ipa_logits_f.reshape(-1, ipa_logits_f.shape[-1]),
                        ipa_tgt.reshape(-1),
                        ignore_index=-100,
                    )
                    # Also distill primary phoneme per unit into Text Encoder hidden space (Q3.1)
                    if "text_ipa_logits" in outputs and frame_unit_id is not None:
                        t_ipa_logits = outputs["text_ipa_logits"].float()  # [B, N, V]
                        u_ipa_tgt = torch.full((B, N), -100, dtype=torch.long, device=device)
                        for b in range(B):
                            t_v = int(frame_mask[b].sum().item())
                            n_v = int(unit_mask[b].sum().item())
                            if t_v == 0 or n_v == 0:
                                continue
                            uid_b = frame_unit_id[b, :t_v]
                            ipa_b = ipa_tgt[b, :t_v]
                            valid_fi = (uid_b >= 0) & (uid_b < n_v) & (ipa_b > 0)
                            if valid_fi.any():
                                # Assign each sung unit the phoneme at its sustain/center frame
                                u_ids = uid_b[valid_fi]
                                i_ids = ipa_b[valid_fi]
                                u_ipa_tgt[b].scatter_(0, u_ids, i_ids)
                        if (u_ipa_tgt >= 0).any():
                            loss_ipa = loss_ipa + 0.65 * F.cross_entropy(
                                t_ipa_logits.reshape(-1, t_ipa_logits.shape[-1]),
                                u_ipa_tgt.reshape(-1),
                                ignore_index=-100,
                            )

            total = (
                self.w_3state * loss_3state
                + self.w_crf_80 * loss_crf_80
                + self.w_crf_fine * loss_crf_fine
                + self.w_dur * loss_dur
                + self.w_bnd * loss_bnd
                + self.w_subframe * loss_sub
                + self.w_vocal * loss_vocal
                + self.w_margin * loss_margin
                + self.w_distill * loss_distill
                + self.w_ctc * loss_ctc
                + self.w_ipa * loss_ipa
            )

            return {
                "loss": total,
                "l_3state": loss_3state.detach(),
                "l_crf80": loss_crf_80.detach(),
                "l_crff": loss_crf_fine.detach(),
                "l_dur": loss_dur.detach(),
                "l_bnd": loss_bnd.detach(),
                "l_sub": loss_sub.detach(),
                "l_vocal": loss_vocal.detach(),
                "l_margin": loss_margin.detach(),
                "l_distill": loss_distill.detach(),
                "l_ctc": loss_ctc.detach(),
                "l_ipa": loss_ipa.detach(),
            }
