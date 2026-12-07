"""Windowing INSIDE each sample.  A window never leaves its sample, and splits are decided per sample/source group
(data.py), so windows of one recording can never land in different splits.

window_ms -> frames: round(window_ms * fs / 1000).  At 50 Hz: 100 ms = 5 frames, 300 ms = 15, 1000 ms = 50.
window_ms = 0 means the whole active span of each sample cut/padded to `full_len` frames.
"""
from __future__ import annotations

import numpy as np

from . import FS, N_CHANNELS

STEP_MIN = 1


def frames_for(window_ms: float, fs: float = FS) -> int:
    return max(1, int(round(window_ms * fs / 1000.0)))


def regions(S, active_only: bool = True):
    """(r0, r1) frame range windows are taken from.  The active span if it is valid, else the whole sample."""
    n = len(S)
    L = S.lengths
    r0 = np.zeros(n, np.int64)
    r1 = L.astype(np.int64).copy()
    if active_only:
        a0 = S.active[:, 0].astype(np.int64)
        a1 = np.minimum(S.active[:, 1].astype(np.int64), L)
        ok = (a1 - a0) >= 2
        r0 = np.where(ok, np.maximum(a0, 0), 0)
        r1 = np.where(ok, a1, L)
    return r0, r1


def candidates(S, W: int, overlap: float = 0.5, max_per_sample: int | None = None, active_only: bool = True):
    """All window positions as (sample_index, start_frame) int32 arrays, ordered by sample then start.
    overlap in [0, 1): step = max(1, round(W * (1 - overlap))).  If max_per_sample is set, windows are thinned evenly."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    step = max(STEP_MIN, int(round(W * (1.0 - overlap))))
    r0, r1 = regions(S, active_only)
    L = S.lengths.astype(np.int64)
    span = r1 - r0
    nw = np.where(span >= W, (span - W) // step + 1, 1).astype(np.int64)
    keep = nw.copy()
    if max_per_sample:
        keep = np.minimum(nw, int(max_per_sample))
    total = int(keep.sum())
    sidx = np.repeat(np.arange(len(S), dtype=np.int64), keep)
    cum = np.concatenate([[0], np.cumsum(keep)])[:-1]
    j = np.arange(total, dtype=np.int64) - np.repeat(cum, keep)
    k = np.where(keep[sidx] < nw[sidx], (j * nw[sidx]) // np.maximum(keep[sidx], 1), j)
    start = np.where(span[sidx] >= W, r0[sidx] + k * step, np.maximum(0, np.minimum(r0[sidx], L[sidx] - W)))
    return sidx.astype(np.int32), start.astype(np.int32)


def gather(S, sidx, start, W: int) -> np.ndarray:
    """(B, W, 8) float32 windows; frames beyond the end of a (short) sample repeat its last frame."""
    sidx = np.asarray(sidx, np.int64)
    pos = np.asarray(start, np.int64)[:, None] + np.arange(W)[None, :]
    last = (S.lengths[sidx] - 1)[:, None]
    pos = np.minimum(pos, last)
    idx = S.offsets[sidx][:, None] + pos
    return S.data[idx].astype(np.float32)


def aggregate(sidx: np.ndarray, probs: np.ndarray, n_samples: int) -> np.ndarray:
    """Mean of window probabilities per sample -> (n_samples, K).  Samples without windows get a uniform vector."""
    K = probs.shape[1]
    out = np.zeros((n_samples, K), np.float64)
    np.add.at(out, sidx, probs)
    cnt = np.bincount(sidx, minlength=n_samples).astype(np.float64)
    out = out / np.maximum(cnt, 1)[:, None]
    out[cnt == 0] = 1.0 / K
    return out


def stability_latency(S, sidx, start, W: int, win_pred: np.ndarray, y_true: np.ndarray, fs: float = FS, active_only=True) -> dict:
    """Prediction stability and recognition latency from per-window predictions (windows ordered by sample, then time).

    flip_rate  : share of consecutive window pairs in a sample whose predicted class differs (lower = more stable)
    window_acc : accuracy over single windows
    latency_ms : time from the start of the active span to the END of the first window after which every later window
                 of the sample is correct (median over samples that end correct); samples that never settle on the
                 right class are counted in `never_correct`.  This is the data-side latency of the decision (window
                 length included), not compute time.
    """
    sidx = np.asarray(sidx, np.int64)
    n = len(S)
    same = sidx[1:] == sidx[:-1]
    flips = (win_pred[1:] != win_pred[:-1])[same]
    correct = win_pred == np.asarray(y_true)[sidx]
    # last wrong window per sample
    pos = np.arange(len(sidx))
    last_wrong = np.full(n, -1, np.int64)
    wr = ~correct
    np.maximum.at(last_wrong, sidx[wr], pos[wr])
    first = np.full(n, len(sidx), np.int64)
    np.minimum.at(first, sidx, pos)
    cnt = np.bincount(sidx, minlength=n)
    last = first + cnt - 1
    r0, _ = regions(S, active_only)
    has = cnt > 0
    settled = has & (last_wrong < last)
    k0 = np.where(last_wrong >= first, last_wrong + 1, first)  # first window of the final correct run
    k0 = np.clip(k0, 0, max(len(sidx) - 1, 0))
    lat = np.full(n, np.nan)
    if len(sidx):
        lat = np.where(settled, (start[k0].astype(np.float64) + W - r0) / fs * 1000.0, np.nan)
    return {
        "flip_rate": float(flips.mean()) if len(flips) else float("nan"),
        "window_acc": float(correct.mean()) if len(correct) else float("nan"),
        "latency_ms_median": float(np.nanmedian(lat)) if np.isfinite(lat).any() else float("nan"),
        "never_correct": float((has & ~settled).sum() / max(has.sum(), 1)),
        "n_windows": int(len(sidx)),
        "windows_per_sample": float(len(sidx) / max(n, 1)),
        "window_frames": int(W),
        "window_ms": W / fs * 1000.0,
    }
