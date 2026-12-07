"""Smoothing OVER THE MODEL OUTPUT (own small implementation, independent of any project code).

A model gives class probabilities for one window.  A sample is a time sequence of such windows (20-600 frames at 50 Hz), so the
decision can be smoothed over time:

  raw            argmax of each window's probabilities (no smoothing)
  vote<N>        causal average of the probabilities of the last N windows (N = 3, 5, 9), then argmax
  hmm_forward    sticky HMM, ONLINE (causal) forward filter: only past windows are used (usable live)
  hmm_viterbi    sticky HMM, OFFLINE Viterbi path over the whole sequence (uses future windows; an upper bound for post-processing)

The sticky HMM has a transition matrix with a high self-transition probability `stay` (default 0.9) and the rest spread
evenly (or your own `trans` matrix); emissions are the window probabilities (floored at `floor` so a confident wrong window
cannot give -inf).  Windows whose top probability is below `conf_threshold` are treated as uninformative (uniform emission),
so they neither start nor block a switch.  A real change of gesture still wins once enough consecutive windows support it:
the cost of leaving a state is log((1-stay)/(K-1)) - log(stay), paid once, against the evidence of the new windows.

Metrics per method (test sets 1/2/3): window-sequence accuracy and macro-F1 (decoded window labels against the sample label),
stability = prediction changes per second, recognition latency = windows (and ms) until the first correct decoded answer,
REST false-trigger rate = share of windows of true-REST samples that are decoded as a gesture.
"""
from __future__ import annotations

import numpy as np

from . import FS, N_CLASSES, REST_INDEX, metrics

DEFAULT = dict(vote_n=[3, 5, 9], stay=0.9, floor=1e-3, conf_threshold=0.0, headline_vote=5, headline_hmm="forward", max_samples=20000)


def config_from_spec(spec: dict | None) -> dict:
    spec = spec or {}
    c = dict(DEFAULT)
    for k, sk in (("stay", "hmm_stay"), ("floor", "hmm_floor"), ("conf_threshold", "hmm_conf"), ("vote_n", "vote_n"),
                  ("max_samples", "smooth_max_samples")):
        if spec.get(sk) is not None:
            c[k] = spec[sk]
    if spec.get("hmm_trans") is not None:
        c["trans"] = spec["hmm_trans"]
    return c


def transition_matrix(k: int, stay: float = 0.9, trans=None) -> np.ndarray:
    if trans is not None:
        T = np.asarray(trans, float)
        if T.shape != (k, k):
            raise ValueError(f"hmm_trans must be {k}x{k}")
        return T / T.sum(1, keepdims=True)
    if not 0 < stay < 1:
        raise ValueError("stay must be in (0, 1)")
    T = np.full((k, k), (1 - stay) / (k - 1))
    np.fill_diagonal(T, stay)
    return T


def _emission(p: np.ndarray, floor: float, conf_threshold: float) -> np.ndarray:
    e = np.clip(p, floor, 1.0)
    if conf_threshold > 0:
        weak = p.max(-1) < conf_threshold
        e = np.where(weak[..., None], 1.0 / p.shape[-1], e)
    return e / e.sum(-1, keepdims=True)


def viterbi(p: np.ndarray, stay=0.9, floor=1e-3, conf_threshold=0.0, trans=None, prior=None) -> np.ndarray:
    """p (T, K) window probabilities -> most likely state path (T,) ints."""
    T_, K = p.shape
    if T_ == 0:
        return np.zeros(0, int)
    e = np.log(_emission(p, floor, conf_threshold))
    lt = np.log(transition_matrix(K, stay, trans))
    d = e[0] + np.log(np.full(K, 1.0 / K) if prior is None else prior)
    back = np.zeros((T_, K), np.int16)
    for t in range(1, T_):
        s = d[:, None] + lt
        back[t] = s.argmax(0)
        d = s.max(0) + e[t]
    path = np.zeros(T_, int)
    path[-1] = d.argmax()
    for t in range(T_ - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def forward_filter(p: np.ndarray, stay=0.9, floor=1e-3, conf_threshold=0.0, trans=None) -> np.ndarray:
    """Causal HMM filtering: state = argmax of P(state_t | windows 1..t)."""
    T_, K = p.shape
    out = np.zeros(T_, int)
    if T_ == 0:
        return out
    e = _emission(p, floor, conf_threshold)
    Tm = transition_matrix(K, stay, trans)
    a = np.full(K, 1.0 / K) * e[0]
    a /= a.sum()
    out[0] = a.argmax()
    for t in range(1, T_):
        a = (a @ Tm) * e[t]
        a /= a.sum()
        out[t] = a.argmax()
    return out


def _bounds(sidx: np.ndarray):
    """first row and count of each contiguous sample run (sidx is sorted)."""
    if len(sidx) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, int)
    ch = np.flatnonzero(np.diff(sidx)) + 1
    first = np.concatenate([[0], ch])
    cnt = np.diff(np.concatenate([first, [len(sidx)]]))
    return first, cnt, sidx[first]


def vote_probs(sidx: np.ndarray, p: np.ndarray, n: int) -> np.ndarray:
    """Causal mean of the last n windows' probabilities inside each sample."""
    first, cnt, _ = _bounds(sidx)
    if len(sidx) == 0:
        return p
    row_first = np.repeat(first, cnt)
    rows = np.arange(len(sidx))
    start = np.maximum(rows - n + 1, row_first)
    cs = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(p, 0)], 0)
    return (cs[rows + 1] - cs[start]) / (rows - start + 1)[:, None]


def decode(sidx: np.ndarray, p: np.ndarray, cfg: dict | None = None) -> dict:
    """All methods -> {name: predicted label per window}.  p (n_windows, K), windows ordered by sample then time."""
    cfg = {**DEFAULT, **(cfg or {})}
    out = {"raw": p.argmax(1)}
    for n in cfg["vote_n"]:
        out[f"vote{n}"] = vote_probs(sidx, p, int(n)).argmax(1)
    first, cnt, _ = _bounds(sidx)
    kw = dict(stay=cfg["stay"], floor=cfg["floor"], conf_threshold=cfg["conf_threshold"], trans=cfg.get("trans"))
    fw = np.zeros(len(sidx), int)
    vt = np.zeros(len(sidx), int)
    for f, c in zip(first, cnt):
        seg = p[f:f + c]
        fw[f:f + c] = forward_filter(seg, **kw)
        vt[f:f + c] = viterbi(seg, **kw)
    out["hmm_forward"] = fw
    out["hmm_viterbi"] = vt
    return out


def sequence_metrics(sidx, start, pred, y_true, fs: float = FS, W: int = 0) -> dict:
    sidx = np.asarray(sidx, np.int64)
    wy = np.asarray(y_true)[sidx]
    m = metrics.from_confusion(metrics.confusion(wy, pred))
    same = sidx[1:] == sidx[:-1]
    flips = ((pred[1:] != pred[:-1]) & same).sum()
    dur = ((start[1:].astype(np.float64) - start[:-1]) / fs)[same].sum()
    first, cnt, ids = _bounds(sidx)
    correct = pred == wy
    k = np.full(len(first), np.nan)
    ms = np.full(len(first), np.nan)
    for i, (f, c) in enumerate(zip(first, cnt)):
        hit = np.flatnonzero(correct[f:f + c])
        if len(hit):
            k[i] = hit[0] + 1
            ms[i] = (start[f + hit[0]] - start[f] + W) / fs * 1000.0
    rest = wy == REST_INDEX
    return {
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "n_windows": int(len(pred)),
        "flips_per_second": float(flips / dur) if dur > 0 else float("nan"),
        "windows_to_first_correct_median": float(np.nanmedian(k)) if np.isfinite(k).any() else float("nan"),
        "ms_to_first_correct_median": float(np.nanmedian(ms)) if np.isfinite(ms).any() else float("nan"),
        "never_correct": float(np.isnan(k).mean()) if len(k) else float("nan"),
        "rest_false_trigger": float((pred[rest] != REST_INDEX).mean()) if rest.any() else float("nan"),
    }


def evaluate(S, sidx, start, W, win_probs, cfg=None, fs: float = FS) -> dict:
    """Every smoothing method on one test set.  To bound the python HMM loop, at most cfg['max_samples'] samples are used."""
    cfg = {**DEFAULT, **(cfg or {})}
    sidx = np.asarray(sidx)
    n = int(cfg["max_samples"] or 0)
    if n and len(S) > n:
        keep_s = np.sort(np.random.default_rng(0).choice(len(S), n, replace=False))
        k = np.isin(sidx, keep_s)
        sidx, start, win_probs = sidx[k], np.asarray(start)[k], win_probs[k]
    dec = decode(sidx, win_probs, cfg)
    out = {m: sequence_metrics(sidx, start, p, S.y, fs, W) for m, p in dec.items()}
    out["_config"] = {k: v for k, v in cfg.items() if k != "trans"}
    out["_headline"] = {"raw": "raw", "vote": f"vote{cfg['headline_vote']}", "hmm": f"hmm_{cfg['headline_hmm']}"}
    return out
