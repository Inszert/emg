"""Sample-level preprocessing steps and train-only normalisation.

A step is a string, e.g. "bandpass:0.5-20", "notch:50", "lowpass:8", "envelope", "rms:5", "mav:5",
"wavelet:db2", "log1p".  Steps that are impossible at the real sampling rate (50 Hz -> Nyquist 25 Hz) are SKIPPED with
a written reason (never clamped): `plan_steps()` returns (effective_steps, {step: reason}).

Normalisation (zscore / perchannel / minmax) is FITTED ON TRAIN FRAMES ONLY (`Normalizer.fit`), stored as plain JSON
(`Normalizer.to_dict`) and applied unchanged to validation and test.  `person` normalisation is a per-person z-score
computed from unlabelled signal of that person (see data.py) and is a domain-adaptation option, not a zero-shot one.
"""
from __future__ import annotations

import math

import numpy as np

from . import FS

# ----------------------------------------------------------------------------------------------------------------- DWT
_WAVELETS = {
    "haar": [0.7071067811865476, 0.7071067811865476],
    "db2": [0.48296291314469025, 0.836516303737469, 0.22414386804185735, -0.12940952255092145],
    "db4": [0.2303778133088964, 0.7148465705529154, 0.6308807679298587, -0.02798376941685985, -0.18703481171888114,
            0.030841381835986965, 0.032883011666982945, -0.010597401784997278],
}


def wavelet_filters(name: str):
    if name not in _WAVELETS:
        raise ValueError(f"unknown wavelet {name!r}; own implementation has {sorted(_WAVELETS)}")
    h = np.array(_WAVELETS[name], dtype=np.float64)
    g = np.array([(-1) ** k * h[len(h) - 1 - k] for k in range(len(h))])
    return h, g


def dwt_step(x: np.ndarray, h: np.ndarray, g: np.ndarray):
    """One periodised orthogonal DWT level along axis 0; x length must be even.  Returns (approx, detail)."""
    a = sum(h[k] * np.roll(x, -k, axis=0) for k in range(len(h)))[::2]
    d = sum(g[k] * np.roll(x, -k, axis=0) for k in range(len(g)))[::2]
    return a, d


def idwt_step(a: np.ndarray, d: np.ndarray, h: np.ndarray, g: np.ndarray):
    n = a.shape[0] * 2
    ua = np.zeros((n,) + a.shape[1:], a.dtype)
    ud = np.zeros_like(ua)
    ua[::2] = a
    ud[::2] = d
    return sum(h[k] * np.roll(ua, k, axis=0) + g[k] * np.roll(ud, k, axis=0) for k in range(len(h)))


def max_levels(n: int, flen: int) -> int:
    lv = 0
    while n % 2 == 0 and n >= max(4, flen):
        n //= 2
        lv += 1
    return lv


def wavedec(x: np.ndarray, wavelet: str, level: int):
    h, g = wavelet_filters(wavelet)
    coeffs = []
    a = x.astype(np.float64)
    for _ in range(level):
        a, d = dwt_step(a, h, g)
        coeffs.append(d)
    return a, coeffs  # approx, details (finest first)


def waverec(a, coeffs, wavelet: str):
    h, g = wavelet_filters(wavelet)
    for d in reversed(coeffs):
        a = idwt_step(a, d, h, g)
    return a


def wavelet_denoise(x: np.ndarray, wavelet: str = "db2", level: int = 2) -> np.ndarray:
    """Universal soft-threshold denoising per channel.  Odd lengths: last frame is repeated, then dropped again."""
    n0 = x.shape[0]
    xx = x if n0 % 2 == 0 else np.concatenate([x, x[-1:]], 0)
    h, _ = wavelet_filters(wavelet)
    # the periodised transform needs length divisible by 2**level: pad by edge replication
    m = 2 ** level
    pad = (-xx.shape[0]) % m
    if pad:
        xx = np.concatenate([xx, np.repeat(xx[-1:], pad, 0)], 0)
    level = min(level, max_levels(xx.shape[0], len(h)))
    if level < 1:
        return x
    a, det = wavedec(xx, wavelet, level)
    sigma = np.median(np.abs(det[0]), axis=0) / 0.6745
    thr = sigma * math.sqrt(2 * math.log(max(xx.shape[0], 2)))
    det = [np.sign(d) * np.maximum(np.abs(d) - thr, 0.0) for d in det]
    y = waverec(a, det, wavelet)[:n0]
    return np.maximum(y, 0.0).astype(x.dtype) if x.min() >= 0 else y.astype(x.dtype)


# ----------------------------------------------------------------------------------------------------------- filters
def _sos(kind: str, cut, fs: float, order: int = 2):
    from scipy import signal
    return signal.butter(order, cut, btype=kind, fs=fs, output="sos")


def _filtfilt(x: np.ndarray, sos) -> np.ndarray:
    from scipy import signal
    n = x.shape[0]
    padlen = min(3 * (2 * len(sos) + 1), n - 1)
    if padlen < 3:
        return x
    return signal.sosfiltfilt(sos, x, axis=0, padlen=padlen)


def parse_step(step: str):
    name, _, arg = step.partition(":")
    return name.strip().lower(), arg.strip()


def check_step(step: str, fs: float = FS):
    """None if the step is valid at this sampling rate, otherwise the WRITTEN REASON it is skipped."""
    name, arg = parse_step(step)
    nyq = fs / 2.0
    if name in ("raw", "none", ""):
        return None
    if name == "bandpass":
        try:
            lo, hi = [float(v) for v in arg.replace(",", "-").split("-")]
        except Exception:
            return f"bandpass needs 'lo-hi' in Hz (got {arg!r})"
        if hi >= nyq:
            return (f"SKIPPED: band-pass {lo:g}-{hi:g} Hz needs an upper cutoff below the Nyquist frequency "
                    f"{nyq:g} Hz (sampling rate {fs:g} Hz); clamping would silently apply a different filter")
        if lo < 0 or lo >= hi:
            return f"SKIPPED: invalid band {lo:g}-{hi:g} Hz"
        return None
    if name in ("lowpass", "highpass"):
        try:
            f = float(arg)
        except Exception:
            return f"{name} needs a cutoff in Hz"
        if f <= 0 or f >= nyq:
            return f"SKIPPED: {name} cutoff {f:g} Hz is not inside (0, Nyquist={nyq:g} Hz)"
        return None
    if name == "notch":
        try:
            f = float(arg or 50)
        except Exception:
            return "notch needs a frequency in Hz"
        if f >= nyq:
            return (f"SKIPPED: notch at {f:g} Hz is impossible at fs={fs:g} Hz (Nyquist {nyq:g} Hz): mains interference "
                    f"cannot be represented in this 50 Hz envelope (and is removed on the device)")
        return None
    if name == "envelope":
        f = float(arg) if arg else 5.0
        return None if 0 < f < nyq else f"SKIPPED: envelope low-pass {f:g} Hz not inside (0, {nyq:g}) Hz"
    if name in ("rms", "mav"):
        try:
            return None if int(arg or 5) >= 2 else f"{name} window must be >= 2 frames"
        except Exception:
            return f"{name} needs a window length in frames"
    if name == "wavelet":
        w = arg or "db2"
        return None if w in _WAVELETS else f"unknown wavelet {w!r}; available: {sorted(_WAVELETS)}"
    if name == "log1p":
        return None
    return f"unknown preprocessing step {step!r}"


def plan_steps(steps, fs: float = FS):
    """-> (effective steps, {skipped step: reason}).  'raw' alone means identity."""
    if isinstance(steps, str):
        steps = [steps]
    eff, skipped = [], {}
    for s in steps or []:
        why = check_step(s, fs)
        if why is None:
            if parse_step(s)[0] not in ("raw", "none", ""):
                eff.append(s)
        else:
            skipped[s] = why
    return eff, skipped


def _moving(x: np.ndarray, n: int, square: bool):
    n = max(2, min(int(n), x.shape[0]))
    xx = x * x if square else np.abs(x)
    k = np.ones(n) / n
    pad = n // 2
    xp = np.concatenate([np.repeat(xx[:1], pad, 0), xx, np.repeat(xx[-1:], n - 1 - pad, 0)], 0)
    c = np.cumsum(np.concatenate([np.zeros((1, x.shape[1])), xp], 0), 0)
    out = (c[n:] - c[:-n]) / n
    out = out[: x.shape[0]]
    return np.sqrt(out) if square else out


def apply_step(x: np.ndarray, step: str, fs: float = FS) -> np.ndarray:
    """x: (T, C) float.  The step must already have passed check_step."""
    name, arg = parse_step(step)
    x = np.asarray(x, np.float64)
    if name in ("raw", "none", ""):
        return x
    if name == "bandpass":
        lo, hi = [float(v) for v in arg.replace(",", "-").split("-")]
        sos = _sos("lowpass", hi, fs) if lo <= 0 else _sos("bandpass", [lo, hi], fs)
        return _filtfilt(x, sos)
    if name == "lowpass":
        return _filtfilt(x, _sos("lowpass", float(arg), fs))
    if name == "highpass":
        return _filtfilt(x, _sos("highpass", float(arg), fs))
    if name == "notch":
        from scipy import signal
        b, a = signal.iirnotch(float(arg or 50), 30.0, fs=fs)
        sos = signal.tf2sos(b, a)
        return _filtfilt(x, sos)
    if name == "envelope":
        return np.maximum(_filtfilt(np.abs(x), _sos("lowpass", float(arg) if arg else 5.0, fs)), 0.0)
    if name == "rms":
        return _moving(x, int(arg or 5), True)
    if name == "mav":
        return _moving(x, int(arg or 5), False)
    if name == "wavelet":
        return wavelet_denoise(x, arg or "db2", 2)
    if name == "log1p":
        return np.log1p(np.maximum(x, 0))
    raise ValueError(step)


def apply_steps(x: np.ndarray, steps, fs: float = FS) -> np.ndarray:
    for s in steps:
        x = apply_step(x, s, fs)
    return x


# ------------------------------------------------------------------------------------------------- normalisation
NORMS = ("none", "zscore", "perchannel", "minmax", "person")


class Normalizer:
    """Statistics are estimated ONLY from the frames given to fit() (the training frames)."""

    def __init__(self, kind: str = "none"):
        if kind not in NORMS:
            raise ValueError(f"norm must be one of {NORMS}")
        # 'person' is applied at sample level in data.py; here it is the identity
        self.kind = kind
        self.stats = None
        self.fitted_on = None

    def fit(self, frames: np.ndarray, source: str = "train"):
        f = np.asarray(frames, np.float64)
        f = f[~np.isnan(f).any(1)]
        if self.kind == "zscore":
            self.stats = {"mean": float(f.mean()), "std": float(f.std() + 1e-6)}
        elif self.kind == "perchannel":
            self.stats = {"mean": f.mean(0).tolist(), "std": (f.std(0) + 1e-6).tolist()}
        elif self.kind == "minmax":
            self.stats = {"min": f.min(0).tolist(), "max": f.max(0).tolist()}
        else:
            self.stats = {}
        self.fitted_on = {"source": source, "n_frames": int(len(f))}
        return self

    def apply(self, x):
        """x: ndarray or torch tensor (..., C).  Returns same type."""
        if self.kind in ("none", "person"):
            return x
        s = self.stats
        if s is None:
            raise RuntimeError("Normalizer.apply before fit")
        if self.kind == "zscore":
            return (x - s["mean"]) / s["std"]
        if self.kind == "perchannel":
            m, sd = s["mean"], s["std"]
        else:
            m, sd = s["min"], [mx - mn + 1e-6 for mn, mx in zip(s["min"], s["max"])]
        try:
            import torch
            if isinstance(x, torch.Tensor):
                m = torch.as_tensor(m, dtype=x.dtype, device=x.device)
                sd = torch.as_tensor(sd, dtype=x.dtype, device=x.device)
                return (x - m) / sd
        except ImportError:
            pass
        return (x - np.asarray(m)) / np.asarray(sd)

    def to_dict(self):
        return {"kind": self.kind, "stats": self.stats, "fitted_on": self.fitted_on}

    @classmethod
    def from_dict(cls, d):
        n = cls(d["kind"])
        n.stats, n.fitted_on = d["stats"], d.get("fitted_on")
        return n
