"""Classic hand-made EMG features on windows (numpy, CPU).  Input windows: (B, W, C) float32.

Time domain : mav, rms, var, wl (waveform length), zc (zero crossings), ssc (slope sign changes), iemg, wamp (Willison),
              dc (the channel mean: also the DC-ONLY control feature set)
Frequency   : mnf / mdf (mean / median frequency), bp (relative band powers), psd (log periodogram bins),
              wav (wavelet band energies), corr (inter-channel correlations)

CAVEAT (50 Hz envelope, not raw EMG): ZC / SSC / WAMP / MNF / MDF were designed for 1 kHz raw EMG.  Here the signal is
an already rectified, low-passed envelope sampled at 50 Hz (Nyquist 25 Hz); they are kept because the spec asks for
them, but they mostly describe the envelope's wobble.  ZC is computed on the mean-removed window (an envelope is
positive, a plain sign test would always give 0).  Thresholds are relative to the window's own std so they do not depend
on the amplitude scale.
"""
from __future__ import annotations

import numpy as np

from . import FS

TIME = ["mav", "rms", "var", "wl", "zc", "ssc", "iemg", "wamp"]
ALL = TIME + ["dc", "mnf", "mdf", "bp", "psd", "wav", "corr"]
BANDS = [(0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 25.0)]
PSD_BINS = 8


def _periodogram(x, nfft=64):
    xc = x - x.mean(1, keepdims=True)
    W = x.shape[1]
    win = np.hanning(W) if W > 2 else np.ones(W)
    sp = np.fft.rfft(xc * win[None, :, None], n=max(nfft, W), axis=1)
    p = (sp.real ** 2 + sp.imag ** 2) / max(W, 1)
    f = np.fft.rfftfreq(max(nfft, W), 1.0 / FS)
    return f, p  # p: (B, F, C)


def feature_names(feats, C=8, W=None):
    names = []
    for f in feats:
        if f in TIME or f in ("dc", "mnf", "mdf"):
            names += [f"{f}_ch{c + 1}" for c in range(C)]
        elif f == "bp":
            names += [f"bp{lo:g}-{hi:g}_ch{c + 1}" for lo, hi in BANDS for c in range(C)] + [f"logpow_ch{c + 1}" for c in range(C)]
        elif f == "psd":
            names += [f"psd{b}_ch{c + 1}" for b in range(PSD_BINS) for c in range(C)]
        elif f == "wav":
            names += [f"wav{b}_ch{c + 1}" for b in range(4) for c in range(C)]
        elif f == "corr":
            names += [f"corr_{i + 1}_{j + 1}" for i in range(C) for j in range(i + 1, C)]
        else:
            raise ValueError(f"unknown feature {f!r}; available {ALL}")
    return names


def extract(x: np.ndarray, feats=("mav", "rms", "var", "wl", "zc", "ssc", "iemg", "wamp")) -> np.ndarray:
    x = np.asarray(x, np.float32)
    B, W, C = x.shape
    out = []
    mean = x.mean(1)
    std = x.std(1)
    d = np.diff(x, axis=1)
    for f in feats:
        if f == "mav":
            out.append(np.abs(x).mean(1))
        elif f == "rms":
            out.append(np.sqrt((x * x).mean(1)))
        elif f == "var":
            out.append(x.var(1))
        elif f == "iemg":
            out.append(np.abs(x).sum(1))
        elif f == "wl":
            out.append(np.abs(d).sum(1))
        elif f == "dc":
            out.append(mean)
        elif f == "zc":
            xc = x - mean[:, None, :]
            thr = 0.05 * std[:, None, :]
            s = (xc[:, :-1] * xc[:, 1:] < 0) & (np.abs(xc[:, :-1] - xc[:, 1:]) >= thr)
            out.append(s.sum(1).astype(np.float32))
        elif f == "ssc":
            thr = 0.05 * std[:, None, :]
            if W < 3:
                out.append(np.zeros((B, C), np.float32))
            else:
                s = ((x[:, 1:-1] - x[:, :-2]) * (x[:, 1:-1] - x[:, 2:]) > 0) & (
                    (np.abs(x[:, 1:-1] - x[:, :-2]) >= thr) | (np.abs(x[:, 1:-1] - x[:, 2:]) >= thr))
                out.append(s.sum(1).astype(np.float32))
        elif f == "wamp":
            out.append((np.abs(d) > 0.5 * std[:, None, :] + 1e-9).sum(1).astype(np.float32) * (std > 1e-9))
        elif f in ("mnf", "mdf", "bp", "psd"):
            fr, p = _periodogram(x)
            tot = p.sum(1) + 1e-9
            if f == "mnf":
                out.append((fr[None, :, None] * p).sum(1) / tot)
            elif f == "mdf":
                cs = np.cumsum(p, 1) / tot[:, None, :]
                idx = (cs < 0.5).sum(1).clip(max=len(fr) - 1)
                out.append(fr[idx])
            elif f == "bp":
                for lo, hi in BANDS:
                    m = (fr >= lo) & (fr < hi) if hi < 25 else (fr >= lo)
                    out.append(p[:, m, :].sum(1) / tot)
                out.append(np.log1p(tot))
            else:
                edges = np.linspace(0, len(fr), PSD_BINS + 1).astype(int)
                for b in range(PSD_BINS):
                    out.append(np.log1p(p[:, edges[b]:max(edges[b] + 1, edges[b + 1]), :].mean(1)))
        elif f == "wav":
            from .preprocessing import wavelet_filters, max_levels
            h, g = wavelet_filters("haar")
            a = x.transpose(1, 0, 2).astype(np.float64)    # (W, B, C)
            if a.shape[0] % 2:
                a = np.concatenate([a, a[-1:]], 0)
            en = []
            from .preprocessing import dwt_step
            for _ in range(3):
                if a.shape[0] < 2 or a.shape[0] % 2:
                    en.append(np.zeros((B, C)))
                    continue
                a, dd = dwt_step(a, h, g)
                en.append(np.log1p((dd ** 2).mean(0)))
            en.append(np.log1p((a ** 2).mean(0)))
            out += en
        elif f == "corr":
            xc = x - mean[:, None, :]
            cov = np.einsum("bwi,bwj->bij", xc, xc)
            dd = np.sqrt(np.einsum("bii->bi", cov))
            den = dd[:, :, None] * dd[:, None, :]
            r = np.where(den > 1e-8, cov / np.maximum(den, 1e-8), 0.0)
            iu = np.triu_indices(C, 1)
            out.append(r[:, iu[0], iu[1]])
        else:
            raise ValueError(f"unknown feature {f!r}; available {ALL}")
    return np.nan_to_num(np.concatenate(out, 1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
