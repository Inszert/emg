"""Transformations for 8-channel EMG envelope clips (T, 8), uniform 50 Hz, counts.

Every transform returns a record of exactly what it did.  Two kinds:

  unary   f(rng, x, a, b, p) -> (x, a, b, params)          one clip in, one clip out
  multi   g(rng, srcs, p)    -> dict(x, a, b, params, lsoft, segments)   several clips in

x is float32 (T, 8); [a, b) is the gesture span inside the clip; p in [0, 1] is the intensity.
The 8 pods form a RING around the forearm, so spatial operations are circular in the channel axis.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

FS = 50.0
NC = 8


# ----------------------------------------------------------------------------- helpers
def sample(x, pos):
    T = len(x)
    pos = np.clip(pos, 0, T - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    fr = (pos - i0)[:, None]
    return x[i0] * (1 - fr) + x[i1] * fr


def retime(x, a, b, tmap):
    tmap = np.clip(np.asarray(tmap, float), 0, len(x) - 1)
    y = sample(x, tmap)
    a2 = int(np.searchsorted(tmap, a))
    b2 = int(np.searchsorted(tmap, b))
    return y, a2, max(b2, a2 + 2)


def tn(x, L):
    """time-normalise to L frames"""
    return sample(x, np.linspace(0, len(x) - 1, max(2, int(L))))


def amp_of(x, a, b):
    seg = x[a:b] if b - a >= 3 else x
    return float(np.percentile(seg, 90))


def smooth_series(rng, T, knots, sigma, shape):
    """smooth random curve(s) of length T from `knots` control points; returns (T,)+shape, N(0, sigma)"""
    k = max(2, int(knots))
    pts = rng.normal(0, sigma, (k,) + tuple(shape))
    u = np.linspace(0, T - 1, k)
    cs = CubicSpline(u, pts, axis=0)
    return cs(np.arange(T))


def rand_warp(rng, T, segs, sig, out_scale=1.0):
    k = int(segs)
    inc = np.exp(rng.normal(0, sig, k))
    inc /= inc.sum()
    cum = np.concatenate([[0.0], np.cumsum(inc)])
    Tout = max(8, int(round(T * out_scale)))
    u = np.linspace(0, 1, Tout)
    return (T - 1) * np.interp(u, np.linspace(0, 1, k + 1), cum)


def circ_roll(x, delta):
    """fractional circular shift along the channel ring"""
    pos = (np.arange(NC) - delta) % NC
    i0 = np.floor(pos).astype(int) % NC
    i1 = (i0 + 1) % NC
    fr = pos - np.floor(pos)
    return x[:, i0] * (1 - fr) + x[:, i1] * fr


def r4(v):
    return float(np.round(v, 4))


# ----------------------------------------------------------------------------- unary: spatial
def gain_global(rng, x, a, b, p):
    s = float(np.clip(np.exp(rng.normal(0, 0.08 + 0.5 * p)), 0.35, 2.8))
    return x * s, a, b, {"scale": r4(s)}


def gain_channel(rng, x, a, b, p):
    s = np.clip(np.exp(rng.normal(0, 0.05 + 0.45 * p, NC)), 0.3, 3.0)
    return x * s, a, b, {"scales": np.round(s, 3).tolist()}


def ch_roll_int(rng, x, a, b, p):
    kmax = 1 if p < 0.4 else 2
    k = int(rng.choice([v for v in range(-kmax, kmax + 1) if v != 0]))
    return np.roll(x, k, axis=1), a, b, {"shift_pods": k}


def ch_roll_frac(rng, x, a, b, p):
    d = float(rng.uniform(-(0.3 + 1.5 * p), 0.3 + 1.5 * p))
    return circ_roll(x, d), a, b, {"shift_pods": r4(d)}


def spatial_warp(rng, x, a, b, p):
    inc = np.exp(rng.normal(0, 0.15 + 0.5 * p, NC))
    pos = np.cumsum(inc) * NC / inc.sum()
    pos = pos - pos[0] + rng.uniform(-0.5, 0.5)
    i0 = np.floor(pos).astype(int) % NC
    i1 = (i0 + 1) % NC
    fr = pos - np.floor(pos)
    y = x[:, i0] * (1 - fr) + x[:, i1] * fr
    return y, a, b, {"positions": np.round(pos, 3).tolist()}


def ch_leak(rng, x, a, b, p):
    eps = 0.05 + 0.35 * p * rng.uniform(0.5, 1.0)
    y = (1 - eps) * x + 0.5 * eps * (np.roll(x, 1, axis=1) + np.roll(x, -1, axis=1))
    return y, a, b, {"eps": r4(eps)}


def local_gain_time(rng, x, a, b, p):
    g = np.exp(smooth_series(rng, len(x), rng.integers(4, 10), 0.05 + 0.35 * p, (NC,)))
    return x * np.clip(g, 0.3, 3.0), a, b, {"knots_sigma": r4(0.05 + 0.35 * p)}


def ch_mirror(rng, x, a, b, p):
    return x[:, ::-1].copy(), a, b, {"note": "channel order reversed; validity as a left/right flip NOT established"}


# ----------------------------------------------------------------------------- unary: noise
def _scale_ref(x, a, b):
    return max(amp_of(x, a, b), 30.0)


def noise_gauss(rng, x, a, b, p):
    s_add = 0.5 + 14 * p * rng.uniform(0.4, 1.0)
    s_mul = (0.01 + 0.1 * p) * rng.uniform(0.3, 1.0)
    y = x + rng.normal(0, s_add, x.shape) + x * rng.normal(0, s_mul, x.shape)
    return y, a, b, {"sigma_counts": r4(s_add), "sigma_rel": r4(s_mul)}


def noise_uniform(rng, x, a, b, p):
    w = (1.0 + 25 * p) * rng.uniform(0.3, 1.0)
    return x + rng.uniform(-w, w, x.shape), a, b, {"half_width": r4(w)}


def noise_speckle(rng, x, a, b, p):
    s = (0.03 + 0.3 * p) * rng.uniform(0.4, 1.0)
    return x * (1 + rng.normal(0, s, x.shape)), a, b, {"sigma_rel": r4(s)}


def noise_multiscale(rng, x, a, b, p):
    T = len(x)
    sig = (1 + 10 * p) * rng.uniform(0.4, 1.0)
    n = np.zeros_like(x)
    for sc in (1, 4, 16):
        w = rng.normal(0, 1, x.shape)
        w = gaussian_filter1d(w, sc, axis=0, mode="nearest") * np.sqrt(sc * 2 * np.sqrt(np.pi))
        n += w / 3
    return x + n * sig, a, b, {"sigma_counts": r4(sig), "scales": [1, 4, 16]}


def noise_common_mode(rng, x, a, b, p):
    sig = (2 + 30 * p) * rng.uniform(0.3, 1.0)
    cm = gaussian_filter1d(rng.normal(0, 1, (len(x), 1)), rng.uniform(0.5, 4), axis=0, mode="nearest") * 3
    w = rng.uniform(0.4, 1.2, NC)
    return x + sig * cm * w, a, b, {"sigma_counts": r4(sig)}


def noise_hf(rng, x, a, b, p):
    sig = (1 + 12 * p) * rng.uniform(0.4, 1.0)
    w = rng.normal(0, 1, (len(x) + 1, NC))
    return x + sig * np.diff(w, axis=0) / np.sqrt(2), a, b, {"sigma_counts": r4(sig)}


def noise_lf(rng, x, a, b, p):
    """slow swings (0.2-2 Hz): arm swinging / walking artefact, shared + per channel"""
    T = len(x)
    t = np.arange(T) / FS
    amp = (5 + 120 * p) * rng.uniform(0.3, 1.0)
    f = rng.uniform(0.2, 2.0)
    shared = np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    per = np.stack([np.sin(2 * np.pi * rng.uniform(0.2, 2.0) * t + rng.uniform(0, 2 * np.pi)) for _ in range(NC)], 1)
    mix = rng.uniform(0.3, 0.9)
    return x + amp * (mix * shared[:, None] + (1 - mix) * per) * rng.uniform(0.5, 1.0, NC), a, b, \
        {"amp_counts": r4(amp), "freq_hz": r4(f), "shared_mix": r4(mix)}


def noise_drift(rng, x, a, b, p):
    T = len(x)
    g = float(np.exp(rng.uniform(-1, 1) * (0.05 + 0.5 * p)))
    ramp = np.linspace(0, 1, T)[:, None]
    off = rng.uniform(-1, 1, NC) * (3 + 60 * p)
    y = x * (1 + (g - 1) * ramp) + off * ramp
    return y, a, b, {"end_gain": r4(g), "offset_counts_max": r4(np.abs(off).max())}


def noise_spikes(rng, x, a, b, p):
    y = x.copy()
    k = int(rng.poisson(1 + 8 * p))
    amp = 20 + 400 * p
    for _ in range(k):
        i = int(rng.integers(0, len(x)))
        c = rng.choice(NC, size=int(rng.integers(1, 4)), replace=False)
        y[i, c] += rng.uniform(0.3, 1.0) * amp
    return y, a, b, {"n_spikes": k, "amp_counts": r4(amp)}


def noise_quant(rng, x, a, b, p):
    q = 1 + 20 * p * rng.uniform(0.3, 1.0)
    return np.round(x / q) * q, a, b, {"step_counts": r4(q)}


def noise_mains(rng, x, a, b, p):
    """interference that aliases down on a 50 Hz envelope: a slow beat with a fixed pod pattern"""
    t = np.arange(len(x)) / FS
    amp = (2 + 40 * p) * rng.uniform(0.3, 1.0)
    f = rng.uniform(2.0, 20.0)
    return x + amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))[:, None] * rng.uniform(0.2, 1.0, NC), a, b, \
        {"amp_counts": r4(amp), "freq_hz": r4(f)}


def noise_artifact_bursts(rng, x, a, b, p):
    """movement artefact: broad bursts, 0.3-1.2 s, with a smooth spatial pattern over some pods"""
    y = x.copy()
    T = len(x)
    k = int(rng.integers(1, 2 + int(4 * p) + 1))
    info = []
    for _ in range(k):
        w = min(int(rng.uniform(0.3, 1.2) * FS), T)
        c0 = int(rng.integers(0, max(1, T - w + 1)))
        prof = np.exp(-0.5 * ((np.arange(w) - w / 2) / (w / 4.0)) ** 2)
        pat = circ_roll(np.exp(-0.5 * ((np.arange(NC) - 3.5) / rng.uniform(1, 3)) ** 2)[None, :], rng.uniform(-4, 4))[0]
        amp = (30 + 300 * p) * rng.uniform(0.3, 1.0)
        y[c0:c0 + w] += amp * prof[:, None] * pat[None, :]
        info.append({"start": c0, "len": w, "amp": r4(amp)})
    return y, a, b, {"bursts": info}


# ----------------------------------------------------------------------------- unary: temporal
def time_stretch(rng, x, a, b, p):
    r = float(np.clip(np.exp(rng.normal(0, 0.1 + 0.5 * p)), 0.4, 2.5))
    T = len(x)
    n = max(8, int(round(T / r)))
    y, a2, b2 = retime(x, a, b, np.linspace(0, T - 1, n))
    return y, a2, b2, {"rate": r4(r)}


def dtw_warp(rng, x, a, b, p):
    sc = float(np.clip(np.exp(rng.normal(0, 0.15 * p)), 0.6, 1.6))
    tm = rand_warp(rng, len(x), int(rng.integers(4, 9)), 0.15 + 0.55 * p, sc)
    y, a2, b2 = retime(x, a, b, tm)
    return y, a2, b2, {"segments": int(0), "sigma": r4(0.15 + 0.55 * p), "length_scale": r4(sc)}


def time_jitter(rng, x, a, b, p):
    T = len(x)
    k = int(rng.integers(5, 12))
    knots = np.linspace(0, T - 1, k)
    jit = rng.normal(0, 0.3 + 2.0 * p, k)
    jit[0] = jit[-1] = 0
    tm = np.interp(np.arange(T), knots, np.clip(knots + jit, 0, T - 1))
    tm = np.maximum.accumulate(tm)
    y, a2, b2 = retime(x, a, b, tm)
    return y, a2, b2, {"jitter_frames": r4(0.3 + 2.0 * p)}


def speed_var(rng, x, a, b, p):
    g = float(np.exp(rng.uniform(-1, 1) * (0.1 + 0.5 * p)))
    T = len(x)
    n = max(8, int(round(T * rng.uniform(0.7, 1.4))))
    tm = (T - 1) * np.linspace(0, 1, n) ** g
    y, a2, b2 = retime(x, a, b, tm)
    return y, a2, b2, {"gamma": r4(g), "profile": "accelerating" if g > 1 else "decelerating"}


def frame_drop(rng, x, a, b, p):
    T = len(x)
    pr = 0.02 + 0.3 * p * rng.uniform(0.3, 1.0)
    keep = rng.random(T) > pr
    keep[0] = keep[-1] = True
    idx = np.flatnonzero(keep)
    if rng.random() < 0.5:                       # drop outright (shorter) or fill by interpolation (same length)
        y, a2, b2 = retime(x, a, b, idx.astype(float))
        return y, a2, b2, {"p_drop": r4(pr), "mode": "remove"}
    tm = np.arange(T, dtype=float)
    y = np.stack([np.interp(tm, idx, x[idx, c]) for c in range(NC)], 1)
    return y, a, b, {"p_drop": r4(pr), "mode": "interpolate"}


def frame_dup(rng, x, a, b, p):
    T = len(x)
    pr = 0.03 + 0.3 * p * rng.uniform(0.3, 1.0)
    rep = 1 + (rng.random(T) < pr).astype(int)
    idx = np.repeat(np.arange(T), rep)
    y, a2, b2 = retime(x, a, b, idx.astype(float))
    return y, a2, b2, {"p_dup": r4(pr)}


def crop(rng, x, a, b, p):
    T = len(x)
    keep = float(rng.uniform(1 - 0.55 * p - 0.05, 1.0))
    L = max(12, int(T * keep))
    s = int(rng.integers(0, T - L + 1))
    y = x[s:s + L]
    ov = max(0, min(s + L, b) - max(s, a))
    return y, max(0, a - s), max(2, min(L, b - s)), {"keep_fraction": r4(keep), "start": s,
                                                      "active_retained": r4(ov / max(b - a, 1))}


def pause(rng, x, a, b, p):
    T = len(x)
    k = int(rng.integers(1, 2 + int(3 * p)))
    pos = np.sort(rng.integers(1, T - 1, k))
    idx = list(range(T))
    off = 0
    info = []
    for q in pos:
        n = int(rng.integers(2, 4 + int(14 * p)))
        idx[q + off:q + off] = [q] * n
        off += n
        info.append({"at": int(q), "frames": n})
    y, a2, b2 = retime(x, a, b, np.array(idx, float))
    return y, a2, b2, {"pauses": info}


def smooth(rng, x, a, b, p):
    s = 0.5 + 3 * p * rng.uniform(0.3, 1.0)
    return gaussian_filter1d(x, s, axis=0, mode="nearest"), a, b, {"sigma_frames": r4(s)}


def delay(rng, x, a, b, p):
    n = int(rng.integers(2, 4 + int(20 * p)))
    if rng.random() < 0.5:                         # pad the front with the clip's own resting start
        pad = np.repeat(x[:3].mean(0, keepdims=True), n, axis=0)
        return np.concatenate([pad, x]), a + n, b + n, {"frames": n, "mode": "pad_front"}
    n = min(n, max(0, a - 1))
    return x[n:], max(0, a - n), max(2, b - n), {"frames": n, "mode": "trim_front"}


def resample_lowrate(rng, x, a, b, p):
    k = int(rng.integers(2, 3 + int(2 * p)))
    idx = np.arange(0, len(x), k)
    idx = np.unique(np.append(idx, len(x) - 1))
    y = np.stack([np.interp(np.arange(len(x)), idx, x[idx, c]) for c in range(NC)], 1)
    return y, a, b, {"decimation": k}


def time_reverse(rng, x, a, b, p):
    T = len(x)
    return x[::-1].copy(), max(0, T - b), min(T, T - a), {"note": "time reversed; semantic validity NOT established"}


# ----------------------------------------------------------------------------- unary: occlusion / missing
def occl_frame_gaps(rng, x, a, b, p):
    y = x.copy()
    k = int(rng.integers(1, 3 + int(5 * p)))
    gaps = []
    for _ in range(k):
        L = int(rng.integers(1, 2 + int(12 * p)))
        s = int(rng.integers(0, max(1, len(x) - L)))
        y[s:s + L, :] = np.nan
        gaps.append([s, L])
    return y, a, b, {"gaps": gaps}


def occl_channel_nan(rng, x, a, b, p):
    y = x.copy()
    k = int(rng.integers(1, 2 + int(2 * p)))
    ch = rng.choice(NC, size=k, replace=False)
    full = rng.random() < 0.5
    for c in ch:
        if full:
            y[:, c] = np.nan
        else:
            L = int(len(x) * rng.uniform(0.2, 0.7))
            s = int(rng.integers(0, max(1, len(x) - L)))
            y[s:s + L, c] = np.nan
    return y, a, b, {"channels": ch.tolist(), "full": bool(full)}


def occl_feature_dropout(rng, x, a, b, p):
    """random feature dropout: zero random (frame, channel) blocks (not NaN: the sensor read zero)"""
    y = x.copy()
    pr = 0.02 + 0.3 * p * rng.uniform(0.3, 1.0)
    m = rng.random((len(x), NC)) < pr
    y[m] = 0.0
    return y, a, b, {"p_dropout": r4(pr)}


def occl_tracking_failure(rng, x, a, b, p):
    y = x.copy()
    L = int(rng.integers(5, 10 + int(25 * p)))
    s = int(rng.integers(0, max(1, len(x) - L)))
    y[s:s + L, :] = np.nan
    return y, a, b, {"gap": [s, L]}


def occl_sensor_interrupt(rng, x, a, b, p):
    y = x.copy()
    L = int(rng.integers(4, 8 + int(20 * p)))
    s = int(rng.integers(1, max(2, len(x) - L)))
    y[s:s + L, :] = y[s - 1:s, :]                  # the last value is held
    return y, a, b, {"hold": [s, L]}


# ----------------------------------------------------------------------------- unary: trajectory (path of the 8-vector)
def traj_spline_deform(rng, x, a, b, p):
    off = smooth_series(rng, len(x), rng.integers(4, 10), 0.1 + 0.5 * p, (NC,))
    return x * np.exp(off), a, b, {"log_sigma": r4(0.1 + 0.5 * p)}


def traj_smoothness(rng, x, a, b, p):
    w = float(rng.uniform(0.3, 1.0) * (0.3 + 0.7 * p))
    s = float(rng.uniform(1.0, 2.0 + 3 * p))
    return (1 - w) * x + w * gaussian_filter1d(x, s, axis=0, mode="nearest"), a, b, {"weight": r4(w), "sigma": r4(s)}


def traj_ctrl_bumps(rng, x, a, b, p):
    y = x.copy()
    amp = amp_of(x, a, b)
    k = int(rng.integers(1, 3 + int(2 * p)))
    info = []
    for _ in range(k):
        c0 = int(rng.integers(a, max(a + 1, b))) if b > a else int(rng.integers(0, len(x)))
        w = rng.uniform(3, 12)
        prof = np.exp(-0.5 * ((np.arange(len(x)) - c0) / w) ** 2)
        pat = np.exp(rng.normal(0, 0.6, NC))
        pat = pat / pat.max()
        h = amp * (0.1 + 0.4 * p) * rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)
        y += prof[:, None] * pat[None, :] * h
        info.append({"at": c0, "width": r4(w), "height": r4(h)})
    return y, a, b, {"bumps": info}


# ----------------------------------------------------------------------------- unary: extreme / corruption
def extreme_gain(rng, x, a, b, p):
    s = float(np.exp(rng.choice([-1, 1]) * rng.uniform(1.0, 2.0)))
    return x * s, a, b, {"scale": r4(s), "note": "outside the range seen in recordings"}


def extreme_warp(rng, x, a, b, p):
    tm = rand_warp(rng, len(x), int(rng.integers(4, 9)), 1.2, float(rng.uniform(0.3, 2.0)))
    y, a2, b2 = retime(x, a, b, tm)
    return y, a2, b2, {"sigma": 1.2}


def corrupt_saturate(rng, x, a, b, p):
    lim = float(np.percentile(x, 50) * rng.uniform(0.3, 0.9) + 5)
    return np.minimum(x, lim), a, b, {"clip_at": r4(lim)}


def corrupt_dead_channels(rng, x, a, b, p):
    y = x.copy()
    ch = rng.choice(NC, size=int(rng.integers(1, 5)), replace=False)
    y[:, ch] = rng.uniform(0, 30)
    return y, a, b, {"channels": ch.tolist()}


def corrupt_mega_spike(rng, x, a, b, p):
    y = x.copy()
    k = int(rng.integers(1, 4))
    for _ in range(k):
        y[int(rng.integers(0, len(x))), int(rng.integers(0, NC))] = rng.uniform(4000, 30000)
    return y, a, b, {"n": k, "note": "values far outside the sensor range"}


def corrupt_constant_segment(rng, x, a, b, p):
    y = x.copy()
    L = int(len(x) * rng.uniform(0.3, 0.8))
    s = int(rng.integers(0, max(1, len(x) - L)))
    y[s:s + L] = y[s]
    return y, a, b, {"segment": [s, L]}


UNARY = {f.__name__: f for f in [
    gain_global, gain_channel, ch_roll_int, ch_roll_frac, spatial_warp, ch_leak, local_gain_time, ch_mirror,
    noise_gauss, noise_uniform, noise_speckle, noise_multiscale, noise_common_mode, noise_hf, noise_lf, noise_drift,
    noise_spikes, noise_quant, noise_mains, noise_artifact_bursts,
    time_stretch, dtw_warp, time_jitter, speed_var, frame_drop, frame_dup, crop, pause, smooth, delay,
    resample_lowrate, time_reverse,
    occl_frame_gaps, occl_channel_nan, occl_feature_dropout, occl_tracking_failure, occl_sensor_interrupt,
    traj_spline_deform, traj_smoothness, traj_ctrl_bumps,
    extreme_gain, extreme_warp,
    corrupt_saturate, corrupt_dead_channels, corrupt_mega_spike, corrupt_constant_segment]}

# transform -> what it can do to label validity
UNVERIFIED = {"time_reverse", "ch_mirror", "extreme_gain", "extreme_warp"}
CORRUPTING = {"corrupt_saturate", "corrupt_dead_channels", "corrupt_mega_spike", "corrupt_constant_segment"}
MISSING_MAKERS = {"occl_frame_gaps", "occl_channel_nan", "occl_tracking_failure"}


# ----------------------------------------------------------------------------- multi-source transforms
# a source is a dict: x, a, b, lsoft (C,), id, label
def _mix_l(srcs, w):
    return sum(float(wi) * s["lsoft"] for s, wi in zip(srcs, w))


def _xfade(a_part, b_part):
    w = np.linspace(0, 1, len(a_part))[:, None]
    w = w * w * (3 - 2 * w)
    return a_part * (1 - w) + b_part * w


def splice2(rng, srcs, p):
    A, B = srcs[0], srcs[1]
    ia = int(A["a"] + rng.uniform(0.25, 0.85) * (A["b"] - A["a"]))
    ia = int(np.clip(ia, 6, len(A["x"]) - 1))
    ib = int(B["a"] + rng.uniform(0.0, 0.7) * (B["b"] - B["a"]))
    ib = int(np.clip(ib, 0, max(0, len(B["x"]) - 8)))
    w = int(np.clip(2 + rng.integers(0, 3 + int(12 * p)), 2, min(ia, len(B["x"]) - ib - 2)))
    head = A["x"][:ia - w]
    mid = _xfade(A["x"][ia - w:ia], B["x"][ib:ib + w])
    tail = B["x"][ib + w:]
    x = np.concatenate([head, mid, tail])
    nA, nB = ia, len(B["x"]) - ib
    wts = np.array([nA, nB], float)
    wts /= wts.sum()
    seg = [{"src": 0, "from": 0, "to": int(ia)}, {"src": 1, "from": int(ia - w), "to": int(len(x))}]
    return dict(x=x, a=0, b=len(x), lsoft=_mix_l(srcs[:2], wts), label_type="hybrid",
                params={"cut_a": ia, "cut_b": ib, "crossfade": w, "weights": np.round(wts, 3).tolist()}, segments=seg)


def splice3(rng, srcs, p):
    A, B, C_ = srcs[0], srcs[1], srcs[2]
    parts = []
    for s in (A, B, C_):
        lo = int(s["a"] + rng.uniform(0.0, 0.3) * (s["b"] - s["a"]))
        hi = int(s["a"] + rng.uniform(0.6, 1.0) * (s["b"] - s["a"]))
        lo = max(0, min(lo, len(s["x"]) - 10))
        hi = max(lo + 8, min(hi, len(s["x"])))
        parts.append(s["x"][lo:hi])
    w = int(2 + rng.integers(0, 3 + int(8 * p)))
    x = parts[0]
    for q in parts[1:]:
        ww = min(w, len(x) - 1, len(q) - 1)
        x = np.concatenate([x[:-ww], _xfade(x[-ww:], q[:ww]), q[ww:]])
    n = np.array([len(q) for q in parts], float)
    wts = n / n.sum()
    return dict(x=x, a=0, b=len(x), lsoft=_mix_l(srcs[:3], wts), label_type="hybrid",
                params={"parts": [int(v) for v in n], "crossfade": w, "weights": np.round(wts, 3).tolist()},
                segments=[{"src": i, "frames": int(n[i])} for i in range(3)])


def transition(rng, srcs, p):
    """gesture A, a transition of d frames (A -> rest-like blend -> B), gesture B"""
    A, B = srcs[0], srcs[1]
    d = int(rng.integers(3, 8 + int(20 * p)))
    xa = A["x"][:max(10, A["b"] + 3)]
    xb = B["x"][max(0, B["a"] - 3):]
    gap = int(rng.integers(0, 2 + int(8 * p)))
    rest_a = xa[-3:].mean(0, keepdims=True)
    mid = np.repeat(rest_a, d + gap, axis=0)
    mid[:d] = _xfade(np.repeat(xa[-1:], d, 0), np.repeat(xb[:1], d, 0))
    x = np.concatenate([xa, mid, xb])
    n = np.array([len(xa), len(xb)], float)
    wts = n / n.sum()
    return dict(x=x, a=0, b=len(x), lsoft=_mix_l(srcs[:2], wts), label_type="hybrid",
                params={"transition_frames": d, "gap_frames": gap, "weights": np.round(wts, 3).tolist()},
                segments=[{"src": 0, "frames": int(len(xa))}, {"src": 1, "frames": int(len(xb))}])


def overlap_blend(rng, srcs, p):
    A, B = srcs[0], srcs[1]
    off = int(rng.integers(-len(A["x"]) // 3, len(A["x"]) // 2))
    L = max(len(A["x"]), len(B["x"]) + max(0, off)) if off >= 0 else max(len(A["x"]) - off, len(B["x"]))
    xa = np.zeros((L, NC), np.float32)
    xb = np.zeros((L, NC), np.float32)
    ra = A["x"][:3].mean(0)
    rb = B["x"][:3].mean(0)
    xa[:] = ra
    xb[:] = rb
    oa = max(0, -off)
    ob = max(0, off)
    xa[oa:oa + len(A["x"])] = A["x"][:L - oa]
    xb[ob:ob + len(B["x"])] = B["x"][:L - ob]
    mode = str(rng.choice(["sum", "max", "weighted"]))
    w = float(rng.uniform(0.25, 0.75))
    if mode == "sum":
        x = xa + np.maximum(xb - rb, 0)
    elif mode == "max":
        x = np.maximum(xa, xb)
    else:
        x = w * xa + (1 - w) * xb
    wts = np.array([w, 1 - w]) if mode == "weighted" else np.array([0.5, 0.5])
    return dict(x=x, a=0, b=len(x), lsoft=_mix_l(srcs[:2], wts), label_type="hybrid",
                params={"mode": mode, "offset": off, "w": r4(w)},
                segments=[{"src": 0, "from": int(oa), "len": int(len(A["x"]))},
                          {"src": 1, "from": int(ob), "len": int(len(B["x"]))}])


def mixup(rng, srcs, p):
    A, B = srcs[0], srcs[1]
    L = int((len(A["x"]) + len(B["x"])) / 2)
    lam = float(rng.beta(0.6 + p, 0.6 + p))
    x = (1 - lam) * tn(A["x"], L) + lam * tn(B["x"], L)
    a = int(((1 - lam) * A["a"] / len(A["x"]) + lam * B["a"] / len(B["x"])) * L)
    b = int(((1 - lam) * A["b"] / len(A["x"]) + lam * B["b"] / len(B["x"])) * L)
    return dict(x=x, a=a, b=max(a + 2, min(b, L)), lsoft=_mix_l(srcs[:2], [1 - lam, lam]), label_type="multi",
                params={"lambda": r4(lam)}, segments=[{"src": 0, "weight": r4(1 - lam)}, {"src": 1, "weight": r4(lam)}])


def spatial_temporal(rng, srcs, p):
    """the spatial pattern (which pods) of A with the temporal envelope (when / how strong) of B"""
    A, B = srcs[0], srcs[1]
    prof = A["x"][A["a"]:A["b"]].mean(0) if A["b"] - A["a"] > 2 else A["x"].mean(0)
    env = B["x"].mean(1)
    ra = A["x"][:3].mean(0)
    env_act = max(float(env[B["a"]:B["b"]].mean()), 1.0) if B["b"] - B["a"] > 2 else max(float(env.mean()), 1.0)
    rest_env = float(env[:3].mean())
    shape = np.clip((env - rest_env) / max(env_act - rest_env, 1.0), 0, 3)
    pa = np.clip(prof - ra, 0, None)
    x = ra[None, :] + shape[:, None] * pa[None, :]
    return dict(x=x, a=B["a"], b=B["b"], lsoft=_mix_l(srcs[:2], [0.5, 0.5]), label_type="hybrid",
                params={"spatial_from": 0, "temporal_from": 1}, segments=[{"src": 0, "role": "spatial"}, {"src": 1, "role": "temporal"}])


_CURVES = {
    "linear": lambda t: t,
    "smoothstep": lambda t: t * t * (3 - 2 * t),
    "ease_in": lambda t: t ** 2,
    "ease_out": lambda t: 1 - (1 - t) ** 2,
    "sigmoid": lambda t: 1 / (1 + np.exp(-10 * (t - 0.5))),
}


def morph_linear(rng, srcs, p, curve="linear", lam=None, lam_range=(0.05, 0.95)):
    A, B = srcs[0], srcs[1]
    L = int((len(A["x"]) + len(B["x"])) / 2)
    lam = float(rng.uniform(*lam_range)) if lam is None else lam
    c = float(_CURVES[curve](np.array(lam)))
    x = (1 - c) * tn(A["x"], L) + c * tn(B["x"], L)
    a = int(((1 - c) * A["a"] / len(A["x"]) + c * B["a"] / len(B["x"])) * L)
    b = int(((1 - c) * A["b"] / len(A["x"]) + c * B["b"] / len(B["x"])) * L)
    return dict(x=x, a=a, b=max(a + 2, min(b, L)), lsoft=_mix_l(srcs[:2], [1 - c, c]), label_type="multi",
                params={"curve": curve, "lambda": r4(lam), "weight_b": r4(c)},
                segments=[{"src": 0, "weight": r4(1 - c)}, {"src": 1, "weight": r4(c)}])


def morph_curve(rng, srcs, p):
    return morph_linear(rng, srcs, p, curve=str(rng.choice(list(_CURVES))))


def morph_partial(rng, srcs, p):
    return morph_linear(rng, srcs, p, lam_range=(0.05, 0.3 + 0.2 * p))


def morph_continuous(rng, srcs, p):
    """A turns into B over time: lambda(t) goes 0 -> 1 along a curve"""
    A, B = srcs[0], srcs[1]
    L = int((len(A["x"]) + len(B["x"])) / 2)
    curve = str(rng.choice(list(_CURVES)))
    t = np.linspace(0, 1, L)
    s, e = sorted(rng.uniform(0, 1, 2))
    e = max(e, s + 0.15)
    lam = _CURVES[curve](np.clip((t - s) / (e - s), 0, 1))[:, None]
    x = (1 - lam) * tn(A["x"], L) + lam * tn(B["x"], L)
    wb = float(lam.mean())
    return dict(x=x, a=0, b=L, lsoft=_mix_l(srcs[:2], [1 - wb, wb]), label_type="hybrid",
                params={"curve": curve, "start": r4(s), "end": r4(e), "mean_weight_b": r4(wb)},
                segments=[{"src": 0, "weight": r4(1 - wb)}, {"src": 1, "weight": r4(wb)}])


def morph_multi(rng, srcs, p):
    k = len(srcs)
    w = rng.dirichlet(np.ones(k) * (0.7 + 2 * (1 - p)))
    L = int(np.mean([len(s["x"]) for s in srcs]))
    x = sum(float(wi) * tn(s["x"], L) for s, wi in zip(srcs, w))
    a = int(sum(float(wi) * s["a"] / len(s["x"]) for s, wi in zip(srcs, w)) * L)
    b = int(sum(float(wi) * s["b"] / len(s["x"]) for s, wi in zip(srcs, w)) * L)
    return dict(x=x, a=a, b=max(a + 2, min(b, L)), lsoft=_mix_l(srcs, w), label_type="multi",
                params={"weights": np.round(w, 3).tolist()}, segments=[{"src": i, "weight": r4(w[i])} for i in range(k)])


def traj_combine(rng, srcs, p):
    A, B = srcs[0], srcs[1]
    L = len(A["x"])
    w = float(rng.uniform(0.2, 0.8))
    pa = A["x"]
    pb = tn(B["x"], L)
    x = np.exp((1 - w) * np.log1p(pa) + w * np.log1p(pb)) - 1
    return dict(x=x, a=A["a"], b=A["b"], lsoft=_mix_l(srcs[:2], [1 - w, w]), label_type="multi",
                params={"geometric_weight_b": r4(w)}, segments=[{"src": 0}, {"src": 1}])


# style transfer: B is a donor of the SAME class, the class does not change
def style_speed(rng, srcs, p):
    A, B = srcs[0], srcs[1]
    la, lb = max(A["b"] - A["a"], 4), max(B["b"] - B["a"], 4)
    r = float(np.clip(lb / la, 0.4, 2.5))
    n = max(8, int(round(len(A["x"]) * r)))
    y, a2, b2 = retime(A["x"], A["a"], A["b"], np.linspace(0, len(A["x"]) - 1, n))
    return dict(x=y, a=a2, b=b2, lsoft=A["lsoft"], label_type="single", params={"speed_ratio": r4(r), "donor_active_s": r4(lb / FS)},
                segments=[{"src": 0, "role": "content"}, {"src": 1, "role": "style"}])


def style_amplitude(rng, srcs, p):
    A, B = srcs[0], srcs[1]
    ra = A["x"][:3].mean(0)
    pa, pb = amp_of(A["x"], A["a"], A["b"]), amp_of(B["x"], B["a"], B["b"])
    s = float(np.clip(pb / max(pa, 1.0), 0.3, 3.0))
    s = 1 + (s - 1) * rng.uniform(0.5, 1.0)
    x = ra + (A["x"] - ra) * s
    return dict(x=x, a=A["a"], b=A["b"], lsoft=A["lsoft"], label_type="single", params={"scale": r4(s)},
                segments=[{"src": 0, "role": "content"}, {"src": 1, "role": "style"}])


def style_smooth(rng, srcs, p):
    A, B = srcs[0], srcs[1]
    sm = gaussian_filter1d(A["x"], 1.5 + 2 * p, axis=0, mode="nearest")
    if rng.random() < 0.5:                         # smooth -> irregular: add the donor's fine structure
        res = B["x"] - gaussian_filter1d(B["x"], 1.5, axis=0, mode="nearest")
        res = tn(res, len(A["x"]))
        k = rng.uniform(0.5, 2.0)
        return dict(x=sm + k * res, a=A["a"], b=A["b"], lsoft=A["lsoft"], label_type="single",
                    params={"direction": "to_irregular", "gain": r4(k)}, segments=[{"src": 0}, {"src": 1}])
    return dict(x=sm, a=A["a"], b=A["b"], lsoft=A["lsoft"], label_type="single", params={"direction": "to_smooth"},
                segments=[{"src": 0}, {"src": 1}])


def style_interrupted(rng, srcs, p):
    A = srcs[0]
    T = len(A["x"])
    duty = float(rng.uniform(0.55, 0.9))
    g = np.ones(T)
    t = A["a"]
    while t < A["b"]:
        L = int(rng.integers(2, 7))
        if rng.random() > duty:
            g[t:t + L] = rng.uniform(0.0, 0.4)
        t += L + int(rng.integers(2, 8))
    g = gaussian_filter1d(g, 0.8)
    ra = A["x"][:3].mean(0)
    return dict(x=ra + (A["x"] - ra) * g[:, None], a=A["a"], b=A["b"], lsoft=A["lsoft"], label_type="single",
                params={"duty": r4(duty)}, segments=[{"src": 0}])


def style_noisy(rng, srcs, p):
    A, B = srcs[0], srcs[1]
    r = B["x"][:max(6, min(len(B["x"]) // 4, 30))]
    r = r - r.mean(0, keepdims=True)
    reps = int(np.ceil(len(A["x"]) / len(r)))
    res = np.tile(r, (reps, 1))[:len(A["x"])]
    k = float(rng.uniform(1.0, 4.0) * (0.3 + p))
    return dict(x=A["x"] + k * res, a=A["a"], b=A["b"], lsoft=A["lsoft"], label_type="single", params={"gain": r4(k)},
                segments=[{"src": 0}, {"src": 1, "role": "noise_style"}])


def style_accel(rng, srcs, p):
    A = srcs[0]
    g = float(np.exp(rng.uniform(-1, 1) * (0.2 + 0.6 * p)))
    T = len(A["x"])
    y, a2, b2 = retime(A["x"], A["a"], A["b"], (T - 1) * np.linspace(0, 1, T) ** g)
    return dict(x=y, a=a2, b=b2, lsoft=A["lsoft"], label_type="single", params={"gamma": r4(g)}, segments=[{"src": 0}])


MULTI = {f.__name__: f for f in [splice2, splice3, transition, overlap_blend, mixup, spatial_temporal, morph_linear,
                                  morph_curve, morph_partial, morph_continuous, morph_multi, traj_combine,
                                  style_speed, style_amplitude, style_smooth, style_interrupted, style_noisy,
                                  style_accel]}
N_SOURCES = {"splice3": 3, "morph_multi": 3}          # everything else uses 2; style_* uses a same-class donor
SAME_CLASS = {"style_speed", "style_amplitude", "style_smooth", "style_noisy"}
SINGLE = {"style_interrupted", "style_accel"}
