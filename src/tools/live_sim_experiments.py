"""
live_sim_experiments.py -- latency / phantom experiments for the ROBOT-CONTROL ML path.

Trains small forest votes on STITCHED STREAMS (REST gap + clip + REST gap, ramps) with different
window lengths and labelling policies, and scores them on HELD-OUT recordings played through the
same stitching + the real Gate. Everything is measured with live_sim.score_stream.

    python tools/live_sim_experiments.py            # runs the grid and writes results/live_sim_grid.json

Calibration is each person's DERIVED one (what training uses), so this isolates timing/transition
behaviour from calibration (calibration V2 is measured separately, tools/calib_v2_bench.py).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (SRC, os.path.join(SRC, "robot_control"), os.path.join(SRC, "training")):
    if p not in sys.path:
        sys.path.insert(0, p)

import emg_dataset_tool as T                                       # noqa: E402
import live_sim as LS                                               # noqa: E402
from emg_app.prediction import MeanProba                            # noqa: E402

MODEL_FS = 60.0
HOLD_OTHER = 2           # recordings per gesture and person held out
HOLD_UPDOWN = 8          # UP / DOWN repetitions held out (Dano)
PEOPLE = ("Dano", "Betka", "Bruno", "Miso")


# ------------------------------------------------------------------------------- data
def load_all():
    recs = T.load_dataset(os.path.join(SRC, "datasets"), stage="raw")
    recs = [r for r in recs if r.person_id in PEOPLE]
    return recs


def derived_cals(recs):
    out = {}
    for p in PEOPLE:
        d = T.calibration_from_recordings(recs, p)
        c = T.resolve_calibration(d, "affine") if d else None
        out[p] = c
    return out


def split(recs, seed=0):
    """(train, held) -- held-out recordings are never used to train or to fit the stream."""
    rng = np.random.default_rng(seed)
    train, held = [], []
    groups = {}
    for r in recs:
        groups.setdefault((r.person_id, r.label), []).append(r)
    for (p, lab), v in groups.items():
        v = sorted(v, key=lambda r: r.created_unix)
        if lab == "REST":
            train += v[:-1] if len(v) > 2 else v
            held += v[-1:] if len(v) > 2 else []
            continue
        k = HOLD_UPDOWN if lab in ("UP", "DOWN") else HOLD_OTHER
        k = min(k, max(0, len(v) - 3))
        held += v[len(v) - k:] if k else []
        train += v[:len(v) - k]
    return train, held


# ------------------------------------------------------------------------------- training windows
def stream_windows(stream, window_s, step_s, theta, ignore_lo, ignore_hi):
    """Windows over a stitched stream at the model rate. Returns (blocks, labels(str), share)."""
    fs = MODEL_FS
    n_win = int(round(window_s * fs))
    tt = np.arange(stream.t[0], stream.t[-1], 1.0 / fs)
    block = T.resample_uniform(stream.emg, stream.t, len(tt)).astype(np.float32)
    ind = np.zeros(len(tt))
    who = np.array([""] * len(tt), dtype=object)
    for ev in stream.events:
        m = (tt >= ev.t_start) & (tt <= ev.t_end)
        ind[m] = 1.0
        who[m] = ev.label
    step = max(1, int(round(step_s * fs)))
    xs, ys, gs = [], [], []
    for a in range(0, len(tt) - n_win + 1, step):
        seg = who[a:a + n_win]
        g = float((ind[a:a + n_win]).mean())
        if g == 0:
            lab = "REST"
        else:
            names = [s for s in seg if s]
            lab = max(set(names), key=names.count)
            if g < 1.0:
                if ignore_lo <= g <= ignore_hi:
                    continue
                lab = lab if g >= theta else "REST"
        xs.append(block[a:a + n_win]); ys.append(lab); gs.append(g)
    return xs, ys, gs


def build_training(train_recs, cals, window_s, theta=0.5, ignore=(0.0, -1.0), repeats=6,
                   step_s=0.1, transitions=True, seed=0):
    from sklearn.ensemble import ExtraTreesClassifier  # noqa: F401  (import check)
    rng = np.random.default_rng(seed)
    F, y, per = [], [], []
    for p in PEOPLE:
        rp = [r for r in train_recs if r.person_id == p]
        rest = [r for r in rp if r.label == "REST"]
        gest = [r for r in rp if r.label != "REST"]
        if not rest or not gest:
            continue
        if not transitions:                                   # the old way: inside the label only
            for r in gest + rest:
                a, b = int(r.label_start_index), int(r.label_end_index)
                blk = T.resample_uniform(r.emg[a:b], r.t_rel[a:b],
                                         max(int(round(window_s * MODEL_FS)),
                                             int(round((r.t_rel[b - 1] - r.t_rel[a]) * MODEL_FS))))
                n_win = int(round(window_s * MODEL_FS))
                for s in range(0, len(blk) - n_win + 1, max(1, int(step_s * MODEL_FS))):
                    F.append(T.model_feature_vector(blk[s:s + n_win].astype(np.float32), "bandpass",
                                                    "level", False, MODEL_FS, cals[p]))
                    y.append(r.label); per.append(p)
            continue
        for k in range(repeats):
            order = [gest[i] for i in rng.permutation(len(gest))]
            st = LS.build_stream(order, rest, rng=rng, person=p)
            xs, ys, gs = stream_windows(st, window_s, step_s, theta, ignore[0], ignore[1])
            for x, lab in zip(xs, ys):
                F.append(T.model_feature_vector(x, "bandpass", "level", False, MODEL_FS, cals[p]))
                y.append(lab); per.append(p)
    return np.asarray(F, dtype=np.float32), np.asarray(y, dtype=object), np.asarray(per, dtype=object)


def fit_vote(F, y, n_trees=250, seed=0):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    labels = sorted(set(y.tolist()))
    yi = np.asarray([labels.index(v) for v in y])
    ms = [ExtraTreesClassifier(n_estimators=n_trees, class_weight="balanced", n_jobs=-1,
                               random_state=seed).fit(F, yi),
          RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=3, class_weight="balanced",
                                 n_jobs=-1, random_state=seed + 1).fit(F, yi)]
    for m in ms:
        m.n_jobs = 1
    return MeanProba(ms), labels


# ------------------------------------------------------------------------------- live-like inference
class SimPredictor:
    """Same path as LivePredictor.predict (resample -> calibrate -> features -> vote), no smoothing."""

    def __init__(self, model, labels, window_s, cal):
        self.model, self.labels, self.window_s, self.cal = model, labels, window_s, cal
        self.n = int(round(window_s * MODEL_FS))

    def window_seconds(self):
        return self.window_s

    def probs(self, emg, t):
        blk = T.resample_uniform(emg, t, self.n)
        f = T.model_feature_vector(blk, "bandpass", "level", False, MODEL_FS, self.cal)[None, :]
        return np.asarray(self.model.predict_proba(f), dtype=float)[0]


def stream_probs(pred, stream, step=0.15):
    times, P = [], []
    clock = pred.window_s
    T_ = stream.t
    while clock <= stream.duration:
        m = (T_ <= clock) & (T_ > clock - pred.window_s)
        if m.sum() >= 4:
            times.append(clock)
            P.append(pred.probs(stream.emg[m], T_[m]))
        clock += step
    return np.array(times), np.vstack(P)


def held_streams(held, train_recs, rng_seed=5, per_stream=24):
    """One stitched stream per person from HELD-OUT clips (UP/DOWN keep their real context)."""
    out = {}
    for p in PEOPLE:
        rp = [r for r in held if r.person_id == p and r.label != "REST"]
        rest = [r for r in held if r.person_id == p and r.label == "REST"] or \
               [r for r in held if r.label == "REST"]
        if not rp:
            continue
        rng = np.random.default_rng(rng_seed)
        order = [rp[i] for i in rng.permutation(len(rp))][:per_stream]
        out[p] = LS.build_stream(order, rest, rng=rng, person=p)
    return out
