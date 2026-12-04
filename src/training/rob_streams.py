"""
rob_streams.py -- training windows that INCLUDE the rest->gesture->rest transitions.

The ordinary trainers cut windows only inside each recording's label span, so the model never sees a
window that is half rest and half gesture -- exactly what every live window looks like for the
first ~0.7 s of a gesture. Such a window then gets an arbitrary answer: the "phantom" gesture that
flashes up while a gesture starts. Here every person's recordings are stitched (REST gap + clip +
REST gap, with a 0.25 s ramp where the clip has no real context) into continuous streams and windows
are cut over the WHOLE stream. A window is labelled by how much of it is gesture:

    share == 0            -> REST
    share >= THETA        -> that gesture   (it is already mostly the gesture)
    0 < share < THETA     -> REST           (it is mostly rest: not yet)

Measured on held-out recordings (doc/ROBOT_CONTROL_V3_REPORT.html): time a WRONG gesture is shown
while a gesture starts fell from 0.26 s to 0.07 s per gesture with the same decoder, and with the
HMM decoder to 0.01 s.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, os.path.join(ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import emg_dataset_tool as T                                    # noqa: E402
import live_sim as LS                                           # noqa: E402

MODEL_FS = 60.0
THETA = 0.5


def stream_windows(stream, window_s, step_s, theta=THETA):
    """-> (raw windows list (n,8) float32 @60 Hz, labels list, uid list)."""
    fs = MODEL_FS
    n_win = int(round(window_s * fs))
    tt = np.arange(stream.t[0], stream.t[-1], 1.0 / fs)
    block = T.resample_uniform(stream.emg, stream.t, len(tt)).astype(np.float32)
    ind = np.zeros(len(tt))
    who = np.array([""] * len(tt), dtype=object)
    uid = np.array([""] * len(tt), dtype=object)
    for ev in stream.events:
        m = (tt >= ev.t_start) & (tt <= ev.t_end)
        ind[m] = 1.0
        who[m] = ev.label
        uid[m] = ev.rec_uid
    step = max(1, int(round(step_s * fs)))
    xs, ys, us = [], [], []
    for a in range(0, len(tt) - n_win + 1, step):
        g = float(ind[a:a + n_win].mean())
        if g == 0:
            lab, u = "REST", "rest"
        else:
            names = [s for s in who[a:a + n_win] if s]
            lab = max(set(names), key=names.count)
            u = max(set(x for x in uid[a:a + n_win] if x), key=list(uid[a:a + n_win]).count)
            if g < theta:
                lab = "REST"
        xs.append(block[a:a + n_win])
        ys.append(lab)
        us.append(u)
    return xs, ys, us


def person_streams(recs, person, window_s, step_s, repeats, seed=0, theta=THETA):
    rng = np.random.default_rng(seed + (abs(hash(person)) % 1000))
    rp = [r for r in recs if r.person_id == person]
    rest = [r for r in rp if r.label == "REST"]
    gest = [r for r in rp if r.label != "REST"]
    out = ([], [], [])
    if not rest or not gest:
        return out
    for _ in range(repeats):
        order = [gest[i] for i in rng.permutation(len(gest))]
        st = LS.build_stream(order, rest, rng=rng, person=person)
        xs, ys, us = stream_windows(st, window_s, step_s, theta)
        out[0].extend(xs); out[1].extend(ys); out[2].extend(us)
    return out


def build(recs, people, cal, window_s, step_s=0.15, repeats=3, seed=0, theta=THETA):
    """All people -> dict(W raw windows, y labels(str), persons, uid, cals)."""
    W, y, per, uid, cals = [], [], [], [], []
    for p in people:
        xs, ys, us = person_streams(recs, p, window_s, step_s, repeats, seed, theta)
        W.extend(xs); y.extend(ys); uid.extend([f"{p}|{u}" for u in us])
        per.extend([p] * len(xs)); cals.extend([cal.get(p)] * len(xs))
    return {"W": np.ascontiguousarray(np.asarray(W, dtype=np.float32)),
            "y_names": np.asarray(y, dtype=object),
            "persons": np.asarray(per, dtype=object),
            "uid": np.asarray(uid, dtype=object), "cals": cals}
