"""
live_sim.py -- replay recordings as one continuous armband stream through the REAL live path
(LivePredictor + robot_control Gate) and measure what the robot would do.

    * latency   : label onset -> the gate's stable answer is the right gesture
    * release   : label end   -> the gate is back to REST
    * phantoms  : wrong non-REST gesture shown / FIRED around an event (the robot moves)
    * stray     : a gesture fired during a REST gap

Why not simply score windows: the trainers never saw a rest->gesture transition window (they
use only the labelled span), so transitions are exactly where live answers go wrong.

Streams are stitched from saved clips: REST gap + clip + REST gap ...  UP / DOWN clips carry
~0.3 s of real context before/after the label, other clips are cut from takes (no context):
for those a 0.25 s linear ramp from/to the rest level is synthesised (flagged in the result).

Used as a module (tools/live_sim_experiments.py, the report) and from the command line:
    python tools/live_sim.py                 # baseline numbers of the live setup
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (SRC, os.path.join(SRC, "robot_control")):
    if p not in sys.path:
        sys.path.insert(0, p)


# ----------------------------------------------------------------------------- streams
@dataclass
class Event:
    label: str
    t_start: float          # label window start (stream seconds)
    t_end: float
    real_context: bool      # True: the clip carried its own pre/post context
    rec_uid: str = ""


@dataclass
class Stream:
    emg: np.ndarray
    t: np.ndarray
    events: List[Event]
    person: str = ""

    @property
    def duration(self):
        return float(self.t[-1])


def _rest_pool(recs, person):
    return [r for r in recs if r.label == "REST" and r.person_id == person]


def build_stream(gesture_recs, rest_recs, rest_gap=1.6, ramp_s=0.25, rng=None, person=""):
    """gesture_recs: list of Recording in the order to play. A REST gap precedes each."""
    rng = rng or np.random.default_rng(0)
    chunks_e, chunks_t, events = [], [], []
    clock = 0.0
    rest_level = None

    def add(emg, tvec):
        nonlocal clock
        tr = np.asarray(tvec, dtype=np.float64) - float(tvec[0])
        dt = float(np.median(np.diff(tr))) if len(tr) > 1 else 0.02
        chunks_e.append(np.asarray(emg, dtype=np.float64))
        chunks_t.append(tr + clock)
        start = clock
        clock = float(tr[-1] + clock + dt)
        return start, tr

    def rest_chunk(seconds):
        nonlocal rest_level
        r = rest_recs[int(rng.integers(len(rest_recs)))]
        n = max(8, int(seconds * r.fs))
        a = int(rng.integers(0, max(1, r.n_samples - n)))
        seg = r.emg[a:a + n]
        add(seg, r.t_rel[a:a + n])
        rest_level = np.median(seg, axis=0)

    rest_chunk(rest_gap)
    for rec in gesture_recs:
        rest_chunk(rest_gap)
        emg = np.array(rec.emg, dtype=np.float64)
        real_ctx = rec.label_start_index > 3 and rec.label_end_index < rec.n_samples - 3
        if not real_ctx:                                     # synthesise the ramps
            k = max(2, int(ramp_s * rec.fs))
            w = np.linspace(0.0, 1.0, k)[:, None]
            emg[:k] = rest_level + (emg[:k] - rest_level) * w
            nxt = np.median(rest_recs[0].emg, axis=0)
            emg[-k:] = nxt + (emg[-k:] - nxt) * w[::-1]
        t0, tr = add(emg, rec.t_rel)
        a = t0 + float(tr[int(rec.label_start_index)])
        b = t0 + float(tr[min(int(rec.label_end_index), len(tr)) - 1])
        events.append(Event(rec.label, a, b, bool(real_ctx), rec.uid))
    rest_chunk(rest_gap)
    return Stream(np.vstack(chunks_e), np.concatenate(chunks_t), events, person)


# ----------------------------------------------------------------------------- model pass
def raw_probabilities(pred, stream: Stream, step=0.15, window_s=None):
    """Run the live predictor on every step of the stream (as the live loop does) and return
    (times, P [steps x classes] UNSMOOTHED, labels)."""
    window_s = float(window_s or pred.window_seconds())
    times, P = [], []
    T = stream.t
    clock = window_s
    while clock <= stream.duration:
        m = (T <= clock) & (T > clock - window_s * 1.0)
        if m.sum() >= 4:
            pred.history.clear()
            pred.prob_history.clear()
            r = pred.predict(stream.emg[m], T[m])
            if r is not None:
                times.append(clock)
                P.append(np.asarray(r.raw_probabilities, dtype=float))
        clock += step
    return np.array(times), np.vstack(P), list(pred.labels)


# ----------------------------------------------------------------------------- decoders
def moving_average(P, n):
    out = np.empty_like(P)
    for i in range(len(P)):
        out[i] = P[max(0, i - n + 1):i + 1].mean(0)
    return out


# ----------------------------------------------------------------------------- scoring
@dataclass
class Score:
    events: int = 0
    correct_fire: int = 0
    wrong_fire: int = 0          # fires of a gesture other than the event's, near the event
    stray_fire: int = 0          # fires far from any event (in a REST gap)
    latency: List[float] = field(default_factory=list)       # label start -> stable correct
    first_fire: List[float] = field(default_factory=list)    # label start -> first correct fire
    release: List[float] = field(default_factory=list)       # label end -> stable REST
    phantom_s: float = 0.0       # seconds a WRONG non-REST gesture was the stable answer
    missed: int = 0
    wrong_shown_s: float = 0.0   # seconds the (decoded) answer showed a WRONG non-REST gesture
    wrong_runs: int = 0          # distinct wrong-gesture runs shown
    per_event: List[dict] = field(default_factory=list)

    def summary(self):
        f = lambda v: (float(np.median(v)) if len(v) else float("nan"))
        p = lambda v, q: (float(np.percentile(v, q)) if len(v) else float("nan"))
        return {
            "events": self.events,
            "hit%": 100.0 * (self.events - self.missed) / max(1, self.events),
            "latency_med": f(self.latency), "latency_p90": p(self.latency, 90),
            "first_fire_med": f(self.first_fire),
            "release_med": f(self.release),
            "wrong_fire/event": self.wrong_fire / max(1, self.events),
            "stray_fire/event": self.stray_fire / max(1, self.events),
            "phantom_s/event": self.phantom_s / max(1, self.events),
            "wrong_shown_s/event": self.wrong_shown_s / max(1, self.events),
            "wrong_runs/event": self.wrong_runs / max(1, self.events),
        }


def run_gate(rc, times, labels_eff, conf, known):
    """Feed (effective label, confidence) per step to the real Gate. Returns stable[], fires[]"""
    from engine import Gate
    g = Gate(rc)
    stable, fires = [], []
    for t, lab, c in zip(times, labels_eff, conf):
        g.feed(lab, c, t, known)
        stable.append(g.stable)
        f = g.fire(t)
        if f:
            fires.append((t, f))
    return stable, fires


def score_stream(stream: Stream, times, stable, fires, pre=0.6, post=2.0, shown=None):
    """`shown` = decoded label per step BEFORE the gate (what a display would show)."""
    sc = Score()
    used = set()
    for ev in stream.events:
        sc.events += 1
        w0, w1 = ev.t_start - pre, ev.t_end + post
        # latency: first step >= start with stable == label, that is not undone before label end
        lat = None
        for t, s in zip(times, stable):
            if t >= ev.t_start - 0.0 and s == ev.label:
                lat = t - ev.t_start
                break
        if lat is None or lat > (ev.t_end - ev.t_start) + 0.5:
            sc.missed += 1
            lat = None
        else:
            sc.latency.append(lat)
        ff = [t for t, f in fires if f == ev.label and ev.t_start - 0.2 <= t <= ev.t_end + 0.5]
        if ff:
            sc.first_fire.append(ff[0] - ev.t_start)
            sc.correct_fire += 1
        wf = [(t, f) for t, f in fires if w0 <= t <= w1 and f != ev.label]
        sc.wrong_fire += len(wf)
        for i, (t, f) in enumerate(fires):
            if w0 <= t <= w1:
                used.add(i)
        # wrong stable answer time inside the window
        dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.15
        sc.phantom_s += dt * sum(1 for t, s in zip(times, stable)
                                 if w0 <= t <= w1 and s not in ("REST", ev.label))
        rel = None
        for t, s in zip(times, stable):
            if t >= ev.t_end and s == "REST":
                rel = t - ev.t_end
                break
        if rel is not None:
            sc.release.append(rel)
        if shown is not None:
            run = None
            for t, s_ in zip(times, shown):
                if w0 <= t <= w1 and s_ not in ("REST", ev.label):
                    sc.wrong_shown_s += dt
                    if run != s_:
                        sc.wrong_runs += 1
                    run = s_
                else:
                    run = None
        sc.per_event.append({"label": ev.label, "latency": lat, "wrong": [f for _, f in wf]})
    sc.stray_fire = sum(1 for i in range(len(fires)) if i not in used)
    return sc


def load_world(person="Dano", stage="raw"):
    import emg_dataset_tool as T
    recs = T.load_dataset(os.path.join(SRC, "datasets"), stage=stage)
    return recs


def baseline(person="Dano", n_events=24, seed=3, hold_last=None):
    import robot_config as rc
    import engine as E
    from emg_app.prediction import LivePredictor
    cfg = E.init_emg_app(rc)
    pred = LivePredictor()
    assert pred.load(), pred.status
    recs = load_world(person)
    rng = np.random.default_rng(seed)
    rest = _rest_pool(recs, person)
    pool = [r for r in recs if r.person_id == person and r.label != "REST"]
    order = list(rng.permutation(len(pool))[:n_events])
    stream = build_stream([pool[i] for i in order], rest, rng=rng, person=person)
    t0 = time.time()
    times, P, labels = raw_probabilities(pred, stream, step=cfg.PREDICTION_INTERVAL_MS / 1000.0)
    print(f"stream {stream.duration:.0f} s, {len(stream.events)} events, model pass {time.time()-t0:.0f} s")
    for name, n in (("moving avg 5 (live now)", 5), ("raw, no smoothing", 1), ("moving avg 3", 3)):
        Ps = moving_average(P, n)
        idx = Ps.argmax(1)
        eff = [labels[i] if Ps[k, i] >= rc.MIN_CONFIDENCE else "REST" for k, i in enumerate(idx)]
        conf = Ps.max(1)
        stable, fires = run_gate(rc, times, eff, conf, labels)
        s = score_stream(stream, times, stable, fires).summary()
        print(name.ljust(26), {k: round(v, 2) for k, v in s.items()})
    return stream, times, P, labels


if __name__ == "__main__":
    baseline()
