"""
engine.py -- signal source, classifier wrappers, gesture gate.

Everything about the SIGNAL is delegated to emg_app, the same code the EMG
recorder (emg_dataset_tool.py) runs:
    restore_settings() / restore_gesture_setup()   the saved app settings
    MyoAcquisition                                 the armband driver + ring buffer
    latest_model_window()                          the newest window of signal
    LivePredictor (ml) / NeuralEngine (nn)         resampling, calibration,
                                                   features, models, smoothing,
                                                   class mask -- all theirs
This file only decides WHEN a recognised gesture counts and what to do with it.
"""
from __future__ import annotations

import collections
import glob
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


# -----------------------------------------------------------------------------
#  Same startup as the EMG recorder
# -----------------------------------------------------------------------------
def init_emg_app(rc, overrides_note: list = None):
    """Restore the recorder's saved settings, then apply this config's choices."""
    from emg_app import config as cfg
    from emg_app.gestures import restore_gesture_setup
    from emg_app.settings_store import restore_settings
    restore_gesture_setup()          # custom gesture set, if any, as in the app
    restore_settings()               # filters / smoothing / selection / person
    if rc.PERSON_ID:
        cfg.PERSON_ID = rc.PERSON_ID
    if rc.INTERVAL_MS:
        cfg.PREDICTION_INTERVAL_MS = int(rc.INTERVAL_MS)
        cfg.NN_INTERVAL_MS = int(rc.INTERVAL_MS)
    return cfg


def _apply_model_choice(cfg, family: str, choice):
    """Return an explicit file path or None. May set cfg.SELECTED_*."""
    if choice in (None, "app"):
        return None
    if isinstance(choice, (list, tuple)):
        ids = [str(c) for c in choice]
        cfg.MODEL_SELECTION_ENABLED = True
        if family == "ml":
            cfg.SELECTED_ML = ids
        else:
            cfg.SELECTED_NN = ids
        return None
    path = str(choice)
    return path if os.path.isabs(path) else os.path.join(cfg.PROJECT_DIR, path)


def list_models(cfg=None):
    from emg_app import zoo
    selected = {"ml": set(), "nn": set()}
    for fam in ("ml", "nn"):
        selected[fam] = {e.id for e in zoo.selected_entries(fam)}
    rows = []
    for e in zoo.list_entries():
        acc = e.window_acc
        rows.append((e.family, e.id, e.name, "" if acc is None else f"{acc * 100:.1f}%",
                     e.id in selected[e.family], e.exists))
    return rows


# -----------------------------------------------------------------------------
#  Results
# -----------------------------------------------------------------------------
@dataclass
class Result:
    label: str
    confidence: float
    probabilities: List[float]
    labels: List[str]
    answered: bool = True
    family: str = "ml"
    t: float = field(default_factory=time.time)
    raw_probabilities: Optional[List[float]] = None    # this window alone (before smoothing)


def _result(p, family):
    return Result(label=str(p.label), confidence=float(p.confidence),
                  probabilities=[float(x) for x in p.probabilities],
                  labels=list(p.labels), answered=bool(getattr(p, "answered", True)),
                  family=family,
                  raw_probabilities=[float(x) for x in
                                     (getattr(p, "raw_probabilities", None) or p.probabilities)])


# -----------------------------------------------------------------------------
#  Sources
# -----------------------------------------------------------------------------
class MyoSource:
    kind = "myo"

    def __init__(self, rc, cfg):
        from emg_app.acquisition import MyoAcquisition
        from emg_app.prediction import latest_model_window
        self._window = latest_model_window
        self.log = collections.deque(maxlen=60)
        self.state = "starting"
        self.rc_port = rc.MYO_PORT
        self.acq = MyoAcquisition(port=rc.MYO_PORT, on_state=self._on_state,
                                  on_log=lambda t: self.log.append(str(t)))

    def _on_state(self, state, message=""):
        self.state = str(state)
        self.log.append(f"{state} {message}".strip())

    def start(self):
        self.acq.start()
        return True

    @property
    def connected(self) -> bool:
        return bool(self.acq.connected)

    @property
    def status(self) -> str:
        if self.connected:
            r = self.acq.stats().get("rate") or 0
            return f"Myo connected, {r:.0f} Hz"
        return f"Myo: {self.state}"

    def window(self, seconds):
        return self._window(self.acq, seconds)

    def stop(self):
        self.acq.stop()

    def reconnect(self):
        """Throw the driver away and scan for the armband again (blocking: run it on a
        worker thread). A dead MyoRaw cannot be reused - CLAUDE.md section 3."""
        from emg_app.acquisition import MyoAcquisition
        try:
            self.acq.stop()
        except Exception:
            pass
        self.log.append("reconnecting: scanning for the armband again ...")
        self.state = "starting"
        self.acq = MyoAcquisition(port=self.rc_port, on_state=self._on_state,
                                  on_log=lambda t: self.log.append(str(t)))
        self.acq.start()


class ReplaySource:
    """Plays saved recordings back in real time through the SAME window path."""
    kind = "replay"

    def __init__(self, rc, cfg):
        self.rc = rc
        self.sequence = list(rc.REPLAY_SEQUENCE)
        base = os.path.join(cfg.PROJECT_DIR, "datasets", rc.REPLAY_PERSON,
                            rc.REPLAY_SESSION)
        chunks_e, chunks_t, marks = [], [], []
        t0 = 0.0
        for label in self.sequence:
            files = sorted(glob.glob(os.path.join(base, label, "*_raw.npz")))
            if not files:
                raise RuntimeError(f"no recording for {label} in {base}")
            d = np.load(files[0], allow_pickle=True)
            emg = np.asarray(d["emg"], dtype=np.float64)
            tr = np.asarray(d["t_rel"], dtype=np.float64)
            tr = tr - tr[0]
            keep = tr <= 3.0                      # first 3 s of each take
            emg, tr = emg[keep], tr[keep]
            chunks_e.append(emg)
            chunks_t.append(tr + t0)
            marks.append((t0, t0 + tr[-1], label))
            t0 += tr[-1] + (tr[1] - tr[0] if len(tr) > 1 else 0.02)
        self.emg = np.concatenate(chunks_e)
        self.t = np.concatenate(chunks_t)
        self.marks = marks
        self.total = float(t0)
        self._start = None
        self.state = "replay"

    def start(self):
        self._start = time.perf_counter()
        return True

    @property
    def connected(self) -> bool:
        return True

    def _now(self):
        return (time.perf_counter() - self._start) % self.total

    @property
    def truth(self) -> str:
        n = self._now()
        for a, b, lab in self.marks:
            if a <= n <= b + 0.02:
                return lab
        return ""

    @property
    def status(self) -> str:
        return f"replay: playing {self.truth or '...'}"

    def window(self, seconds):
        n = self._now()
        m = (self.t <= n) & (self.t >= n - seconds)
        return self.emg[m], self.t[m]

    def stop(self):
        pass


class ManualSource:
    """No signal at all: the robot is driven by the TEST buttons / code only."""
    kind = "manual"

    def __init__(self, rc, cfg):
        self.log = collections.deque(maxlen=10)
        self.state = "manual"

    def start(self):
        return True

    connected = True
    status = "manual mode - use the TEST GESTURE buttons"

    def window(self, seconds):
        return np.zeros((0, 8)), np.zeros(0)

    def stop(self):
        pass


# -----------------------------------------------------------------------------
#  Classifiers
# -----------------------------------------------------------------------------
class NullClassifier:
    """Manual mode: nothing is classified."""
    family = "none"
    labels: List[str] = []
    window_s = 0.5
    description = "manual mode (no classifier)"
    error = ""
    ready = True
    calibration_note = ""

    def start(self):
        return True, self.description

    def submit(self, emg, t):
        pass

    def poll(self):
        return []

    def reload_calibration(self):
        pass

    def stop(self):
        pass


class MLClassifier:
    family = "ml"

    def __init__(self, rc, cfg):
        from emg_app.prediction import LivePredictor
        path = _apply_model_choice(cfg, "ml", rc.ML_MODELS)
        self.pred = LivePredictor(path) if path else LivePredictor()
        self.labels: List[str] = []
        self.window_s = 0.2
        self.description = ""
        self._lock = threading.Lock()
        self._job = None
        self._out = collections.deque(maxlen=16)
        self._stop = False
        self._wake = threading.Event()
        self._thread = None
        self._busy = threading.Lock()
        self.error = ""

    @property
    def calibration_note(self):
        return self.pred.calibration_note or self.pred.calibration_mode

    def reload_calibration(self):
        """Re-read datasets/<person>/calibration.json (model reload, in a thread)."""
        def work():
            with self._busy:
                self.pred.load()
                self.pred.reset()
        threading.Thread(target=work, daemon=True).start()

    def start(self):
        if not self.pred.load():
            return False, f"ML model not loaded: {self.pred.status}"
        self.labels = list(self.pred.labels)
        self.window_s = float(self.pred.window_seconds())
        self.description = self.pred.describe()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True, self.description

    @property
    def ready(self):
        return self.pred.ready

    def submit(self, emg, t):
        with self._lock:
            self._job = (emg, t)
        self._wake.set()

    def _run(self):
        while not self._stop:
            self._wake.wait(0.5)
            self._wake.clear()
            with self._lock:
                job, self._job = self._job, None
            if job is None:
                continue
            try:
                with self._busy:
                    p = self.pred.predict(*job)
            except Exception as exc:                       # keep the loop alive
                self.error = f"{type(exc).__name__}: {exc}"
                continue
            if p is not None:
                self._out.append(_result(p, "ml"))

    def poll(self):
        out = []
        while self._out:
            out.append(self._out.popleft())
        return out

    def stop(self):
        self._stop = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=3)


class NNClassifier:
    family = "nn"

    def __init__(self, rc, cfg):
        from emg_app.neural import NeuralEngine
        path = _apply_model_choice(cfg, "nn", rc.NN_MODELS)
        self.cfg = cfg
        self.engine = NeuralEngine(path) if path else NeuralEngine()
        self.labels: List[str] = []
        self.window_s = 0.7
        self.description = ""
        self.error = ""
        self._t_end = 0.0

    @property
    def needs_calibration(self):
        """The net waits for the wearer's calibration (e.g. V3 templates): the armband and the
        CALIBRATE window must still work, and the net starts after SAVE."""
        e = self.engine
        return bool(getattr(e, "needs_calibration", False)) and not e.running

    def start(self):
        e = self.engine
        if not e.start():
            return False, f"neural net not started: {e.status}"
        self._t_end = time.perf_counter() + float(self.cfg.NN_START_TIMEOUT_S)
        return True, "starting neural net worker..."

    @property
    def ready(self):
        e = self.engine
        if e.state in ("error", "stopped"):
            self.error = e.status
            return False
        if not e.ready:
            e.poll()
        if e.ready and not self.labels:
            self.labels = list(e.labels)
            self.window_s = float(e.window_s)
            self.description = e.describe()
        return e.ready

    @property
    def calibration_note(self):
        return self.engine.calibration_note or self.engine.calibration_mode

    def reload_calibration(self):
        e = self.engine
        if e.needs_calibration and not e.running:
            e.state = "idle"        # it was waiting for this calibration: start the worker now
            if e.start():
                self._t_end = time.perf_counter() + float(self.cfg.NN_START_TIMEOUT_S)
            return
        e.reload_calibration()      # also hands a V3-input net its new templates
        e.reset()

    def submit(self, emg, t):
        self.engine.submit(emg, t)

    def poll(self):
        out = [_result(p, "nn") for p in self.engine.poll()]
        if self.engine.state == "error":
            self.error = self.engine.status
        return out

    def stop(self):
        self.engine.stop()


def make_classifier(kind, rc, cfg):
    if getattr(rc, "SOURCE", "") == "manual":
        return NullClassifier()
    return NNClassifier(rc, cfg) if kind == "nn" else MLClassifier(rc, cfg)


# -----------------------------------------------------------------------------
#  Gate: "when does a recognised gesture count?"
# -----------------------------------------------------------------------------
def unsure_reason(probs, rc) -> str:
    """"" when the answer can be trusted, else why not (UNSURE layer; see robot_config.UNSURE_*)."""
    if not getattr(rc, "UNSURE_ENABLED", False) or not probs or len(probs) < 2:
        return ""
    p = np.asarray(probs, dtype=float)
    s = np.sort(p)
    margin = float(s[-1] - s[-2])
    tot = float(p.sum()) or 1.0
    q = p / tot
    ent = float(-(q * np.log(q + 1e-12)).sum() / np.log(len(q)))
    if margin < float(rc.UNSURE_MIN_MARGIN):
        return f"top two gestures close (margin {margin:.2f} < {rc.UNSURE_MIN_MARGIN:g})"
    if ent > float(rc.UNSURE_MAX_ENTROPY):
        return f"answer smeared over gestures (entropy {ent:.2f} > {rc.UNSURE_MAX_ENTROPY:g})"
    return ""


class Gate:
    """
    low confidence -> REST;  a gesture counts once it has been answered
    STABLE_PREDICTIONS times in a row AND stayed above MIN_CONFIDENCE for
    CONFIRM_S seconds. A counted gesture fires once the cooldown has passed
    and the SAME gesture has waited SAME_GESTURE_WAIT_S since it last fired;
    it repeats every REPEAT_S while held (if set).
    """

    def __init__(self, rc):
        self.rc = rc
        self.cur = "REST"            # last raw (confidence-checked) answer
        self.count = 0
        self.run_start = 0.0         # when the current run of `cur` began
        self.stable = "REST"
        self.armed = False
        self.cool_until = 0.0
        self.last_fire = 0.0
        self.last_by_gesture = {}

    def feed(self, label: str, conf: float, now: float, known) -> str:
        rc = self.rc
        eff = label if (label in known and conf >= rc.MIN_CONFIDENCE) else "REST"
        if eff == self.cur:
            self.count += 1
        else:
            self.cur, self.count, self.run_start = eff, 1, now
        confirm = float(getattr(rc, "CONFIRM_S", 0.0) or 0.0)
        if (self.count >= rc.STABLE_PREDICTIONS
                and now - self.run_start >= confirm and eff != self.stable):
            self.stable = eff
            self.armed = True
        elif eff == "REST" and eff != self.stable and self.count >= 1:
            pass
        return eff

    def confirming(self, now: float) -> float:
        """Seconds the current non-REST run has lasted (for the window)."""
        return 0.0 if self.cur == "REST" or self.cur == self.stable else now - self.run_start

    def to_rest(self, now):
        self.feed("REST", 1.0, now, ("REST",))

    def wait_left(self, label, now):
        wait = float(getattr(self.rc, "SAME_GESTURE_WAIT_S", 0.0) or 0.0)
        last = self.last_by_gesture.get(label)
        return 0.0 if last is None else max(0.0, last + wait - now)

    def fire(self, now: float) -> Optional[str]:
        """The gesture whose action should run now, else None."""
        rc = self.rc
        g = self.stable
        if g == "REST" or not rc.GESTURE_ACTIONS.get(g)                 or g in getattr(rc, "BUTTON_ONLY", ()):
            self.armed = False
            return None
        if now < self.cool_until or self.wait_left(g, now) > 0:
            return None
        again = (rc.REPEAT_S is not None and not self.armed
                 and now - self.last_fire >= rc.REPEAT_S)
        if self.armed or again:
            self.armed = False
            self.last_fire = now
            self.last_by_gesture[g] = now
            self.cool_until = now + rc.COOLDOWN_S
            return g
        return None

    def cooldown_left(self, now):
        return max(0.0, self.cool_until - now)


# -----------------------------------------------------------------------------
#  Decoder: sticky HMM forward filter over the per-window probabilities
# -----------------------------------------------------------------------------
class StickyDecoder:
    """
    Replaces "average the last 5 answers" (+ the gate counting 3 more answers).

    The state is the gesture being performed. Each new window's probability vector is
    the likelihood; the transition matrix says a gesture tends to continue (STAY), may
    drop to REST quickly (TO_REST) and only rarely jumps straight to another gesture
    (EPS). So

      * evidence accumulates across windows (no single window can flip the answer) --
        a transition window that "looks like" a wrong gesture for one or two steps is
        outvoted instead of shown;
      * there is no fixed 0.75 s averaging lag: a clear new gesture takes over as soon as
        its likelihood beats the (small) prior of switching;
      * leaving a gesture for REST is cheap, so the robot stops repeating promptly.

    Measured on held-out recordings (tools/live_sim*.py, doc/ROBOT_CONTROL_V3_REPORT).
    """

    def __init__(self, rc):
        self.rc = rc
        self.labels = None
        self.b = None
        self.Tm = None

    def reset(self):
        self.b = None

    def _build(self, labels):
        rc = self.rc
        k = len(labels)
        stay = float(getattr(rc, "HMM_STAY", 0.95))
        to_rest = float(getattr(rc, "HMM_TO_REST", 0.25))
        eps = float(getattr(rc, "HMM_SWITCH", 0.01))
        rest_stay = float(getattr(rc, "HMM_REST_STAY", 0.93))
        r = labels.index("REST") if "REST" in labels else None
        Tm = np.zeros((k, k))
        for i in range(k):
            if i == r or r is None:
                Tm[i, :] = (1 - rest_stay) / max(1, k - 1)
                Tm[i, i] = rest_stay
            else:
                Tm[i, :] = eps
                Tm[i, i] = stay
                Tm[i, r] = to_rest
                Tm[i] /= Tm[i].sum()
        self.labels, self.Tm = list(labels), Tm
        self.b = np.full(k, 1.0 / k)

    def step(self, probs, labels):
        """-> posterior over `labels` (np.array)."""
        if self.labels != list(labels) or self.b is None or len(self.b) != len(probs):
            self._build(labels)
        p = np.clip(np.asarray(probs, dtype=float), 1e-3, None)
        b = (self.Tm.T @ self.b) * p
        self.b = b / b.sum()
        return self.b
