"""controller.py -- glues source, classifier, gate, arm and robot link together."""
from __future__ import annotations

import collections
import json
import os
import threading
import time

from arm import ArmModel
from calibrator import Calibrator
from engine import (Gate, MyoSource, ReplaySource, init_emg_app,
                    make_classifier)
from robot_link import RobotLink


SELECTION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "selection.json")


def _preload_ml_libs():
    """Import scikit-learn/joblib on the CALLING (main) thread.

    Switching NN -> ML in the MODELS window loads the model on a worker thread;
    that was the first sklearn import in the process and, while Qt was painting,
    crashed the whole app (access violation).  Importing once up front avoids it.
    """
    try:
        import joblib          # noqa: F401
        import sklearn         # noqa: F401
        import sklearn.ensemble, sklearn.neighbors, sklearn.svm       # noqa: F401
        import sklearn.discriminant_analysis, sklearn.linear_model    # noqa: F401
        import sklearn.pipeline, sklearn.preprocessing                # noqa: F401
    except Exception:
        pass


class Controller:
    def __init__(self, rc):
        self.rc = rc
        _preload_ml_libs()
        self.cfg = init_emg_app(rc)
        self._load_saved_selection()
        self.classifier = make_classifier(rc.CLASSIFIER, rc, self.cfg)
        self.source = (ReplaySource(rc, self.cfg) if rc.SOURCE == "replay"
                       else MyoSource(rc, self.cfg))
        self.gate = Gate(rc)
        self.arm = ArmModel(rc)
        self.link = RobotLink(rc)
        self.calib = Calibrator(rc, self.cfg, self.source, self.classifier)
        self._calib_auto = bool(rc.CALIBRATE_AT_START)
        want_robot = rc.TARGET in ("real", "both")
        self.use_robot = want_robot
        en = rc.ACTIONS_ENABLED_AT_START
        self.enabled = (not want_robot) if en is None else bool(en)

        self.status = "starting"
        self.error = ""
        self.last = None                  # last classifier Result
        self.last_answer_t = 0.0
        self.effective = "REST"           # label after the confidence check
        self.history = collections.deque(maxlen=int(rc.HISTORY_LENGTH))
        self.strip = collections.deque(maxlen=int(rc.STRIP_LENGTH))
        self.n_answers = 0
        self.rate = 0.0
        self._rate_t, self._rate_n = time.perf_counter(), 0
        self._next_submit = 0.0
        self._row = None
        self._prev_stable = "REST"
        self.model_text = ""
        self.ready = False
        self._link_thread = None

    # -- model selection -----------------------------------------------
    def _load_saved_selection(self):
        rc, cfg = self.rc, self.cfg
        if not getattr(rc, "USE_SAVED_SELECTION", True) or not os.path.isfile(SELECTION_FILE):
            return
        try:
            with open(SELECTION_FILE, encoding="utf-8") as fh:
                data = json.load(fh)
            fam, ids = data["family"], [str(i) for i in data["ids"]]
        except (OSError, ValueError, KeyError):
            return
        if fam not in ("ml", "nn") or not ids:
            return
        cfg.MODEL_SELECTION_ENABLED = True
        if fam == "ml":
            cfg.SELECTED_ML = ids
        else:
            cfg.SELECTED_NN = ids
        rc.CLASSIFIER = fam
        rc.ML_MODELS = rc.NN_MODELS = "app"
        self.saved_selection = (fam, ids)

    def apply_selection(self, family, ids, save=False):
        """Swap the classifier while running (models load in a thread)."""
        rc, cfg = self.rc, self.cfg
        if save:
            try:
                with open(SELECTION_FILE, "w", encoding="utf-8") as fh:
                    json.dump({"family": family, "ids": list(ids)}, fh, indent=1)
            except OSError as exc:
                self.error = f"could not save the selection: {exc}"
        cfg.MODEL_SELECTION_ENABLED = True
        if family == "ml":
            cfg.SELECTED_ML = list(ids)
        else:
            cfg.SELECTED_NN = list(ids)
        rc.CLASSIFIER = family
        rc.ML_MODELS = rc.NN_MODELS = "app"
        old = self.classifier
        self.ready, self.last, self.error = False, None, ""
        self.status = "loading models ..."
        self.strip.clear()
        self.gate.to_rest(time.perf_counter())
        self.calib.cancel("stopped: models changed") if self.calib.active else None
        new = make_classifier(family, rc, cfg)
        self.classifier = new
        self.calib.classifier = new

        def work():
            try:
                old.stop()
            except Exception:
                pass
            ok, msg = new.start()
            self.model_text = msg
            if not ok:
                self.error, self.status = msg, "error"
        threading.Thread(target=work, daemon=True).start()

    # -- life cycle ------------------------------------------------------
    def start(self):
        ok, msg = self.classifier.start()
        self.model_text = msg
        if not ok:
            self.error = msg
            self.status = "error"
            return False
        self.source.start()
        if self.use_robot:
            self._link_thread = threading.Thread(target=self.link.connect,
                                                 daemon=True)
            self._link_thread.start()
        self.status = "waiting for the model / signal"
        return True

    def stop(self):
        for part in (self.classifier, self.source):
            try:
                part.stop()
            except Exception:
                pass
        self.link.close()

    # -- user actions ----------------------------------------------------
    def set_enabled(self, on: bool):
        self.enabled = bool(on)

    @property
    def can_calibrate(self):
        return self.rc.SOURCE == "myo" and self.ready and self.source.connected

    def toggle_calibration(self):
        c = self.calib
        if c.active:
            c.cancel()
        elif self.can_calibrate:
            self.gate.to_rest(time.perf_counter())
            c.start()

    def home(self):
        self.arm.apply({"home": True})
        self._push_pose(force=True)
        self._log_row("-", 0.0, "home (button)")

    # -- one step ----------------------------------------------------------
    def tick(self, dt: float):
        rc, now = self.rc, time.perf_counter()
        cl = self.classifier
        if cl.error:
            self.error, self.status = cl.error, "error"
        ready = bool(cl.ready)
        if ready and not self.ready:
            self.ready = True
            self.model_text = cl.description or self.model_text
        if self._calib_auto and self.can_calibrate:
            self._calib_auto = False
            self.toggle_calibration()
        if self.calib.active:
            self.calib.tick()
            self.status = "CALIBRATING"
            cl.poll()                       # drop answers, no gestures counted
            self.arm.animate(dt)
            return
        if ready and self.source.connected:
            self.status = "running"
            interval = (self.cfg.NN_INTERVAL_MS if rc.CLASSIFIER == "nn"
                        else self.cfg.PREDICTION_INTERVAL_MS) / 1000.0
            if now >= self._next_submit:
                self._next_submit = now + interval
                emg, t = self.source.window(cl.window_s)
                if len(t) >= 4:
                    cl.submit(emg, t)
        elif ready:
            self.status = "waiting for the armband"

        for res in cl.poll():
            if not res.answered:
                continue
            self.last, self.last_answer_t = res, now
            self.n_answers += 1
            self._rate_n += 1
            self.effective = self.gate.feed(res.label, res.confidence, now,
                                            res.labels)
            self.strip.append((res.label, res.confidence, self.effective))
            self._on_stable(res)
        if self.last is not None and now - self.last_answer_t > rc.PREDICTION_TIMEOUT_S:
            self.gate.to_rest(now)
            self.effective = "REST"
            self._on_stable(None)

        fired = self.gate.fire(now)
        if fired:
            self._execute(fired)

        if now - self._rate_t >= 1.0:
            self.rate = self._rate_n / (now - self._rate_t)
            self._rate_t, self._rate_n = now, 0

        self.arm.animate(dt)
        self._push_pose()

    # -- internals ---------------------------------------------------------
    def _conf(self):
        return float(self.last.confidence) if self.last else 0.0

    def _on_stable(self, res):
        st = self.gate.stable
        if st != self._prev_stable:
            self._prev_stable = st
            self._row = None
            if st != "REST":
                self._row = self._log_row(st, self._conf(), "waiting...")

    def _log_row(self, label, conf, action):
        row = {"t": time.strftime("%H:%M:%S"), "label": label,
               "conf": conf, "action": action}
        self.history.appendleft(row)
        return row

    def _execute(self, label):
        action = self.rc.GESTURE_ACTIONS.get(label) or {}
        if not self.enabled:
            text = "actions OFF - not executed"
        else:
            text = self.arm.apply(action)
            self._push_pose(force=True)
        if self._row is not None and self._row["label"] == label \
                and self._row["action"] == "waiting...":
            self._row["action"] = text
        else:
            self._row = self._log_row(label, self._conf(), text)

    def _push_pose(self, force=False):
        if self.use_robot and self.enabled:
            self.link.send_pose(self.arm, force)

    @property
    def link_text(self):
        if not self.use_robot:
            return "robot: not used (simulation)"
        return f"robot: {self.link.state} {self.link.message}".strip()
