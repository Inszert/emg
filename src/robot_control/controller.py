"""controller.py -- glues source, classifier, gate, arm and robot link together."""
from __future__ import annotations

import collections
import json
import math
import os
import threading
import time

import numpy as np

from arm import ArmModel
from calibrator import Calibrator
from engine import (unsure_reason, Gate, StickyDecoder, ManualSource, MyoSource, ReplaySource, init_emg_app,
                    make_classifier)
from recordings import RecordingStore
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
                       else ManualSource(rc, self.cfg) if rc.SOURCE == "manual"
                       else MyoSource(rc, self.cfg))
        self.gate = Gate(rc)
        self.decoder = StickyDecoder(rc)
        self.arm = ArmModel(rc)
        self.link = RobotLink(rc)
        self.calib = Calibrator(rc, self.cfg, self.source, self.classifier)
        self._calib_auto = bool(rc.CALIBRATE_AT_START)
        want_robot = rc.TARGET in ("real", "both", "auto")
        self.use_robot = want_robot
        en = rc.ACTIONS_ENABLED_AT_START
        self.enabled = (not want_robot) if en is None else bool(en)
        self.synced = not want_robot       # real robot: wait for its first pose
        self.sync_note = ""
        self.recognition = True            # gesture recognition ON/OFF (buttons always work)
        self._reconnecting = {"robot": False, "armband": False}
        self._home_asked = 0.0             # when HOME ROBOT was pressed (0 = not waiting)
        self._home_seen = False

        self.status = "starting"
        self.error = ""
        self.last = None                  # last classifier Result
        self.last_answer_t = 0.0
        self.effective = "REST"           # label after the confidence check
        self.unsure = ""                  # why the last answer was UNSURE ("" = trusted / layer off)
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
        # recordings: command sequences you can play back in order
        self.recordings = RecordingStore()
        self.rec_active = False
        self.rec_steps = []
        self.rec_start = None
        self.play_state = None             # {"name", "steps", "start", "i", "loop", "next"}
        self.hold_label = None             # a TEST button is being HELD (smooth mode)
        self._smooth = None                # {"label", "t0", "row"} while a gesture drives the arm
        self._smooth_gap = None            # when the armband gesture last dropped out (None = held)
        self._stop_wait = None             # time.time() of a "stop" sent to the real robot, until
                                           # a status that is newer than it has arrived

    # -- smooth mode: the arm moves while the gesture is held ------------------
    @property
    def smooth(self):
        return bool(getattr(self.rc, "SMOOTH_MODE", False))

    def set_smooth(self, on: bool):
        self._smooth_end()
        import robot_settings as RS
        RS.snapshot_defaults(self.rc)
        RS.switch_mode(self.rc, "smooth" if on else "step")   # the mode's own gate numbers
        self.gate.to_rest(time.perf_counter())
        self._log_row("-", 0.0, "SMOOTH mode " + (
            f"ON: the arm moves while a gesture is held (confidence >= {self.rc.MIN_CONFIDENCE:g}, "
            f"{self.rc.STABLE_PREDICTIONS} answers, gap {getattr(self.rc, 'SMOOTH_GAP_S', 0):g} s)"
            if on else "OFF: steps"))

    def set_unsure(self, on: bool):
        self.rc.UNSURE_ENABLED = bool(on)
        self.unsure = ""
        self.gate.to_rest(time.perf_counter())
        self._log_row("-", 0.0, "UNSURE " + ("ON: unclear answers do nothing and are shown as UNSURE"
                                              if on else "OFF"))

    def _has_move(self, label):
        a = self.rc.GESTURE_ACTIONS.get(label) or {}
        return any(a.get(k) for k in ("base_deg", "reach_mm", "z_mm"))

    def hold_button(self, label):
        """A TEST button went DOWN. Smooth mode: move while it is held; gestures without a
        movement (open / close ...) just run once."""
        if self.play_state:
            self.stop_play("stopped: you gave a command")
        if not self._has_move(label):
            self.trigger(label)
            return
        self.hold_label = label

    def release_button(self):
        self.hold_label = None
        if self._smooth is not None and self.smooth:
            self._smooth_end()              # letting go of a button is deliberate: stop at once

    def _can_drive(self):
        return self.enabled or self.sim_only

    def _smooth_step(self, label, dt, now):
        """One tick of continuous movement for the held gesture `label`."""
        action = self.rc.GESTURE_ACTIONS.get(label) or {}
        if self._smooth is None or self._smooth["label"] != label:
            # A -> B directly: the arm keeps going, nothing is stopped between the two gestures
            self._smooth_end(continuing=self._smooth is not None)
            self._smooth = {"label": label, "t0": now, "row": self._log_row(
                label, self._conf(), "smooth: moving while held ..." if self._can_drive()
                else "actions OFF - not executed")}
        if not self._can_drive() or self._stop_wait is not None:
            return
        lead = float(getattr(self.rc, "SMOOTH_MAX_LEAD_MM", 30.0))
        if self.arm.live and self.arm.lead_mm() > lead:
            return                          # the real arm has not caught up: wait for it
        if self.arm.nudge(action, dt, self.rc.SMOOTH_SPEED):
            self._push_pose()               # throttled to 10 Hz in the link

    def _smooth_end(self, continuing=False):
        """The held gesture is over. `continuing`: another gesture takes over at once, so the
        robot is NOT stopped and the target is NOT pulled back to the robot's pose; it just
        carries on in the new gesture's direction. Only when nothing follows does the real
        arm stop where it is."""
        s, self._smooth = self._smooth, None
        self._smooth_gap = None
        if not s:
            return
        held = time.perf_counter() - s["t0"]
        stopped = False
        if (not continuing and self._can_drive() and self.use_robot and self.enabled and self.arm.live
                and self.link.state == "connected" and self.link.pose is not None
                and self.arm.lead_mm() > 2.0):
            # The real arm is still on its way to a target that is ahead of it. Let go of the
            # gesture = stop HERE: abort what is queued and take the arm's real pose as the
            # target, instead of letting it run on to where the target had got to.
            # The pose the helper last reported can be up to 0.1 s older than the stop and
            # adopting it would send the arm BACK. So nothing is pushed until a newer status
            # arrives (_finish_stop, from tick), and only then is the target set to the pose.
            self.link.command("stop")
            self._stop_wait = time.time()
            stopped = True
        if s["row"] is not None:
            t = self.arm.target
            s["row"]["action"] = (f"smooth: held {held:.1f} s -> base {t['base']:.0f}°, "
                                  f"reach {t['reach']:.0f}, z {t['z']:.0f} mm"
                                  + ("  (robot stopped where it was)" if stopped else ""))
        if self._can_drive() and not continuing and not stopped:
            self._push_pose(force=True)     # the final target, now
        if self.rec_active and held >= 0.05 and self._can_drive():
            self.rec_steps.append({"gesture": s["label"], "hold": round(held, 2)})

    # -- recordings ------------------------------------------------------
    def start_recording(self):
        if self.play_state:
            self.stop_play()
        self.rec_active, self.rec_steps = True, []
        self.rec_start = {k: round(float(v), 2) for k, v in self.arm.target.items()}
        self._log_row("-", 0.0, "RECORDING started - give the commands now")

    def stop_recording(self, name=""):
        """Stop and save. Returns the saved name, or None when nothing was recorded."""
        self.rec_active = False
        if not self.rec_steps:
            self._log_row("-", 0.0, "recording discarded (no commands)")
            return None
        saved = self.recordings.save(name, self.rec_steps, self.rec_start)
        self._log_row("-", 0.0, f"recording '{saved}' saved: {len(self.rec_steps)} commands")
        self.rec_steps = []
        return saved

    def discard_recording(self):
        self.rec_active, self.rec_steps = False, []
        self._log_row("-", 0.0, "recording discarded")

    def play(self, name, loop=False):
        rec = self.recordings.get(name)
        if not rec or not rec["steps"]:
            return False
        if self.rec_active:
            self.discard_recording()
        real = self.plays_on_real_robot
        self.play_state = {"name": name, "steps": list(rec["steps"]), "start": rec.get("start"),
                           "i": -1, "loop": bool(loop), "next": 0.0, "real": real}
        self._log_row("-", 0.0, f"PLAY '{name}': {len(rec['steps'])} commands"
                      + (" (loop)" if loop else "")
                      + ("  ON THE REAL ROBOT" if real else "  (simulation)"))
        return True

    @property
    def plays_on_real_robot(self):
        """A recording made in the simulation runs on the real arm when it is connected
        and ACTIONS are ON - the same steps, the same limits."""
        return bool(self.use_robot and self.link.state == "connected" and self.enabled)

    def start_distance(self, name):
        """How far (mm, roughly) the arm is from the recording's start pose now."""
        rec = self.recordings.get(name) or {}
        st = rec.get("start")
        if not st:
            return 0.0
        x0, y0, _ = self.arm.cartesian()
        th = math.radians(float(st["base"]))
        x1, y1 = float(st["reach"]) * math.cos(th), float(st["reach"]) * math.sin(th)
        return math.sqrt((x0 - x1) ** 2 + (y0 - y1) ** 2 + (self.arm.target["z"] - float(st["z"])) ** 2)

    def stop_play(self, why="stopped"):
        if self.play_state:
            self._log_row("-", 0.0, f"recording '{self.play_state['name']}' {why}")
        self.play_state = None

    def _settled(self):
        if self.use_robot and self.link.state == "connected" and (self.link.busy or self.link.homing):
            return False
        return self.arm.settled()

    def _tick_play(self, now, dt=0.05):
        ps = self.play_state
        if not ps:
            return
        if not self.enabled and not self.sim_only:
            self.stop_play("stopped: actions are OFF (enable them first)")
            return
        if ps.get("real") and not self.plays_on_real_robot:
            self.stop_play("stopped: the real robot is no longer connected / enabled")
            return
        h = ps.get("hold")
        if h:                                         # a recorded smooth move: keep moving
            if now >= h["end"]:
                ps["hold"] = None
                ps["i"] += 1
                self._push_pose(force=True)
                ps["next"] = now + float(getattr(self.rc, "PLAYBACK_PAUSE_S", 0.4))
            elif not (self.arm.live and self.arm.lead_mm() > float(
                    getattr(self.rc, "SMOOTH_MAX_LEAD_MM", 30.0))):
                if self.arm.nudge(h["action"], dt, self.rc.SMOOTH_SPEED):
                    self._push_pose()
            return
        if now < ps["next"] or not self._settled():
            return
        n = len(ps["steps"])
        if ps["i"] < 0:                               # first: go to the recorded start pose
            ps["i"] = 0
            st = ps.get("start")
            if st:
                lim = self.arm.limits
                new = {
                    "base": max(lim["base_deg"][0], min(lim["base_deg"][1], float(st["base"]))),
                    "reach": max(lim["reach_mm"][0], min(lim["reach_mm"][1], float(st["reach"]))),
                    "z": max(lim["z_mm"][0], min(lim["z_mm"][1], float(st["z"])))}
                bad = self.arm.joint_problems(new["base"], new["reach"], new["z"])
                if bad:                               # never send the robot to a pose it can't take
                    self.stop_play("stopped: its start pose is outside the joint limits (" + "; ".join(bad) + ")")
                    return
                self.arm.target.update(new)
                self._push_pose(force=True)
                self._log_row("-", 0.0, "recording: moving to the start pose")
            ps["next"] = now + 0.3
            return
        if ps["i"] >= n:
            if ps["loop"]:
                ps["i"] = -1
                ps["next"] = now + 0.5
            else:
                self.stop_play("finished")
            return
        step = ps["steps"][ps["i"]]
        label = "HOME" if step.get("home") else step.get("gesture", "?")
        action = {"home": True} if step.get("home") else (self.rc.GESTURE_ACTIONS.get(label) or {})
        if step.get("hold") and not step.get("home"):  # recorded in SMOOTH mode: move for that long
            ps["hold"] = {"end": now + float(step["hold"]), "action": action}
            self._log_row(label, 1.0, f"smooth {float(step['hold']):.1f} s  [{ps['name']} {ps['i'] + 1}/{n}]")
            return
        text = self.arm.apply(action)
        if "NOT switched" in text:                    # suction / gripper pause: try again soon
            ps["next"] = now + 0.4
            return
        self._push_pose(force=True)
        self._log_row(label, 1.0, f"{text}  [{ps['name']} {ps['i'] + 1}/{n}]")
        ps["i"] += 1
        ps["next"] = now + float(getattr(self.rc, "PLAYBACK_PAUSE_S", 0.4))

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
                if getattr(new, "needs_calibration", False):
                    self.error, self.status = "", "calibrate first"
        threading.Thread(target=work, daemon=True).start()

    # -- life cycle ------------------------------------------------------
    def start(self):
        ok, msg = self.classifier.start()
        self.model_text = msg
        if not ok:
            if getattr(self.classifier, "needs_calibration", False):
                self.status = "calibrate first"         # armband still connects; CALIBRATE works
            else:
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
        if on and self.use_robot and not self.can_enable_robot()[0]:
            self.enabled = False
            self.error = self.can_enable_robot()[1]
            return False
        self.error = ""
        self.enabled = bool(on)
        if on and self.use_robot:
            self._push_pose(force=True)
        return True

    def set_recognition(self, on: bool):
        """ON/OFF for the classifier's control of the robot. Off: no window is sent to the
        model, no answer counts, no gesture fires - the TEST buttons still work."""
        self.recognition = bool(on)
        if not on:
            self.gate.to_rest(time.perf_counter())
            self.effective = "REST"
            self.last = None
            self._log_row("-", 0.0, "gesture recognition switched OFF")
        else:
            self._log_row("-", 0.0, "gesture recognition switched ON")

    def reconnect_robot(self):
        """Close the helper and start it again, then reconnect (worker thread)."""
        if not self.use_robot or self._reconnecting["robot"]:
            return
        self._reconnecting["robot"] = True

        def work():
            try:
                old = self.link
                try:
                    old.close()
                except Exception:
                    pass
                from robot_link import RobotLink
                new = RobotLink(self.rc)
                self.link = new
                self.synced, self.sync_note = False, ""
                self._log_row("-", 0.0, "robot: reconnecting ...")
                new.connect()
            finally:
                self._reconnecting["robot"] = False
        threading.Thread(target=work, daemon=True).start()

    def reconnect_armband(self):
        if not hasattr(self.source, "reconnect") or self._reconnecting["armband"]:
            return
        self._reconnecting["armband"] = True

        def work():
            try:
                self.source.reconnect()
            except Exception as exc:
                self.error = f"armband reconnect failed: {exc}"
            finally:
                self._reconnecting["armband"] = False
        threading.Thread(target=work, daemon=True).start()

    @property
    def armband_missing(self):
        return hasattr(self.source, "reconnect") and not self.source.connected

    def can_enable_robot(self):
        """(ok, reason) -- the real arm moves only from a known, safe starting pose."""
        if not self.use_robot:
            return True, ""
        if self.link.state != "connected":
            return False, "robot link is not connected"
        if self.link.alarm:
            return False, "the robot reports an ALARM - clear it first"
        if not self.synced:
            return False, "waiting for the robot's pose"
        if self.sync_note:
            return False, self.sync_note
        return True, ""

    def trigger(self, label: str):
        """A TEST button: run this gesture's action now (no classifier needed)."""
        action = self.rc.GESTURE_ACTIONS.get(label) or {}
        self.gate.last_by_gesture[label] = time.perf_counter()
        self._row = self._log_row(label, 1.0, "(button) ...")
        self._execute(label, manual=True)

    def home_robot(self):
        """Run the robot's homing routine (the arm MOVES to its home position)."""
        if self.use_robot and self.link.state == "connected":
            self.enabled = False            # re-enable yourself once it has homed
            self.link.command("home")
            self._log_row("-", 0.0, "robot HOMING requested (actions switched off)")
            self.recheck_pose()
            self._home_asked, self._home_seen = time.perf_counter(), False
        else:                               # no robot: the picture goes home (START_POSE)
            self.home()
            self._log_row("-", 0.0, "HOME ROBOT: robot not connected - the simulated arm went home")

    def clear_robot_alarms(self):
        if self.use_robot and self.link.state == "connected":
            self.link.command("clear_alarms")

    def stop_robot(self):
        """Emergency software stop: abort the robot's queue and disable actions."""
        self.enabled = False
        if self.use_robot and self.link.state == "connected":
            self.link.command("stop")
        self._log_row("-", 0.0, "STOP")

    @property
    def can_calibrate(self):
        return (self.rc.SOURCE == "myo" and self.source.connected
                and (self.ready or bool(getattr(self.classifier, "needs_calibration", False))))

    def recommended_calibration(self):
        """(version, why) for the model(s) in use: the highest version any of them can use."""
        from calibrator import recommended_version
        try:
            from emg_app import zoo
            fam = self.rc.CLASSIFIER
            ids = list(self.cfg.SELECTED_ML if fam == "ml" else self.cfg.SELECTED_NN)
            ids = ids if getattr(self.cfg, "MODEL_SELECTION_ENABLED", False) else []
            best = None
            by = {e.id: e for e in zoo.list_entries()}
            for i in ids:
                if i in by:
                    r = recommended_version(by[i].meta)
                    best = r if best is None or r[0] > best[0] else best
            return best or (2, "V2 (supervised, several holds)")
        except Exception:
            return 2, "V2 (supervised, several holds)"

    def toggle_calibration(self):
        c = self.calib
        if c.active:
            c.cancel()
        elif self.can_calibrate:
            self.gate.to_rest(time.perf_counter())
            c.start()

    def home(self):
        if self.play_state:
            self.stop_play("stopped: HOME pressed")
        self.arm.apply({"home": True})
        self._push_pose(force=True)
        self._log_row("-", 0.0, "home (button)")
        if self.rec_active:
            self.rec_steps.append({"home": True})

    # -- one step ----------------------------------------------------------
    def tick(self, dt: float):
        rc, now = self.rc, time.perf_counter()
        cl = self.classifier
        self.arm.sim_free_grip = self.sim_only
        if cl.error:
            self.error, self.status = cl.error, "error"
        ready = bool(cl.ready)
        if ready and not self.ready:
            self.ready = True
            self.model_text = cl.description or self.model_text
        self._auto_link(now)
        self._sync_from_robot()
        # the picture follows the REAL arm while the link is live (also during homing)
        self.arm.live = bool(self.use_robot and self.link.fresh)
        if self.arm.live:
            p = self.link.pose
            self.arm.show_real(p[0], p[1], p[2])
        if self._calib_auto and self.can_calibrate:
            self._calib_auto = False
            self.toggle_calibration()
        if self.calib.active:
            self.calib.tick()
            self.status = "CALIBRATING"
            cl.poll()                       # drop answers, no gestures counted
            self.arm.animate(dt)
            return
        if ready and not self.recognition:
            self.status = "recognition OFF"
        elif ready and self.source.connected:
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
            if not res.answered or not self.recognition:
                continue                    # recognition OFF: answers are dropped
            if getattr(rc, "DECODER", "legacy") == "hmm" and res.raw_probabilities:
                res = self._decode(res)
            self.last, self.last_answer_t = res, now
            self.n_answers += 1
            self._rate_n += 1
            self.unsure = unsure_reason(res.probabilities, rc)
            self.effective = self.gate.feed(res.label, 0.0 if self.unsure else res.confidence,
                                            now, res.labels)
            self.strip.append((res.label, res.confidence, "UNSURE" if self.unsure else self.effective))
            self._plog(res, now)
            self._on_stable(res)
        if self.last is not None and now - self.last_answer_t > rc.PREDICTION_TIMEOUT_S:
            self.gate.to_rest(now)
            self.effective = "REST"
            self.unsure = ""
            self._on_stable(None)

        # SMOOTH mode: a held gesture (armband: the confirmed one; TEST button: while pressed)
        # moves the arm continuously and stops when it ends. Movement gestures then never
        # "fire" as steps; gripper / suction / HOME still fire once.
        active = None
        if self.smooth and not self.play_state:
            if self.hold_label:
                active = self.hold_label
            elif self.recognition and self.gate.stable != "REST" and self._has_move(self.gate.stable):
                active = self.gate.stable
        if active:
            self._smooth_gap = None
            self._smooth_step(active, dt, now)
            self.gate.armed = False
        elif self._smooth:
            # The decoder may drop to REST for a moment between two gestures. Wait
            # SMOOTH_GAP_S before treating that as "the gesture ended" (= stop the robot); the
            # target does not advance meanwhile. A TEST button release already ended it.
            if self._smooth_gap is None:
                self._smooth_gap = now
            if now - self._smooth_gap >= float(getattr(self.rc, "SMOOTH_GAP_S", 0.4)):
                self._smooth_end()
        fired = self.gate.fire(now) if self.recognition else None
        if fired and not self.play_state:             # a playing recording owns the arm
            if not (self.smooth and self._has_move(fired)):
                self._execute(fired)
        self._tick_play(now, dt)

        if now - self._rate_t >= 1.0:
            self.rate = self._rate_n / (now - self._rate_t)
            self._rate_t, self._rate_n = now, 0

        self._finish_stop()
        self.arm.animate(dt)
        self._push_pose()

    # -- internals ---------------------------------------------------------
    def _decode(self, res):
        """HMM filter over the raw per-window probabilities -> the answer the gate sees."""
        post = self.decoder.step(res.raw_probabilities, res.labels)
        i = int(np.argmax(post))
        import dataclasses
        return dataclasses.replace(res, label=res.labels[i], confidence=float(post[i]),
                                   probabilities=[float(x) for x in post])

    def _plog(self, res, now, fired=None):
        """One JSON line per classifier answer -> robot_control/logs/predictions_*.jsonl
        (what the model said, what the gate made of it). Off: LOG_PREDICTIONS = False."""
        if not getattr(self.rc, "LOG_PREDICTIONS", True):
            return
        try:
            if getattr(self, "_plog_fh", None) is None:
                folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
                os.makedirs(folder, exist_ok=True)
                self._plog_fh = open(os.path.join(
                    folder, time.strftime("predictions_%Y%m%d-%H%M%S.jsonl")),
                    "a", encoding="utf-8")
            probs = {l: round(float(p), 3) for l, p in zip(res.labels, res.probabilities)}
            self._plog_fh.write(json.dumps({
                "t": round(time.time(), 3), "family": res.family, "label": res.label,
                "conf": round(float(res.confidence), 3), "stable": self.gate.stable,
                "effective": self.effective, "unsure": self.unsure, "enabled": self.enabled,
                "probs": probs}) + "\n")
            self._plog_fh.flush()
        except OSError:
            self.rc.LOG_PREDICTIONS = False

    @property
    def sim_only(self):
        """TARGET "auto" and no robot connected: the picture runs on its own. Nothing
        it does here reaches the robot (_push_pose needs `enabled`, which needs a
        connected, synced link), and on connect it adopts the REAL pose."""
        return self.rc.TARGET == "auto" and self.link.state != "connected"

    def _auto_link(self, now):
        """TARGET "auto": keep the picture honest and (re)try the robot now and then."""
        if self.rc.TARGET != "auto":
            return
        if self.link.state != "connected":
            self.synced = False            # the next connection adopts the robot's pose
            self.sync_note = ""
            wait = float(getattr(self.rc, "AUTO_RECONNECT_S", 20.0))
            if (self.link.state == "error" and not self._reconnecting["robot"]
                    and now - getattr(self, "_auto_t", 0.0) >= wait):
                self._auto_t = now
                self.reconnect_robot()
        else:
            self._auto_t = now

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

    def _execute(self, label, manual=False):
        action = self.rc.GESTURE_ACTIONS.get(label) or {}
        if self.play_state and manual:
            self.stop_play("stopped: you gave a command")
        if not self.enabled and not self.sim_only:
            text = "actions OFF - not executed"
        else:
            text = self.arm.apply(action)
            if self.rec_active and "NOT switched" not in text:
                self.rec_steps.append({"gesture": label})
            if self.sim_only:
                text += "  (simulation - robot not connected)"
            self._push_pose(force=True)       # no-op unless the robot is armed
        if self._row is not None and self._row["label"] == label \
                and self._row["action"] in ("waiting...", "(button) ..."):
            self._row["action"] = text
        else:
            self._row = self._log_row(label, self._conf(), text)

    def _sync_from_robot(self):
        """The first pose the real robot reports becomes the arm's starting target."""
        if not self.use_robot or self.synced or not getattr(self.rc, "SYNC_FROM_ROBOT", True):
            if self.use_robot and not self.synced:
                self.synced = True
            return
        pose = self.link.pose
        if pose is None or self.link.state != "connected":
            return
        if self._home_asked:                 # never adopt a pose while the arm is homing
            if self.link.homing:
                self._home_seen = True
                return
            if not self._home_seen and time.perf_counter() - self._home_asked < 3.0:
                return                       # the helper has not started homing yet
            self._home_asked = 0.0
        self.arm.sync_to(pose[0], pose[1], pose[2])
        self.synced = True
        bad = self.arm.outside_limits()
        self.sync_note = ("the robot's pose is outside LIMITS: " + "; ".join(bad)
                          + ". Move it inside by hand / HOME ROBOT, or widen LIMITS "
                            "in robot_config.py") if bad else ""
        self._log_row("-", 0.0, f"robot pose x{pose[0]:.0f} y{pose[1]:.0f} z{pose[2]:.0f} adopted"
                      + (" (OUTSIDE LIMITS)" if bad else ""))

    def recheck_pose(self):
        """Re-read the robot's pose into the target (after moving it by hand / homing)."""
        self.synced = False
        self.sync_note = ""

    def _finish_stop(self):
        """After a smooth-mode "stop": once the helper has reported a pose measured AFTER the
        stop (its status comes every 0.1 s, so within ~0.15 s), adopt it as the target."""
        if self._stop_wait is None:
            return
        l = self.link
        if (l.state == "connected" and l.pose is not None
                and l.last_status > self._stop_wait + 0.12) or time.time() - self._stop_wait > 1.0:
            self._stop_wait = None
            if l.pose is not None:
                self.arm.sync_to(l.pose[0], l.pose[1], l.pose[2])
            self._push_pose(force=True)

    def _push_pose(self, force=False):
        if self._stop_wait is not None:
            return                           # holding still until the stopped pose is known
        if self.use_robot and self.enabled:
            if self.link.alarm:
                self.enabled = False
                self.error = "robot ALARM - actions switched off"
                return
            self.link.send_pose(self.arm, force)

    @property
    def robot_state(self):
        """(kind, text) for the big status badge over the arm picture.
        kind: off | stale | alarm | homing | moving | ok"""
        if not self.use_robot:
            return "off", "SIMULATION ONLY - no robot connected"
        l = self.link
        if l.state != "connected":
            if self.rc.TARGET == "auto":
                return "off", (f"SIMULATION - robot not connected ({l.state}); it is used "
                               "automatically as soon as it connects")
            return "stale", f"ROBOT NOT CONNECTED ({l.state}) - the picture is only the target"
        if not l.fresh:
            return "stale", "NO LIVE DATA from the robot - the picture may be out of date"
        if l.alarm:
            return "alarm", "ROBOT ALARM - moves are stopped (CLEAR ALARM after fixing the cause)"
        if l.homing:
            return "homing", "HOMING - the robot is moving to its home position (no alarm)"
        if l.busy:
            return "moving", "ROBOT MOVING - live pose (no alarm)"
        return "ok", "ROBOT OK - live pose, no alarm"

    @property
    def link_text(self):
        if not self.use_robot:
            return "robot: not used (simulation)"
        l = self.link
        txt = f"robot: {l.state} {l.message}".strip()
        if l.state == "connected":
            if l.pose:
                txt += (f"   real pose x{l.pose[0]:.0f} y{l.pose[1]:.0f} z{l.pose[2]:.0f}"
                        f"   homed: {'yes' if l.homed else 'NO'}")
            if l.alarm:
                txt += "   ALARM!"
            if self.sync_note:
                txt += "   | " + self.sync_note
        return txt
