"""
calibrator.py -- guided per-wearer calibration, the recorder's way.

REST first, then one take per gesture. Every take is started by YOU, shows the
live level of every channel before and during the take, and is judged the
moment it ends (emg_app.calibration.calibration_rest_quality /
calibration_capture_quality -- the recorder's own rules). You can RETAKE any
take, or move on. At the end SAVE builds the record with
calibration_from_gesture_captures and writes datasets/<person>/calibration.json
(save_calibration refuses a record that would divide the signal by noise); the
classifier then re-reads it, so the next answer is on the new scale.

Non-blocking: the controller calls tick(); the dialog calls take / retake /
accept / save / cancel.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np


class Calibrator:
    def __init__(self, rc, cfg, source, classifier):
        self.rc, self.cfg = rc, cfg
        self.source, self.classifier = source, classifier
        self.active = False
        self.state = "idle"       # idle | prepare | capture | review | finish
        self.steps = []           # labels, REST first
        self.i = 0
        self.takes = {}           # label -> {"block", "q", "ok", "note"}
        self.seconds_left = 0.0
        self.result = ""
        self.result_ok = None
        self.profiles = None      # training profiles for the band-orientation check
        self.orientation = None   # latest emg_app.band_check.check_orientation()
        self.live = None          # per-channel level right now (np array)
        self._t0 = 0.0
        self._dur = 0.0

    # -- setup -----------------------------------------------------------
    def gestures(self):
        names = (self.rc.CALIBRATION_GESTURES
                 or getattr(self.cfg, "CALIBRATION_GESTURES", None)
                 or [g for g in self.cfg.GESTURES if g != "REST"])
        return [g for g in names if g != "REST"]

    @property
    def rest_limit(self):
        return float(self.cfg.CALIBRATION_MAX_REST_LEVEL)

    @property
    def alert(self):
        """Text to show in red when the band looks worn differently than when the
        training data was recorded ("" = nothing to say)."""
        o = self.orientation
        return o["message"] if o and o["status"] in ("wrong", "unclear") else ""

    def _load_profiles(self):
        def work():
            try:
                from emg_app import band_check
                root = os.path.join(self.cfg.PROJECT_DIR, self.cfg.DATA_FOLDER)
                self.profiles = band_check.reference_profiles(
                    root, self.cfg.PERSON_ID) or {}
            except Exception:
                self.profiles = {}
        threading.Thread(target=work, daemon=True).start()

    def _check_band(self):
        """Re-judge the band's orientation from every usable take so far."""
        if not self.profiles:
            return
        try:
            from emg_app import band_check
            levels = {k: t["levels"] for k, t in self.takes.items()
                      if k != "REST" and t.get("ok") and t.get("levels") is not None}
            self.orientation = band_check.check_orientation(levels, self.profiles)
        except Exception:
            self.orientation = None

    def start(self):
        self.orientation = None
        if self.profiles is None:
            self._load_profiles()
        self.steps = ["REST"] + self.gestures()
        self.i, self.takes = 0, {}
        self.result, self.result_ok = "", None
        self.state, self.active = "idle", True

    @property
    def label(self):
        return self.steps[self.i] if self.i < len(self.steps) else ""

    def seconds_for(self, label):
        c = self.cfg
        return float(c.CALIBRATION_REST_SECONDS if label == "REST"
                     else c.CALIBRATION_GESTURE_SECONDS)

    def instruction(self):
        lab = self.label
        if self.state == "finish":
            return "all takes done - SAVE the calibration"
        if lab == "REST":
            return "RELAX your hand and arm completely"
        try:
            cue = self.cfg.gesture_cue(lab)
        except Exception:
            cue = ""
        return f"{lab}: hold it firmly" + (f"  ({cue})" if cue else "")

    # -- user actions ------------------------------------------------------
    def take(self):
        """Start (or redo) the current take."""
        if not self.active or self.state not in ("idle", "review"):
            return
        self.takes.pop(self.label, None)
        self.state = "prepare"
        self._t0 = time.perf_counter()
        self._dur = float(self.cfg.CALIBRATION_PREPARE_SECONDS)

    def accept(self):
        """Keep the reviewed take and go to the next one."""
        if self.state != "review":
            return
        self.i += 1
        self.state = "finish" if self.i >= len(self.steps) else "idle"

    def goto(self, index):
        """Jump to an earlier / later step (for a retake of a previous gesture)."""
        if self.active and self.state in ("idle", "review", "finish") \
                and 0 <= index < len(self.steps):
            self.i, self.state = index, "idle"

    def cancel(self, why="cancelled"):
        self.active = False
        self.state = "idle"
        self.result, self.result_ok = f"calibration {why}", False

    def save(self):
        from emg_app import calibration as cal
        cfg = self.cfg
        rest = self.takes.get("REST")
        if not rest:
            self.result, self.result_ok = "REST take is missing", False
            return False
        blocks = {k: v["block"] for k, v in self.takes.items() if k != "REST"}
        try:
            rate = None
            try:
                rate = self.source.acq.stats().get("rate")
            except Exception:
                pass
            record = cal.calibration_from_gesture_captures(
                rest["block"], blocks, person_id=cfg.PERSON_ID, fs=rate,
                source="robot_control_gesture_sweep")
            sweep = record.get("gesture_sweep", {})
            cal.save_calibration(record, cfg.DATA_FOLDER, cfg.PERSON_ID)
        except ValueError as exc:
            self.result, self.result_ok = f"NOT saved: {exc}", False
            return False
        except Exception as exc:
            self.result, self.result_ok = f"calibration error: {exc}", False
            return False
        self.active = False
        self.state = "idle"
        msg = (f"calibrated {cfg.PERSON_ID} from "
               f"{len(sweep.get('gestures', []))} gesture(s)")
        if sweep.get("rejected"):
            msg += "; too weak, ignored: " + ", ".join(sweep["rejected"])
        if self.alert:
            msg += "   !! WARNING: " + self.alert
        self.result, self.result_ok = msg, True
        self.classifier.reload_calibration()
        return True

    # -- per tick ----------------------------------------------------------
    def tick(self):
        if not self.active:
            return
        now = time.perf_counter()
        if not self.source.connected:
            return self.cancel("stopped: no armband signal")
        try:
            emg, _t = self.source.window(0.4)
            self.live = (np.mean(np.asarray(emg, float), axis=0)
                         if len(emg) else None)
        except Exception:
            self.live = None
        if self.state == "prepare":
            self.seconds_left = max(0.0, self._dur - (now - self._t0))
            if now - self._t0 >= self._dur:
                self.state, self._t0 = "capture", now
                self._dur = self.seconds_for(self.label)
        elif self.state == "capture":
            self.seconds_left = max(0.0, self._dur - (now - self._t0))
            if now - self._t0 >= self._dur:
                emg, _t = self.source.window(self._dur)
                self._judge(np.asarray(emg, float))
        else:
            self.seconds_left = 0.0

    def _judge(self, block):
        from emg_app import calibration as cal
        lab = self.label
        if lab == "REST":
            q = cal.calibration_rest_quality(block)
            ok = bool(q["ok"])
            warn = q.get("alert", "")
            note = q["reason"] or warn or (
                f"rest looks fine: loudest CH{q['loud_channel']} at "
                f"{q['level']:.0f} counts")
            self.takes[lab] = {"block": block, "q": q, "ok": ok,
                               "warn": bool(warn), "note": note,
                               "levels": q.get("levels")}
        else:
            rest = self.takes.get("REST")
            rl = rest["levels"] if rest else None
            q = cal.calibration_capture_quality(block, rl)
            note = q["reason"] or (f"ok: peak CH{q['peak_channel']}, "
                                   f"{q['contrast']:.1f}x rest")
            self.takes[lab] = {"block": block, "q": q, "ok": bool(q["ok"]),
                               "warn": False, "note": note,
                               "levels": q.get("levels")}
            self._check_band()
            if self.alert:
                self.takes[lab]["note"] += "   ! BAND ORIENTATION - see the red text"
        self.state = "review"

    def step_rows(self):
        """For the dialog: one dict per step."""
        rows = []
        for k, lab in enumerate(self.steps):
            t = self.takes.get(lab)
            if t is None:
                st, note = ("current" if k == self.i and self.state != "finish"
                            else "todo"), ""
            else:
                st = "ok" if (t["ok"] and not t["warn"]) else (
                    "warn" if t["ok"] else "bad")
                note = t["note"]
            rows.append({"label": lab, "state": st, "note": note, "index": k})
        return rows
