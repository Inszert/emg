"""
calibrator.py -- guided per-wearer calibration, the recorder's way, in two versions.

V1  (the quick sweep, unchanged)   REST, then ONE take per gesture. SAVE builds the record with
    calibration_from_gesture_captures (per channel: the loudest 95th percentile over the gestures).

V2  (supervised, 2026-12-04)       REST, then every gesture REPS times (3 by default), interleaved.
    SAVE runs emg_app.calibration_v2.fit in a background thread (~20-35 s): robust steady levels
    matched to the training templates, then a refinement against the classifier that is
    actually in use, scored on every window of every hold, and a leave-one-hold-out check. If V2
    is not at least as good as V1 built from the same holds, V1's numbers are saved instead and the
    reason is shown. The record has the same shape as V1's, so nothing downstream changes.

Every take is started by YOU, shows the live level of every channel before and during the take,
and is judged the moment it ends (the recorder's own quality rules). RETAKE any take, or move on.

Non-blocking: the controller calls tick(); the dialog calls take / retake / accept / save / cancel.
"""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np


def base_label(key: str) -> str:
    return key.split("#", 1)[0]


class Calibrator:
    def __init__(self, rc, cfg, source, classifier):
        self.rc, self.cfg = rc, cfg
        self.source, self.classifier = source, classifier
        self.active = False
        self.state = "idle"       # idle | prepare | capture | review | finish | optimize
        self.version = int(getattr(cfg, "CALIBRATION_VERSION_DEFAULT", 1))
        self.reps = int(getattr(cfg, "CALIBRATION_V2_REPS", 3))
        self.steps = []           # step keys: "REST", "FIST" (V1) or "FIST#2" (V2)
        self.i = 0
        self.takes = {}           # key -> {"block", "t", "q", "ok", "note"}
        self.seconds_left = 0.0
        self.result = ""
        self.result_ok = None
        self.profiles = None      # training profiles for the band-orientation check
        self.orientation = None   # latest emg_app.band_check.check_orientation()
        self.templates = None     # class templates for V2 (loaded in a thread)
        self.live = None          # per-channel level right now (np array)
        self.progress = 0.0       # V2 optimisation 0..1
        self.v2 = None            # the last V2 fit result (dict)
        self._t0 = 0.0
        self._dur = 0.0

    # -- setup -----------------------------------------------------------
    def gestures(self):
        names = (self.rc.CALIBRATION_GESTURES
                 or getattr(self.cfg, "CALIBRATION_GESTURES", None)
                 or [g for g in self.cfg.GESTURES if g != "REST"])
        return [g for g in names if g != "REST"]

    def build_steps(self):
        if self.version == 2:
            steps = ["REST"]
            for r in range(1, int(self.reps) + 1):
                steps += [f"{g}#{r}" for g in self.gestures()]
            return steps
        return ["REST"] + self.gestures()

    def configure(self, version=None, reps=None):
        """Change V1/V2 or the number of repetitions; throws the takes away (new plan)."""
        if not self.active or self.state in ("prepare", "capture", "optimize"):
            return
        if version is not None:
            self.version = 2 if int(version) == 2 else 1
        if reps is not None:
            self.reps = max(2, min(8, int(reps)))
        self.steps = self.build_steps()
        self.i, self.takes = 0, {}
        self.state = "idle"
        self.result, self.result_ok = "", None

    @property
    def rest_limit(self):
        return float(self.cfg.CALIBRATION_MAX_REST_LEVEL)

    @property
    def alert(self):
        """Text to show in red when the band looks worn differently than when the
        training data was recorded ("" = nothing to say)."""
        o = self.orientation
        return o["message"] if o and o["status"] in ("wrong", "unclear") else ""

    def _data_root(self):
        return os.path.join(self.cfg.PROJECT_DIR, self.cfg.DATA_FOLDER)

    def _load_profiles(self):
        def work():
            try:
                from emg_app import band_check
                self.profiles = band_check.reference_profiles(
                    self._data_root(), self.cfg.PERSON_ID) or {}
            except Exception:
                self.profiles = {}
        threading.Thread(target=work, daemon=True).start()

    def _load_templates(self):
        def work():
            try:
                from emg_app import calibration_v2
                self.templates = calibration_v2.class_templates(self._data_root()) or {}
            except Exception:
                self.templates = {}
        threading.Thread(target=work, daemon=True).start()

    def _check_band(self):
        """Re-judge the band's orientation from every usable take so far."""
        if not self.profiles:
            return
        try:
            from emg_app import band_check
            per = {}
            for k, t in self.takes.items():
                if k == "REST" or not t.get("ok") or t.get("levels") is None:
                    continue
                per.setdefault(base_label(k), []).append(np.asarray(t["levels"], float))
            levels = {g: np.median(np.vstack(v), axis=0) for g, v in per.items()}
            self.orientation = band_check.check_orientation(levels, self.profiles)
        except Exception:
            self.orientation = None

    def start(self, version=None, reps=None):
        self.orientation = None
        if self.profiles is None:
            self._load_profiles()
        if self.templates is None:
            self._load_templates()
        if version is not None:
            self.version = 2 if int(version) == 2 else 1
        if reps is not None:
            self.reps = max(2, min(8, int(reps)))
        self.steps = self.build_steps()
        self.i, self.takes = 0, {}
        self.result, self.result_ok, self.v2 = "", None, None
        self.progress = 0.0
        self.state, self.active = "idle", True

    @property
    def key(self):
        return self.steps[self.i] if self.i < len(self.steps) else ""

    @property
    def label(self):
        return base_label(self.key)

    @property
    def rep_text(self):
        k = self.key
        if "#" in k:
            return f"  (repeat {k.split('#', 1)[1]} of {self.reps})"
        return ""

    def seconds_for(self, key):
        c = self.cfg
        lab = base_label(key)
        if lab == "REST":
            return float(c.CALIBRATION_REST_SECONDS)
        if self.version == 2:
            return float(getattr(c, "CALIBRATION_V2_HOLD_SECONDS", 3.0))
        return float(c.CALIBRATION_GESTURE_SECONDS)

    def instruction(self):
        lab = self.label
        if self.state == "optimize":
            return "optimising the calibration for the classifier ..."
        if self.state == "finish":
            return "all takes done - SAVE the calibration"
        if lab == "REST":
            return "RELAX your hand and arm completely"
        try:
            cue = self.cfg.gesture_cue(lab)
        except Exception:
            cue = ""
        how = ("do it the way you would to control the robot" if self.version == 2
               else "hold it firmly")
        return f"{lab}: {how}" + self.rep_text + (f"  ({cue})" if cue else "")

    # -- user actions ------------------------------------------------------
    def take(self):
        """Start (or redo) the current take."""
        if not self.active or self.state not in ("idle", "review"):
            return
        self.takes.pop(self.key, None)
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
        if self.state == "optimize":          # the fit is running: let it finish and save
            return
        self.active = False
        self.state = "idle"
        self.result, self.result_ok = f"calibration {why}", False

    # -- save ----------------------------------------------------------------
    def save(self):
        if self.state == "optimize":
            return False
        rest = self.takes.get("REST")
        if not rest:
            self.result, self.result_ok = "REST take is missing", False
            return False
        if self.version == 2:
            return self._save_v2()
        return self._save_v1()

    def _rate(self):
        try:
            return self.source.acq.stats().get("rate")
        except Exception:
            return None

    def _save_v1(self):
        from emg_app import calibration as cal
        cfg = self.cfg
        rest = self.takes["REST"]
        blocks = {k: v["block"] for k, v in self.takes.items() if k != "REST"}
        try:
            record = cal.calibration_from_gesture_captures(
                rest["block"], blocks, person_id=cfg.PERSON_ID, fs=self._rate(),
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
        msg = (f"calibrated {cfg.PERSON_ID} (V1) from "
               f"{len(sweep.get('gestures', []))} gesture(s)")
        if sweep.get("rejected"):
            msg += "; too weak, ignored: " + ", ".join(sweep["rejected"])
        if self.alert:
            msg += "   !! WARNING: " + self.alert
        self.result, self.result_ok = msg, True
        self.classifier.reload_calibration()
        return True

    # V2 -------------------------------------------------------------------
    def _scorer(self):
        """The classifier in use as a (features -> probabilities) function, or None."""
        from emg_app import calibration_v2 as V2
        pred = getattr(self.classifier, "pred", None)            # MLClassifier
        if pred is not None and getattr(pred, "model", None) is not None \
                and hasattr(pred.model, "predict_proba"):
            return V2.Scorer(pred.model.predict_proba, list(pred.labels),
                             adapt=(pred._adapt_features if getattr(pred, "adapts", False)
                                    else None)), float(pred.window_seconds())
        return None, 1.0

    def _save_v2(self):
        holds = {}
        for k, t in self.takes.items():
            if k == "REST":
                continue
            if not t.get("ok"):
                continue                      # a too-weak hold is evidence of nothing
            holds.setdefault(base_label(k), []).append((t["block"], t["t"]))
        holds = {g: v for g, v in holds.items() if v}
        if not holds:
            self.result, self.result_ok = "no usable gesture holds", False
            return False
        self.state, self.progress = "optimize", 0.0
        self.result, self.result_ok = "", None
        threading.Thread(target=self._fit_v2, args=(holds,), daemon=True).start()
        return True

    def _fit_v2(self, holds):
        from emg_app import calibration as cal
        from emg_app import calibration_v2 as V2
        cfg = self.cfg
        try:
            scorer, window_s = self._scorer()
            t0 = time.time()
            while self.templates is None and time.time() - t0 < 30:
                time.sleep(0.2)
            res = V2.fit(self.takes["REST"]["block"], holds, scorer,
                         templates=self.templates or None,
                         time_budget=float(getattr(cfg, "CALIBRATION_V2_SECONDS", 20.0)),
                         progress=lambda f: setattr(self, "progress", float(f)),
                         window_s=window_s)
            self.v2 = res
            record = V2.make_record(res, person_id=cfg.PERSON_ID, fs=self._rate())
            ok, problems = cal.validate_calibration(record)
            if not ok:                                   # V2 numbers unusable: fall back to V1's
                res["accept"], res["reason"] = False, "V2 record refused: " + "; ".join(problems)
                res["ref"] = res["ref_v1"]
                record = V2.make_record(res, person_id=cfg.PERSON_ID, fs=self._rate())
            cal.save_calibration(record, cfg.DATA_FOLDER, cfg.PERSON_ID)
            self._write_report(res)
        except ValueError as exc:
            self.result, self.result_ok = f"NOT saved: {exc}", False
            self.active, self.state = False, "idle"
            return
        except Exception as exc:
            self.result, self.result_ok = f"calibration error: {type(exc).__name__}: {exc}", False
            self.active, self.state = False, "idle"
            return
        self.active, self.state, self.progress = False, "idle", 1.0
        self.result, self.result_ok = self._v2_message(res), True
        self.classifier.reload_calibration()

    def _v2_message(self, res):
        cfg = self.cfg
        sc = res["scores_in_sample"]
        parts = [f"calibrated {cfg.PERSON_ID} (V2, {res['n_holds']} holds, {res['seconds']:.0f} s)"]
        if "loho" in res:
            parts.append(f"held-out holds: V2 {res['loho']['v2'] * 100:.0f}% vs V1 {res['loho']['v1'] * 100:.0f}%")
        if sc["b"]["acc"] is not None:
            parts.append(f"all windows: V2 {sc['b']['acc'] * 100:.0f}% vs V1 {sc['v1']['acc'] * 100:.0f}%")
        msg = "; ".join(parts)
        msg += ("   | USED: V2" if res["accept"] else f"   | USED: V1 numbers - {res['reason']}")
        if self.alert:
            msg += "   !! WARNING: " + self.alert
        return msg

    def _write_report(self, res):
        """Everything the HTML report / a later look needs, next to the calibration."""
        try:
            path = os.path.join(self._data_root(), self.cfg.PERSON_ID, "calibration_v2_report.json")
            slim = {k: v for k, v in res.items() if k != "medians"}
            slim["medians"] = res.get("medians")
            slim["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
            slim["steps"] = list(self.steps)
            with open(path + ".partial", "w", encoding="utf-8") as fh:
                json.dump(slim, fh, indent=1)
            os.replace(path + ".partial", path)
        except Exception:
            pass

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
                self._dur = self.seconds_for(self.key)
        elif self.state == "capture":
            self.seconds_left = max(0.0, self._dur - (now - self._t0))
            if now - self._t0 >= self._dur:
                emg, t = self.source.window(self._dur)
                self._judge(np.asarray(emg, float), np.asarray(t, float))
        else:
            self.seconds_left = 0.0

    def _judge(self, block, t=None):
        from emg_app import calibration as cal
        key = self.key
        lab = base_label(key)
        if lab == "REST":
            q = cal.calibration_rest_quality(block)
            ok = bool(q["ok"])
            warn = q.get("alert", "")
            note = q["reason"] or warn or (
                f"rest looks fine: loudest CH{q['loud_channel']} at "
                f"{q['level']:.0f} counts")
            self.takes[key] = {"block": block, "t": t, "q": q, "ok": ok,
                               "warn": bool(warn), "note": note,
                               "levels": q.get("levels")}
        else:
            rest = self.takes.get("REST")
            rl = rest["levels"] if rest else None
            q = cal.calibration_capture_quality(block, rl)
            note = q["reason"] or (f"ok: peak CH{q['peak_channel']}, "
                                   f"{q['contrast']:.1f}x rest")
            self.takes[key] = {"block": block, "t": t, "q": q, "ok": bool(q["ok"]),
                               "warn": False, "note": note,
                               "levels": q.get("levels")}
            self._check_band()
            if self.alert:
                self.takes[key]["note"] += "   ! BAND ORIENTATION - see the red text"
        self.state = "review"

    def step_rows(self):
        """For the dialog: one dict per step."""
        rows = []
        for k, key in enumerate(self.steps):
            t = self.takes.get(key)
            if t is None:
                st, note = ("current" if k == self.i and self.state != "finish"
                            else "todo"), ""
            else:
                st = "ok" if (t["ok"] and not t["warn"]) else (
                    "warn" if t["ok"] else "bad")
                note = t["note"]
            label = key.replace("#", " #") if "#" in key else key
            rows.append({"label": label, "state": st, "note": note, "index": k})
        return rows
