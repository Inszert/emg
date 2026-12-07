"""robot_control Calibrator V3 on a fake armband (recordings played back); the ON/OFF switch.
The classifier in use is the real deployed ML model (read only); everything is saved in a temp copy."""
import os, sys, time, shutil, tempfile
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "robot_control"))
import emg_dataset_tool as T
import robot_config as rc
import robot_settings as RS
from robot_control import engine as E
from robot_control.calibrator import Calibrator, MOVE_KEY

PASSED = FAILED = 0
def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond: PASSED += 1; print("  ok   ", name)
    else: FAILED += 1; print("  FAIL ", name, detail)

cfg = E.init_emg_app(rc)
cfg.PERSON_ID = "Dano"
cl = E.MLClassifier(rc, cfg); ok, msg = cl.start(); check("classifier loads", ok, msg)
while not cl.ready: time.sleep(0.2)
cl.reload_calibration = lambda: None

recs = [r for r in T.load_dataset(os.path.join(SRC, "datasets"), stage="raw") if r.person_id == "Dano"]
by = {}
for r in recs: by.setdefault(r.label, []).append(r)

class FakeSource:
    connected = True
    def __init__(self): self.cur = None; self.n = {}
    def stats(self): return {"rate": 50.0}
    def play(self, label):
        label = "REST" if label == MOVE_KEY else label       # the moving-at-rest step: any REST clip will do
        k = self.n.get(label, 0); self.n[label] = k + 1
        r = by[label][k % len(by[label])]
        a, b = int(r.label_start_index), int(r.label_end_index)
        self.cur = (r.emg[a:b].astype(float), (r.t_rel[a:b] - r.t_rel[a]))
    def window(self, seconds):
        if self.cur is None: return np.zeros((0, 8)), np.zeros(0)
        return self.cur

def run_all(cal, src, skip=()):
    for key in list(cal.steps):
        if key in skip: continue
        cal.goto(cal.steps.index(key))
        src.play(cal.label); cal.take()
        for _ in range(6): cal.tick()
        assert cal.state == "review", (cal.state, key)
        cal.accept()

tmp = tempfile.mkdtemp()
shutil.copytree(os.path.join(SRC, "datasets", "Dano"), os.path.join(tmp, "Dano"),
                ignore=shutil.ignore_patterns("session_*", "_*"))
cfg.DATA_FOLDER = tmp; cfg.PROJECT_DIR = SRC
cfg.CALIBRATION_PREPARE_SECONDS = 0.0; cfg.CALIBRATION_REST_SECONDS = 0.0
cfg.CALIBRATION_GESTURE_SECONDS = 0.0; cfg.CALIBRATION_V2_HOLD_SECONDS = 0.0
cfg.CALIBRATION_V2_SECONDS = 4.0; cfg.CALIBRATION_V3_MOTION_SECONDS = 0.0

# ---- the switch is OFF by default and then V3 does not exist ---------------------------------------
print("== switch OFF")
check("default: robot_config.CALIBRATION_V3 is False", rc.CALIBRATION_V3 is False)
check("default: emg config CALIBRATION_V3_ENABLED is False", cfg.CALIBRATION_V3_ENABLED is False)
src = FakeSource(); cal = Calibrator(rc, cfg, src, cl)
g = cal.gestures()
cal.start(version=3)
check("asking for V3 while OFF gives V2 (never a hidden V3)", cal.version == 2)
check("OFF: the plan is exactly V2's, no MOVE step", cal.steps == ["REST"] + [f"{x}#{r}" for r in (1, 2, 3) for x in g])
cal.start(version=1)
check("OFF: V1 plan unchanged", cal.steps == ["REST"] + g and cal.version == 1)
cal.start(version=2, reps=2)
check("OFF: V2 with 2 reps unchanged", len(cal.steps) == 1 + 2 * len(g) and MOVE_KEY not in cal.steps)

# ---- ON: the plan --------------------------------------------------------------------------------------
print("== switch ON")
cal.set_v3_enabled(True)
check("switch ON via the calibrator sets rc.CALIBRATION_V3", rc.CALIBRATION_V3 is True and cal.v3_enabled)
cal.start(version=3, reps=3)
check("V3 = V2's steps + MOVE AT REST", cal.version == 3 and cal.steps == ["REST"] + [f"{x}#{r}" for r in (1, 2, 3) for x in g] + [MOVE_KEY],
      cal.steps)
check("V3 needs at least 2 holds", (cal.configure(reps=1), cal.reps)[1] == 2)
cal.configure(reps=3)
check("V3 remembers its own reps; V2's number is untouched", cal.reps_v2 == 2 and cal.reps_v3 == 3)
check("the MOVE step lasts CALIBRATION_V3_MOTION_SECONDS", cal.seconds_for(MOVE_KEY) == 0.0)
cal.i = len(cal.steps) - 1
check("its instruction says relaxed hand + moving arm", "relaxed" in cal.instruction() and "swing" in cal.instruction())
cal.set_v3_enabled(False)
check("switching OFF while V3 is chosen falls back to V2", cal.version == 2 and MOVE_KEY not in cal.steps)
cal.set_v3_enabled(True)

# ---- full V3 run ---------------------------------------------------------------------------------------
print("== V3 run")
src = FakeSource(); cal = Calibrator(rc, cfg, src, cl); cal.start(version=3, reps=3)
run_all(cal, src)
check("every take judged, MOVE included", len(cal.takes) == len(cal.steps) and cal.takes[MOVE_KEY]["ok"])
cal.save()
t0 = time.time()
while cal.state == "optimize" and time.time() - t0 < 200: time.sleep(0.5)
check("V3 finished and saved", cal.state == "idle" and cal.result_ok, cal.result)
print("   ", cal.result[:400])
rec = T.load_calibration(tmp, "Dano")
check("record: V2 keys AND the v3 block", rec and rec.get("calibration_version") == 3 and "v3" in rec and "v2_accepted" in rec
      and T.validate_calibration(rec)[0] and T.validate_v3(rec)[0], str(rec)[:200] if rec else rec)
check("templates for REST and every gesture", set(rec["v3"]["templates"]) == set(g) | {"REST"}, list(rec["v3"]["templates"]))
check("V3 report written", os.path.exists(os.path.join(tmp, "Dano", "calibration_v3_report.json")))
check("V2 report still written", os.path.exists(os.path.join(tmp, "Dano", "calibration_v2_report.json")))
mr = rec["v3"].get("motion_rest")
check("motion check recorded (false-trigger number computed with the classifier in use, or a reason)",
      mr is not None and ("false_trigger" in mr or "skipped" in mr), mr)
if mr and "false_trigger" in mr:
    check("the false-trigger share is a number in [0, 1]", 0.0 <= mr["false_trigger"] <= 1.0, mr)
    check("the raw motion capture sits beside the calibration", os.path.exists(os.path.join(tmp, "Dano", "_calibration", "calibration_motion_rest.npz")))
check("the result message mentions V3", "V3" in cal.result)
check("an old level model is told the templates are unused", "not 'v3'" in cal.result or "NOT used" in cal.result, cal.result[-200:])

# ---- the MOVE step is optional, a weak hold drops its template only ------------------------------------
print("== skip + weak hold")
src = FakeSource(); cal = Calibrator(rc, cfg, src, cl); cal.start(version=3, reps=2)
run_all(cal, src, skip=(MOVE_KEY,))
check("SAVE is possible without the MOVE step", "REST" in cal.takes and MOVE_KEY not in cal.takes)
for r in (1, 2): cal.takes[f"{g[0]}#{r}"]["ok"] = False                   # every hold of one gesture weak
cal.save()
t0 = time.time()
while cal.state == "optimize" and time.time() - t0 < 200: time.sleep(0.5)
rec = T.load_calibration(tmp, "Dano")
check("saved; the weak gesture has no template, the others do", cal.result_ok and "v3" in rec
      and g[0] not in rec["v3"]["templates"] and g[1] in rec["v3"]["templates"], cal.result[:200])
check("no motion check recorded when the step was skipped", "motion_rest" not in rec["v3"])

# ---- OFF again: V2 run writes no v3 block (bit-for-bit old record shape) --------------------------------
print("== OFF again")
rc.CALIBRATION_V3 = False
src = FakeSource(); cal = Calibrator(rc, cfg, src, cl); cal.start(version=2, reps=2)
run_all(cal, src); cal.save()
t0 = time.time()
while cal.state == "optimize" and time.time() - t0 < 200: time.sleep(0.5)
rec = T.load_calibration(tmp, "Dano")
check("OFF: a V2 run writes a V2 record with no v3 block", cal.result_ok and "v3" not in rec and rec["calibration_version"] == 2, cal.result[:200])

# ---- the settings switch -----------------------------------------------------------------------------------
print("== settings persistence")
RS.snapshot_defaults(rc)
rc.CALIBRATION_V3 = True
orig = RS.PATH
RS.PATH = os.path.join(tmp, "robot_settings.json")
RS.save(rc)
import json
saved = json.load(open(RS.PATH))
check("ON is stored", saved.get("calib_v3") is True)
rc.CALIBRATION_V3 = False; RS.load(rc)
check("...and restored", rc.CALIBRATION_V3 is True)
rc.CALIBRATION_V3 = False; RS.save(rc)
check("OFF is not stored (the file stays as before)", "calib_v3" not in json.load(open(RS.PATH)))
rc.CALIBRATION_V3 = True; RS.reset_defaults(rc)
check("DEFAULTS puts it back to OFF", rc.CALIBRATION_V3 is False)
RS.PATH = orig

# ---- the dialog ---------------------------------------------------------------------------------------------
print("== dialog")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
app = QApplication.instance() or QApplication([])
import dialogs as D
class Ctl: pass
ctl = Ctl(); ctl.rc = rc
src = FakeSource(); ctl.calib = Calibrator(rc, cfg, src, cl); ctl.calib.start()
dlg = D.CalibDialog(ctl)
check("OFF: the combo offers V1 and V2 only", dlg.ver.count() == 2 and not dlg.v3_box.isChecked())
dlg.v3_box.setChecked(True)
check("tick box ON: V3 appears and the switch is on", dlg.ver.count() == 3 and rc.CALIBRATION_V3 is True)
dlg.ver.setCurrentIndex(2)
check("choosing V3 builds the V3 plan", ctl.calib.version == 3 and MOVE_KEY in ctl.calib.steps)
dlg.refresh()
check("the sub line says V3", dlg.sub.text().startswith("V3"), dlg.sub.text())
dlg.v3_box.setChecked(False)
check("tick box OFF: V3 gone, back to V2, switch off", dlg.ver.count() == 2 and ctl.calib.version == 2 and rc.CALIBRATION_V3 is False)
dlg.timer.stop()
rc.CALIBRATION_V3 = False

cl.stop()
shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{PASSED} passed, {FAILED} failed"); sys.exit(1 if FAILED else 0)
