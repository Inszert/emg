"""robot_control calibration: holds per gesture for V1 AND V2 (V1 default 1, V2 default 3, max 10).

Fake armband (recordings played back), temp copy of the wearer's folder, no hardware, no torch.
"""
import os, sys, time, tempfile, shutil
import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "robot_control"))
import emg_dataset_tool as T
import robot_config as rc
from robot_control import engine as E
from robot_control.calibrator import Calibrator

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
        k = self.n.get(label, 0); self.n[label] = k + 1
        r = by[label][k % len(by[label])]
        a, b = int(r.label_start_index), int(r.label_end_index)
        self.cur = (r.emg[a:b].astype(float), (r.t_rel[a:b] - r.t_rel[a]))
    def window(self, seconds):
        if self.cur is None: return np.zeros((0, 8)), np.zeros(0)
        return self.cur

tmp = tempfile.mkdtemp()
shutil.copytree(os.path.join(SRC, "datasets", "Dano"), os.path.join(tmp, "Dano"),
                ignore=shutil.ignore_patterns("session_*", "_*"))
cfg.DATA_FOLDER = tmp
cfg.PROJECT_DIR = SRC
for n in ("CALIBRATION_PREPARE_SECONDS", "CALIBRATION_REST_SECONDS", "CALIBRATION_GESTURE_SECONDS",
          "CALIBRATION_V2_HOLD_SECONDS"):
    setattr(cfg, n, 0.0)
cfg.CALIBRATION_V2_SECONDS = 6.0

def run_all(cal, src):
    for _ in list(cal.steps):
        src.play(cal.label); cal.take()
        for _ in range(6): cal.tick()
        assert cal.state == "review", (cal.state, cal.key)
        cal.accept()

# ---- defaults and limits -------------------------------------------------------------------
src = FakeSource(); cal = Calibrator(rc, cfg, src, cl)
check("V1 default = 1 hold per gesture", cal.reps_v1 == 1 and cfg.CALIBRATION_V1_REPS == 1)
check("V2 default = 3 holds per gesture", cal.reps_v2 == 3)
check("max is 10", cal.max_reps == 10 == cfg.CALIBRATION_MAX_REPS)
cal.start(version=1)
g = cal.gestures()
check("V1 default plan unchanged: REST + plain gesture names", cal.steps == ["REST"] + g, cal.steps[:4])
cal.configure(reps=99); check("V1 reps clamp to 10", cal.reps == 10 and cal.reps_v1 == 10)
cal.configure(reps=0); check("V1 reps clamp to 1 (V1 may stay at one)", cal.reps == 1)
cal.configure(reps=4)
check("V1 with 4 holds: REST + 4 x gestures, keys G#r", len(cal.steps) == 1 + 4 * len(g)
      and cal.steps[1] == f"{g[0]}#1" and cal.steps[-1] == f"{g[-1]}#4", cal.steps[:3])
cal.configure(version=2)
check("V2 keeps ITS OWN number (3), V1's 4 is remembered", cal.reps == 3 and cal.reps_v1 == 4)
cal.configure(reps=1); check("V2 needs at least 2", cal.reps == 2)
cal.configure(reps=10); check("V2 accepts 10", cal.reps == 10 and len(cal.steps) == 1 + 10 * len(g))
cal.configure(version=1); check("back on V1: 4 again", cal.reps == 4)

# ---- V1 with one hold: identical to what it always did -------------------------------------
cal = Calibrator(rc, cfg, src, cl); cal.start(version=1)
run_all(cal, src)
blocks = cal._v1_blocks()
check("V1 x1: the capture passed on IS the take's block (unchanged)",
      all(blocks[k] is cal.takes[k]["block"] for k in blocks))
check("V1 x1 saves", cal.save() and cal.result_ok, cal.result)
rec1 = T.load_calibration(cfg.DATA_FOLDER, "Dano") if hasattr(T, "load_calibration") else None
check("V1 x1 message has no hold count", "holds" not in cal.result, cal.result)

# ---- V1 with 3 holds: pooled -----------------------------------------------------------------
src = FakeSource(); cal = Calibrator(rc, cfg, src, cl); cal.start(version=1, reps=3)
check("V1 x3 plan", len(cal.steps) == 1 + 3 * len(g))
run_all(cal, src)
check("V1 x3: every take judged", len(cal.takes) == len(cal.steps))
blocks = cal._v1_blocks()
want = {k: sum(len(cal.takes[f"{k}#{r}"]["block"]) for r in (1, 2, 3)) for k in g}
check("V1 x3: a gesture's holds are pooled into ONE capture (samples add up)",
      all(len(blocks[k]) == want[k] for k in g), {k: (len(blocks[k]), want[k]) for k in g})
# a hold that is too weak is left out of the pool, the rest still count
weak_key = f"{g[0]}#2"
cal.takes[weak_key]["ok"] = False
b2 = cal._v1_blocks()
check("V1 x3: an unusable hold is left out of the pool",
      len(b2[g[0]]) == want[g[0]] - len(cal.takes[weak_key]["block"]))
cal.takes[weak_key]["ok"] = True
for r in (1, 2, 3): cal.takes[f"{g[1]}#{r}"]["ok"] = False
check("V1 x3: a gesture with NO usable hold is still passed on (so it is reported rejected)",
      len(cal._v1_blocks()[g[1]]) == want[g[1]])
for r in (1, 2, 3): cal.takes[f"{g[1]}#{r}"]["ok"] = True
check("V1 x3 saves and the record validates", cal.save() and cal.result_ok, cal.result)
check("V1 x3 message counts the holds", "holds" in cal.result, cal.result)
from emg_app import calibration as C
rec = C.load_calibration(cfg.DATA_FOLDER, "Dano")
check("V1 x3 saved record is usable", rec is not None and C.validate_calibration(rec)[0], str(rec)[:100])

# ---- V2 with 6 holds: the leave-one-hold-out gate still runs ---------------------------------
src = FakeSource(); cal = Calibrator(rc, cfg, src, cl); cal.start(version=2, reps=6)
check("V2 x6 plan", len(cal.steps) == 1 + 6 * len(g))
run_all(cal, src)
t0 = time.time(); cal.save()
while cal.state == "optimize" and time.time() - t0 < 240: time.sleep(0.3)
res = cal.v2 or {}
check("V2 x6 finished and saved", cal.result_ok, cal.result)
check("V2 x6 used all the holds (6 per gesture + REST)", res.get("n_holds") == 6 * len(g) + 1, res.get("n_holds"))
check("V2 x6 leave-one-hold-out ran (6 folds)", len(res.get("loho_per_fold", {}).get("v2", [])) == 6,
      res.get("loho_per_fold"))
print(f"       V2 x6 took {res.get('seconds', 0):.0f} s; {cal.result[:140]}")

# ---- the dialog ------------------------------------------------------------------------------
from PySide6.QtWidgets import QApplication
from dialogs import CalibDialog
app = QApplication.instance() or QApplication([])
class Ctl:                                     # the dialog only needs the calibrator and a few flags
    pass
src = FakeSource(); cal = Calibrator(rc, cfg, src, cl); cal.start(version=1)
ctl = Ctl(); ctl.calib = cal
dlg = CalibDialog(ctl)
check("dialog V1: repeats box enabled, range 1..10, value 1",
      dlg.reps.isEnabled() and dlg.reps.minimum() == 1 and dlg.reps.maximum() == 10 and dlg.reps.value() == 1)
dlg.reps.setValue(3)
check("dialog V1: raising repeats rebuilds the plan", cal.reps_v1 == 3 and len(cal.steps) == 1 + 3 * len(g))
dlg.ver.setCurrentIndex(1)
check("dialog: V2 shows its own 3 (range 2..10)",
      cal.version == 2 and dlg.reps.value() == 3 and dlg.reps.minimum() == 2 and dlg.reps.maximum() == 10)
dlg.reps.setValue(9)
check("dialog V2: 9 repeats", cal.reps_v2 == 9 and len(cal.steps) == 1 + 9 * len(g))
dlg.ver.setCurrentIndex(0)
check("dialog: back on V1 shows 3 again", cal.version == 1 and dlg.reps.value() == 3 and cal.reps_v1 == 3)
dlg.refresh()
src.play(g[0]); cal.take()
for _ in range(3): cal.tick()
dlg.refresh()
check("dialog: repeats box locked once a take exists", bool(cal.takes) and not dlg.reps.isEnabled())

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{PASSED} passed, {FAILED} failed")
sys.exit(1 if FAILED else 0)
