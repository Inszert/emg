"""robot_control Calibrator V2, end to end on a fake armband (recordings played back)."""
import os, sys, time, types, tempfile, shutil
import numpy as np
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
src = FakeSource()
# keep the user's real calibration safe: redirect the data folder to a temp copy for the save
tmp = tempfile.mkdtemp()
shutil.copytree(os.path.join(SRC, "datasets", "Dano"), os.path.join(tmp, "Dano"), ignore=shutil.ignore_patterns("session_*", "_*"))
orig_root = cfg.DATA_FOLDER
cfg.DATA_FOLDER = tmp
cfg.PROJECT_DIR = SRC  # _data_root joins PROJECT_DIR + DATA_FOLDER -> absolute tmp wins
cal = Calibrator(rc, cfg, src, cl)
cal.reload = None
cl.reload_calibration = lambda: None
cfg.CALIBRATION_PREPARE_SECONDS = 0.0
cfg.CALIBRATION_REST_SECONDS = 0.0
cfg.CALIBRATION_GESTURE_SECONDS = 0.0
cfg.CALIBRATION_V2_HOLD_SECONDS = 0.0
cfg.CALIBRATION_V2_SECONDS = 6.0
cal.start(version=2, reps=3)
check("V2 plan = REST + 3 x gestures", len(cal.steps) == 1 + 3 * len(cal.gestures()), cal.steps[:4])
for key in list(cal.steps):
    src.play(cal.label)
    cal.take()
    for _ in range(6): cal.tick()
    assert cal.state == "review", (cal.state, key)
    cal.accept()
check("all takes judged", len(cal.takes) == len(cal.steps))
cal.save()
t0 = time.time()
while cal.state == "optimize" and time.time() - t0 < 120: time.sleep(0.5)
check("optimisation finished", cal.state == "idle" and cal.result_ok, cal.result)
print("   ", cal.result)
check("report written", os.path.exists(os.path.join(tmp, "Dano", "calibration_v2_report.json")))
rec = T.load_calibration(tmp, "Dano")
check("saved record is a V2 record that validates", rec and rec.get("calibration_version") == 2 and T.validate_calibration(rec)[0])
shutil.rmtree(tmp, ignore_errors=True)
cl.stop()
print(f"\n{PASSED} passed, {FAILED} failed"); sys.exit(1 if FAILED else 0)
