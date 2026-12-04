"""Calibration V2: batch features == the production feature path; fit() behaves."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import emg_dataset_tool as T
from emg_app import calibration_v2 as V2
from emg_app import config as cfg

PASSED = FAILED = 0
def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond: PASSED += 1; print("  ok   ", name)
    else: FAILED += 1; print("  FAIL ", name, detail)

rng = np.random.default_rng(0)
W = (rng.random((20, 42, 8)) * 400 + 20).astype(np.float32)
rest = rng.random(8) * 15 + 15
ref = rest + rng.random(8) * 500 + 150
rec = T.calibration_record(rest, ref, person_id="x", n_rest=500, n_effort=500)
assert T.validate_calibration(rec)[0], T.validate_calibration(rec)
cal = T.resolve_calibration(rec, "affine")
want = np.vstack([T.model_feature_vector(w, "bandpass", "level", False, 60.0, cal) for w in W])
got = V2.level_features_batch(W, rest, ref)
check("batch features equal model_feature_vector", np.allclose(want, got, rtol=1e-4, atol=1e-3),
      float(np.abs(want - got).max()))

# fit() on synthetic holds with a trivial scorer (nearest gesture level) runs and stays sane
labels = ["REST", "A", "B"]
levels = {"A": np.array([500, 50, 50, 50, 50, 50, 50, 50.]), "B": np.array([50, 50, 50, 50, 500, 50, 50, 50.])}
def make_hold(lv, n=150):
    return (lv + 10 * rng.standard_normal((n, 8)) + 20).clip(5), np.arange(n) / 50.0
holds = {g: [make_hold(lv) for _ in range(3)] for g, lv in levels.items()}
restb = (20 + 3 * rng.standard_normal((150, 8))).clip(5)

class Toy:
    def predict_proba(self, F):
        # features[:8] are channel means; class by which channel dominates
        m = F[:, :8]
        s = np.stack([np.full(len(F), .2), m[:, 0], m[:, 4]], 1) + 1e-3
        return s / s.sum(1, keepdims=True)
sc = V2.Scorer(Toy().predict_proba, labels)
res = V2.fit(restb, holds, sc, templates=None, time_budget=2.0)
check("fit returns a reference above rest", np.all(np.array(res["ref"]) > np.array(res["rest"])))
check("fit reports leave-one-hold-out", "loho" in res)
rec2 = V2.make_record(res, "x")
ok, problems = T.validate_calibration(rec2)
check("the V2 record validates like a V1 record", ok, problems)
print(f"\n{PASSED} passed, {FAILED} failed"); sys.exit(1 if FAILED else 0)
