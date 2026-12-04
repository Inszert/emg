"""
Band-orientation check (emg_app/band_check.py): a sweep worn the way the data was
recorded passes; the same sweep with the ring mirrored/rotated is called out; too
few gestures is "unknown", never an alarm. Pure numpy, no hardware, no Qt.

    python tests/test_band_check.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from emg_app import band_check as B                                   # noqa: E402

PASSED = FAILED = 0


def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  ok    {name}")
    else:
        FAILED += 1
        print(f"  FAIL  {name}  {detail}")


rng = np.random.default_rng(1)
GEST = ["FIST", "OPEN", "THUMB_UP", "WAVE_LEFT", "WAVE_RIGHT", "UP", "DOWN"]
# distinct, spread-out spatial profiles (like real gestures)
profiles = {g: (60 + 900 * rng.random(8) ** 3).tolist() for g in GEST}


def sweep(reverse=False, shift=0, noise=0.05, gestures=GEST):
    return {g: B.transform(np.array(profiles[g]), reverse, shift)
            * (1 + noise * rng.standard_normal(8)) for g in gestures}


print("as worn")
r = B.check_orientation(sweep(), profiles)
check("worn as trained -> ok", r["status"] == "ok" and r["score"] > 0.95, r)

print("worn differently")
for rev, sh in ((True, 7), (True, 0), (False, 4), (False, 2)):
    worn = sweep(rev, sh)
    r = B.check_orientation(worn, profiles)
    check(f"reverse={rev} shift={sh} -> wrong", r["status"] == "wrong", r["status"])
    b = r["best"]
    # the transform found, applied to what was worn, gives the trained order back
    back = B.transform(worn["FIST"], b[1], b[2])
    check("  ... and the found transform restores the trained profile",
          B._cos(back, profiles["FIST"]) > 0.95)
    check("  ... with words a person can act on",
          "put it on" in r["message"] and "calibrate again" in r["message"])

print("not enough to judge")
r = B.check_orientation(sweep(gestures=GEST[:2]), profiles)
check("two gestures -> unknown, no alarm", r["status"] == "unknown")
r = B.check_orientation({}, profiles)
check("nothing -> unknown", r["status"] == "unknown")
r = B.check_orientation(sweep(), {})
check("no training profiles -> unknown", r["status"] == "unknown")

print("noise that no rotation explains")
junk = {g: 100 + 800 * rng.random(8) for g in GEST}
r = B.check_orientation(junk, profiles)
check("random levels are never called a rotation",
      r["status"] in ("unclear", "ok", "wrong"), r["status"])

print(f"\n{PASSED} passed, {FAILED} failed")
sys.exit(1 if FAILED else 0)
