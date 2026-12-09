"""test_unsure.py -- the UNSURE layer (robot_control): pure function, settings, gate effect."""
from __future__ import annotations
import os, sys, tempfile, json
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(SRC, "robot_control"), SRC):
    sys.path.insert(0, p)
os.chdir(SRC)
import robot_config as rc
import robot_settings as RS
from engine import unsure_reason, Gate

ok = fail = 0
def check(name, cond):
    global ok, fail
    ok, fail = ok + bool(cond), fail + (not cond)
    print(("  ok    " if cond else "  FAIL  ") + name)

RS.PATH = os.path.join(tempfile.mkdtemp(), "s.json")
RS.snapshot_defaults(rc)
sure = [0.02, 0.9, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01]
close = [0.05, 0.45, 0.40, 0.04, 0.02, 0.02, 0.01, 0.01]
smear = [0.16, 0.16, 0.15, 0.15, 0.14, 0.12, 0.07, 0.05]
check("default OFF: nothing is UNSURE", unsure_reason(close, rc) == "")
rc.UNSURE_ENABLED = True
check("clear answer is trusted", unsure_reason(sure, rc) == "")
check("two close gestures -> UNSURE (margin)", "close" in unsure_reason(close, rc))
check("smeared answer -> UNSURE (entropy)", "smeared" in unsure_reason(smear, rc) or "close" in unsure_reason(smear, rc))
rc.UNSURE_MIN_MARGIN, rc.UNSURE_MAX_ENTROPY = 0.0, 1.0
check("thresholds can be loosened to never fire", unsure_reason(smear, rc) == "")
rc.UNSURE_MIN_MARGIN, rc.UNSURE_MAX_ENTROPY = 0.30, 0.50
check("empty / one-class input is never UNSURE", unsure_reason([], rc) == "" and unsure_reason([1.0], rc) == "")

# the gate: an UNSURE answer (confidence 0) counts as REST, a clear one as the gesture
g = Gate(rc); labels = ("REST", "FIST", "OPEN")
for i in range(6):
    g.feed("FIST", 0.95, i * 0.15, labels)
check("held FIST becomes stable", g.stable == "FIST")
for i in range(6, 12):
    g.feed("FIST", 0.0, i * 0.15, labels)          # what the controller feeds for UNSURE
check("UNSURE for several answers drops it to REST", g.stable == "REST")

# settings: saved, restored, DEFAULTS puts it back
RS.save(rc)
data = json.load(open(RS.PATH))
check("ON is stored", data.get("unsure") is True)
rc.UNSURE_ENABLED = False
RS.load(rc)
check("ON is restored", rc.UNSURE_ENABLED is True)
RS.reset_defaults(rc)
check("DEFAULTS -> OFF again", rc.UNSURE_ENABLED is False)
rc.UNSURE_ENABLED = False
RS.save(rc)
check("OFF is not stored", "unsure" not in json.load(open(RS.PATH)))
print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
