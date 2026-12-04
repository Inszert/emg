"""StickyDecoder (robot_control/engine.py): the properties the live robot relies on."""
import os, sys, types
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "robot_control"))
import robot_config as rc
import engine as E

PASSED = FAILED = 0
def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond: PASSED += 1; print("  ok   ", name)
    else: FAILED += 1; print("  FAIL ", name, detail)

L = ["REST", "FIST", "UP", "DOWN"]
def vec(lab, conf=0.8):
    p = np.full(len(L), (1 - conf) / (len(L) - 1)); p[L.index(lab)] = conf; return p

d = E.StickyDecoder(rc)
for _ in range(6): post = d.step(vec("REST"), L)
check("settles on REST", L[int(post.argmax())] == "REST")
post = d.step(vec("UP", 0.9), L)
check("ONE confident wrong window does not flip the answer", L[int(post.argmax())] == "REST", post.round(2))
for _ in range(5): post = d.step(vec("REST"), L)
n = 0
while L[int(d.step(vec("UP", 0.8), L).argmax())] != "UP" and n < 20: n += 1
check("a sustained gesture takes over within 4 windows", n <= 3, n)
for _ in range(8): post = d.step(vec("UP", 0.8), L)
n_rest = 0
while L[int(d.step(vec("REST", 0.8), L).argmax())] != "REST" and n_rest < 20: n_rest += 1
check("returning to REST is not slower than starting", n_rest <= n + 1, (n_rest, n))
d.reset()
for _ in range(8): d.step(vec("UP", 0.8), L)
n_sw = 0
while L[int(d.step(vec("DOWN", 0.8), L).argmax())] != "DOWN" and n_sw < 30: n_sw += 1
check("gesture -> another gesture directly is the slowest move (no phantoms)", n_sw >= n_rest, (n_sw, n_rest))
labels2 = ["A", "B"]                       # no REST label: must not crash
d2 = E.StickyDecoder(rc); p = d2.step([0.6, 0.4], labels2)
check("works without a REST class", abs(p.sum() - 1) < 1e-9)
d3 = E.StickyDecoder(rc); d3.step(vec("UP"), L); p = d3.step([0.5, 0.5], ["REST", "FIST"])
check("a different label set rebuilds the filter", len(p) == 2)
print(f"\n{PASSED} passed, {FAILED} failed"); sys.exit(1 if FAILED else 0)
