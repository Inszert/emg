"""Builds doc/ROBOT_CONTROL_GRU_VERSIONS_REPORT.html (self-contained, inline SVG/CSS/JS, no CDN).

    cd src ; $env:PYTHONUTF8=1 ; python tools/make_gru_versions_visuals.py

Real data embedded as one constant:
  * datasets/Dano/calibration_v2_report.json  -> rest, ref_v1, ref_a, per-gesture median holds
  * the cutter envelope (a real free take) is taken from the already built doc/ROBOT_CONTROL_V4_REPORT.html
    (its DATA constant, made by tools/make_v4_report.py) so no recording has to be re-read here.
Read-only: nothing is written except the HTML. No training, no GPU, no serial port.
"""
import json
import os

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SRC)
OUT = os.path.join(ROOT, "doc", "ROBOT_CONTROL_GRU_VERSIONS_REPORT.html")
V4 = os.path.join(ROOT, "doc", "ROBOT_CONTROL_V4_REPORT.html")

with open(os.path.join(SRC, "datasets", "Dano", "calibration_v2_report.json"), encoding="utf-8") as fh:
    rep = json.load(fh)
calib = {
    "rest": rep["rest"], "ref_v1": rep["ref_v1"], "ref_a": rep["ref_a"],
    "med": {g: np.median(np.vstack(v), axis=0).round(1).tolist() for g, v in rep["medians"].items()},
    "target": 600.0,
}

with open(V4, encoding="utf-8") as fh:
    h = fh.read()
i = h.index("const D=") + len("const D=")
j = h.index(";\nconst RM=")
cut = json.loads(h[i:j])["cut"]

data = {"calib": calib, "cut": cut}
tpl = open(os.path.join(SRC, "tools", "make_gru_versions_visuals.template.html"), encoding="utf-8").read()
js = open(os.path.join(SRC, "tools", "make_gru_versions_visuals.js"), encoding="utf-8").read()
js = js.replace("/*@@DATA@@*/null", json.dumps(data, ensure_ascii=False))
page = tpl.replace("/*@@JS@@*/", js)
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write(page)
print("written", OUT, f"{len(page) / 1e3:.0f} kB")
