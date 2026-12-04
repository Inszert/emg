"""Builds doc/ROBOT_CONTROL_V4_REPORT.html -- one self-contained page (inline SVG + CSS + JS, no CDN).

    cd src ; $env:PYTHONUTF8=1 ; python tools/make_v4_report.py

Everything numeric comes from files in results/, models/zoo/*/meta.json, datasets/Dano/*.json,
training/nn_arch.py (parameter counts are counted from the real modules) and the take
recordings (for the cutter animation). The animations that run an algorithm (HMM decoder, gate,
coordinate descent, hysteresis cutter) use the SAME constants as the code, but their input is
either real data (calibration, take envelope) or labelled as illustrative.
Read-only: nothing here writes anywhere except the HTML.
"""
import ast
import base64
import glob
import json
import os
import re
import sys

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SRC)
R = lambda *p: os.path.join(SRC, "results", *p)
OUT = os.path.join(ROOT, "doc", "ROBOT_CONTROL_V4_REPORT.html")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, "training"))
sys.path.insert(0, os.path.join(SRC, "tools"))


def jload(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------- calibration bench
bench = jload(R("calib_v2_bench.json"))
abl = jload(R("calib_v2_ablation_k3.json"))
bench_means, bench_people = {}, {}
for k in ("1", "3", "5"):
    bench_means[k] = {}
    for m in ("v1", "v1_pool", "v2a", "v2", "oracle"):
        xs = [v[k][m]["acc"] * 100 for v in bench.values() if v.get(k) and m in v[k]]
        bench_means[k][m] = {"mean": float(np.mean(xs)) if xs else None, "n": len(xs)}
    bench_people[k] = {P: {m: v[k][m]["acc"] * 100 for m in ("v1", "v2")} for P, v in bench.items() if v.get(k)}
    bench_people[k + "_sd"] = {P: v[k]["v2"]["acc_sd"] * 100 for P, v in bench.items() if v.get(k)}
abl_keys = [k for k in next(iter(abl.values())) if k != "v1"]
abl_means = {k: float(np.mean([abl[P][k] for P in abl]) * 100) for k in abl_keys + ["v1"]}
abl_people = {P: {"v1": abl[P]["v1"] * 100, "best01": abl[P]["best-start lam.01"] * 100} for P in abl}

rep = jload(os.path.join(SRC, "datasets", "Dano", "calibration_v2_report.json"))
calib = {
    "rest": rep["rest"], "ref_v1": rep["ref_v1"], "ref_a": rep["ref_a"],
    "med": {g: np.median(np.vstack(v), axis=0).round(1).tolist() for g, v in rep["medians"].items()},
    "n_holds": rep["n_holds"], "method": rep["method"], "accept": rep["accept"], "reason": rep["reason"],
    "target": 600.0,
}

# ----------------------------------------------------------------------------- live simulation logs
def parse_sim():
    rows = []
    cur = None
    pat = {}
    for line in open(R("live_sim_grid.log"), encoding="utf-8"):
        m = re.match(r"\[(W[\d.]+ [^\]]+)\]", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"\s+(MA5|MA3|raw) (\{.*\})", line)
        if m and cur:
            pat[(cur, m.group(1))] = ast.literal_eval(m.group(2))
    before = pat[("W1.0 plain (as deployed)", "MA5")]
    trans = pat[("W0.7 +transitions th0.5", "MA5")]
    dec = {}
    for line in open(R("live_sim_decoders2.log"), encoding="utf-8"):
        m = re.match(r"(W0\.7_ptransitions_th0\.5)\s+hmm s0\.95 r0\.25 e0\.01 rs0\.93 gate\((0\.5, \d, 0\.\d+)\) \| hit\s+(\d+) lat ([\d.]+) p90 ([\d.]+) rel ([\d.]+) wrongS ([\d.]+)", line)
        if m:
            dec[m.group(2)] = dict(hit=float(m.group(3)), lat=float(m.group(4)), p90=float(m.group(5)),
                                   rel=float(m.group(6)), wrong=float(m.group(7)))
    bal, fast = dec["0.5, 2, 0.15"], dec["0.5, 1, 0.0"]
    rows = [
        {"name": "Pred (V1/V2): okno 1,0 s, priemer 5 odpovedí, brána 0,65 / 3 / 0,3 s", "hit": before["hit%"],
         "lat": before["latency_med"], "rel": before["release_med"], "wrong": before["wrong_shown_s/event"]},
        {"name": "+ prechodové okná v tréningu, okno 0,7 s (ešte priemer 5)", "hit": trans["hit%"],
         "lat": trans["latency_med"], "rel": trans["release_med"], "wrong": trans["wrong_shown_s/event"]},
        {"name": "+ HMM StickyDecoder, brána 0,5 / 2 / 0,15 s (nasadené, 'balanced')", "hit": bal["hit"],
         "lat": bal["lat"], "rel": bal["rel"], "wrong": bal["wrong"]},
        {"name": "+ HMM, brána 0,5 / 1 / 0,0 s ('fast', voliteľné)", "hit": fast["hit"], "lat": fast["lat"],
         "rel": fast["rel"], "wrong": fast["wrong"]},
    ]
    return rows


sim = parse_sim()

# ----------------------------------------------------------------------------- training versions (log)
vers = {}
cur = None
for line in open(R("rob_control_v1.log"), encoding="utf-8"):
    m = re.search(r"ROB_CONTROL_(V\d): people", line)
    if m:
        cur = m.group(1)
        continue
    m = re.search(r"ML windows (\d+), labels (\{.*?\}), recordings (\d+)", line)
    if m and cur and "ml_windows" not in vers.setdefault(cur, {}):
        vers[cur].update(ml_windows=int(m.group(1)), recordings=int(m.group(3)))
    m = re.search(r"NN windows (\d+), labels", line)
    if m and cur and "nn_windows" not in vers.setdefault(cur, {}):
        vers[cur]["nn_windows"] = int(m.group(1))
meta = {}
for v in ("V1", "V2", "V3", "V4"):
    for fam, name in (("ml", "ml-rf-500-leaf3"), ("nn", "nn-gru")):
        p = os.path.join(SRC, "models", "zoo", f"ROB_CONTROL_{v}-{name}", "meta.json")
        if os.path.exists(p):
            d = jload(p)
            meta[f"{v}-{fam}"] = {"setup": d.get("setup"), "n_windows": d.get("n_windows"),
                                  "params": d.get("params"), "size": d.get("size_bytes"),
                                  "win_samples": (d.get("compat") or {}).get("win_samples"),
                                  "window_s": (d.get("compat") or {}).get("window_s")}

# ----------------------------------------------------------------------------- architectures (counted)
def arch_info():
    import nn_arch
    out = {}
    for k in nn_arch.KINDS:
        m = nn_arch.build(k, 8, 8, 60)
        out[k] = nn_arch.count_parameters(m)
    return out


arch_params = arch_info()

# ----------------------------------------------------------------------------- the cutter (real take)
def cutter_data():
    import cut_takes as C
    T = C.T
    recs = T.load_dataset(os.path.join(SRC, "datasets"), stage="raw")
    p = glob.glob(os.path.join(SRC, "datasets", "Dano", "session_01", "_takes", "WAVE_RIGHT_take009*_take.npz"))[0]
    d = C.load(p)
    cal = T.resolve_calibration(T.calibration_from_recordings(recs, d["person"]), "affine")
    e = C.envelope(d["emg"], d["t"], cal)
    spans, rest, hi, lo = C.find_spans(e, d["t"])
    keep = d["t"] <= 40.0
    return {"t": np.round(d["t"][keep][::2], 2).tolist(), "e": np.round(e[keep][::2], 1).tolist(),
            "rest": float(rest), "hi": float(hi), "lo": float(lo), "n_spans_full": len(spans),
            "dur_full": float(d["t"][-1]),
            "C": {"PAD": C.PAD_S, "MIN": C.MIN_S, "MAX": C.MAX_S, "MERGE": C.MERGE_S, "HI": C.HI, "LO": C.LO}}


cut = cutter_data()


def b64(path):
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode()


imgs = {os.path.basename(f).split("_take")[0].split("_")[0] if not os.path.basename(f).startswith(("THUMB", "WAVE"))
        else "_".join(os.path.basename(f).split("_")[:2]): b64(f) for f in sorted(glob.glob(R("cut", "*.png")))}

DATA = {
    "sim": sim, "bench_means": bench_means, "bench_people": bench_people, "abl_means": abl_means,
    "abl_people": abl_people, "calib": calib, "cut": cut, "vers": vers, "meta": meta,
    "arch_params": arch_params,
    "dano_counts": {"before": {"UP": 39, "DOWN": 39, "WAVE_RIGHT": 8, "FIST": 7, "OPEN": 7, "THUMB_UP": 8,
                               "WAVE_LEFT": 8, "REST": 6},
                    "after": {"UP": 39, "DOWN": 39, "WAVE_RIGHT": 30, "FIST": 24, "OPEN": 23, "THUMB_UP": 23,
                              "WAVE_LEFT": 8, "REST": 6}},
}

# ----------------------------------------------------------------------------- the page
TEMPLATE = open(os.path.join(SRC, "tools", "make_v4_report.template.html"), encoding="utf-8").read()
page = TEMPLATE.replace("/*@@DATA@@*/null", json.dumps(DATA, ensure_ascii=False))
for k, v in imgs.items():
    page = page.replace(f"@@IMG_{k}@@", v)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write(page)
print("written", OUT, f"{len(page) / 1e6:.2f} MB", "images:", sorted(imgs))
