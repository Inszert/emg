"""Builds doc/ROBOT_CONTROL_CALIBRATION_V2_VISUAL.html -- calibration V2, step by step, on real signals.

    cd src ; $env:PYTHONUTF8=1 ; python tools/make_calib_v2_visual.py            # compute + page (~8 min)
    cd src ; $env:PYTHONUTF8=1 ; python tools/make_calib_v2_visual.py --render   # page only, from the JSON

What it does (READ-ONLY on datasets/ and models/; it writes only results/calib_v2_visual.json and the HTML):
  * real V1 sweep signal: datasets/Dano/adaptation_signal.npz (REST + 7 gestures, one hold each, saved by
    the app's CALIBRATE dialog on 2026-12-04 00:39); the gesture of each block is identified by matching
    its p95 with the levels logged in calibration_log.jsonl for that sweep.
  * real V2 sweep RESULT: datasets/Dano/calibration_v2_report.json (per-hold medians, rest, ref_v1, ref_a).
    The raw holds of a V2 sweep are NOT stored anywhere (robot_control/calibrator.py keeps them in memory).
  * stand-in V2 holds: 3 real dataset clips per gesture of Dano (and of Barbora, who is NOT in the V4
    training), run through the REAL emg_app.calibration_v2.fit() against the REAL deployed ML vote
    (ROB_CONTROL_V4 rf-500-leaf3 + rf-500 + et-500-leaf3), loaded the way robot_control/engine.py does.
  * every derived number is produced by calling calibration_v2 functions; the few recomputations made for
    drawing (stage-A table, stage-B path) are asserted equal to the code's own output.
"""
import argparse
import inspect
import json
import os
import re
import sys
import time

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
DATA_ROOT = os.path.join(SRC, "datasets")
OUT_JSON = os.path.join(SRC, "results", "calib_v2_visual.json")
OUT_HTML = os.path.join(ROOT, "doc", "ROBOT_CONTROL_CALIBRATION_V2_VISUAL.html")
ML_IDS = ["ROB_CONTROL_V4-ml-rf-500-leaf3", "ROB_CONTROL_V4-ml-rf-500", "ROB_CONTROL_V4-ml-et-500-leaf3"]
SWEEP_GESTURES = ["FIST", "OPEN", "THUMB_UP", "WAVE_LEFT", "WAVE_RIGHT", "UP", "DOWN"]
REPS = 3
LAM = 0.01           # stage_b default
GAIN_GRID = np.exp(np.linspace(np.log(0.5), np.log(2.0), 15))


def jload(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def r(x, d=2):
    return np.round(np.asarray(x, float), d).tolist()


# ============================================================================== helpers
def code_lines():
    """file:line of every function the page points to (counted from the real source)."""
    from emg_app import calibration_v2 as V2
    out = {}
    for name in ("_cut", "prepare", "level_features_batch", "class_templates", "templates_from_recordings",
                 "_wmedian", "stage_a", "stage_v1", "_sane", "Scorer", "nll", "start_costs", "stage_b",
                 "fit", "decide", "make_record"):
        out[name] = "calibration_v2.py:%d" % inspect.getsourcelines(getattr(V2, name))[1]
    src = open(os.path.join(SRC, "emg_app", "calibration_v2.py"), encoding="utf-8").read().splitlines()
    for i, line in enumerate(src, 1):
        for key, pat in (("SKIP", r"^SKIP_START_S"), ("CLAMP", r"^CLAMP"), ("REST_WEIGHT", r"^REST_WEIGHT"),
                         ("loho", r"leave-one-hold-out: refit"), ("multistart", r'cands = \{"v1"'),
                         ("steps", r"steps = \[0\.30"), ("rest_windows", r"Wr, _ = _cut\(rest_block")):
            if re.search(pat, line) and key not in out:
                out[key] = "calibration_v2.py:%d" % i
    for fname, names in (("robot_control/calibrator.py", ("build_steps", "_scorer", "_save_v2", "_fit_v2",
                                                          "_write_report", "seconds_for")),
                         ("robot_control/dialogs.py", ())):
        lines = open(os.path.join(SRC, fname), encoding="utf-8").read().splitlines()
        for i, line in enumerate(lines, 1):
            for n in names:
                if re.match(r"\s*def %s\(" % n, line):
                    out[n] = "%s:%d" % (fname.split("/")[-1], i)
            if fname.endswith("dialogs.py") and "V2  supervised" in line:
                out["dialog_v2"] = "dialogs.py:%d" % i
    cfgsrc = open(os.path.join(SRC, "emg_app", "config.py"), encoding="utf-8").read().splitlines()
    for i, line in enumerate(cfgsrc, 1):
        for n in ("CALIBRATION_V2_REPS", "CALIBRATION_TARGET_LEVEL", "CALIBRATION_REST_SECONDS"):
            if line.startswith(n + " ="):
                out[n] = "config.py:%d" % i
    return out


def load_templates_readonly(recs_all):
    """class_templates() would REWRITE datasets/class_templates.json on a digest mismatch; this does not."""
    from emg_app import calibration_v2 as V2
    from emg_app.dataset import dataset_fingerprint
    digest = str(dataset_fingerprint(DATA_ROOT).get("uid_digest") or "")
    path = os.path.join(DATA_ROOT, V2.TEMPLATE_CACHE)
    try:
        d = jload(path)
        if d.get("digest") == digest and d.get("templates"):
            return d["templates"], "datasets/class_templates.json (cache, digest matches the dataset)"
    except (OSError, ValueError):
        pass
    return V2.templates_from_recordings(recs_all), "recomputed in memory (cache digest differs; cache left untouched)"


def load_scorer():
    from emg_app import config as cfg
    from emg_app import calibration_v2 as V2
    from emg_app.prediction import LivePredictor
    cfg.PERSON_ID = "Dano"
    cfg.MODEL_SELECTION_ENABLED = True
    cfg.SELECTED_ML = list(ML_IDS)            # exactly what robot_control/engine._apply_model_choice does
    pred = LivePredictor()
    if not pred.load():
        raise SystemExit("ML vote not loaded: " + str(pred.status))
    # identical to robot_control/calibrator.Calibrator._scorer
    sc = V2.Scorer(pred.model.predict_proba, list(pred.labels),
                   adapt=(pred._adapt_features if getattr(pred, "adapts", False) else None))
    return sc, float(pred.window_seconds()), pred


class Logger:
    """Wraps the scorer and calibration_v2.nll (in memory only) to record every evaluation of fit()."""

    def __init__(self, scorer):
        self.s, self.labels, self.calls, self.last = scorer, scorer.labels, [], None

    def probs_for(self, W, rest, ref):
        self.last = (int(len(W)), np.asarray(ref, float).copy(), np.asarray(rest, float).copy())
        return self.s.probs_for(W, rest, ref)

    def probs(self, F):
        return self.s.probs(F)


def with_nll_log(log):
    from emg_app import calibration_v2 as V2
    orig = V2.nll

    def nll(P, y_idx, classes_w=None):
        v = orig(P, y_idx, classes_w)
        if log.last is not None:
            log.calls.append({"n": log.last[0], "ref": log.last[1], "rest": log.last[2], "nll": v,
                              "weighted": classes_w is not None})
        return v
    V2.nll = nll
    return orig


def hold_of(rec):
    a, b = int(rec.label_start_index), int(rec.label_end_index)
    return (np.asarray(rec.emg[a:b], float), np.asarray(rec.t_rel[a:b], float) - float(rec.t_rel[a]))


def cap(hold, seconds=3.0):
    """A V2 hold lasts CALIBRATION_V2_HOLD_SECONDS (3 s): longer clips keep their FIRST 3 s (real samples)."""
    e, t = hold
    k = t <= seconds + 1e-9
    return e[k], t[k]


def pick_holds(recs, person, gestures, reps):
    """Deterministic: per gesture the clips sorted by name, `reps` of them spread evenly (first..last);
    clips of >= 2.4 s preferred (a sweep hold is 3 s), each capped to its first 3 s."""
    out, names = {}, {}
    for g in gestures:
        rr0 = sorted([x for x in recs if x.person_id == person and x.label == g],
                     key=lambda x: os.path.basename(str(x.primary_path(DATA_ROOT))))
        rr = [x for x in rr0 if hold_of(x)[1][-1] >= 2.4]
        if len(rr) < reps:
            rr = [x for x in rr0 if hold_of(x)[1][-1] >= 1.5]
        if len(rr) < reps:
            continue
        idx = np.unique(np.round(np.linspace(0, len(rr) - 1, reps)).astype(int))
        out[g] = [cap(hold_of(rr[i])) for i in idx]
        names[g] = [os.path.relpath(str(rr[i].primary_path(DATA_ROOT)), SRC).replace("\\", "/") for i in idx]
    rests = sorted([x for x in recs if x.person_id == person and x.label == "REST"],
                   key=lambda x: os.path.basename(str(x.primary_path(DATA_ROOT))))
    rests = [x for x in rests if hold_of(x)[1][-1] >= 2.5] or rests
    rb = hold_of(rests[0])[0]
    return rb, out, names, os.path.relpath(str(rests[0].primary_path(DATA_ROOT)), SRC).replace("\\", "/")


def window_times(t, window_s, skip_start, skip_end, stride_s=0.12, fs=60.0):
    """Start/end time (s, on the hold's own axis) of every window _cut() makes -- for drawing only;
    the COUNT is asserted equal to _cut's."""
    t = np.asarray(t, float) - t[0]
    keep = (t >= skip_start) & (t <= t[-1] - skip_end)
    if keep.sum() < 8:
        keep = np.ones_like(keep)
    tt = t[keep]
    win = int(round(window_s * fs))
    n = max(max(4, int(round((tt[-1] - tt[0]) * fs))), win)
    grid = np.linspace(tt[0], tt[-1], n)
    step = max(1, int(round(stride_s * fs)))
    return [[float(grid[i]), float(grid[min(i + win - 1, n - 1)])] for i in range(0, n - win + 1, step)], \
        [float(tt[0]), float(tt[-1])]


def stage_a_table(prep, templates, target):
    """The loop of stage_a, unrolled into rows for the page. Asserted equal to stage_a()."""
    from emg_app import calibration_v2 as V2
    rows = []
    ref = np.zeros(8)
    used = [g for g in prep.medians if g in templates]
    for c in range(8):
        ch, ratios, w = [], [], []
        for g in used:
            T = float(templates[g][c])
            m = float(np.median([mm[c] for mm in prep.medians[g]]))
            u = m - float(prep.rest[c])
            row = {"g": g, "T": T, "m": m, "u": u, "ratio": None, "skip": ""}
            if T < 0.05 * target:
                row["skip"] = "T < 5 % cieľa (kanál je pri tomto geste tichý)"
            elif u <= 0:
                row["skip"] = "u <= 0 (podržanie nie je nad REST)"
            else:
                row["ratio"] = target * u / T
                ratios.append(row["ratio"])
                w.append(T)
            ch.append(row)
        d = V2._wmedian(ratios, w) if ratios else 0.0
        ref[c] = prep.rest[c] + d
        rows.append({"rows": ch, "wmedian": d, "ref": float(ref[c])})
    assert np.allclose(ref, V2.stage_a(prep, templates, target)), "stage-A table disagrees with stage_a()"
    return rows


def b_path(calls_b, rest, ref0, lam, gain_final):
    """Replays stage_b's acceptance rule on the LOGGED nll values (no model call here)."""
    d0 = np.maximum(np.asarray(ref0, float) - rest, 5.0)
    out, best, g_best = [], None, np.zeros(8)
    for k, c in enumerate(calls_b):
        g = np.log(np.maximum(c["ref"] - rest, 1e-9) / d0)
        cost = c["nll"] + lam * float(np.sum(g ** 2))
        acc = best is None or cost < best - 1e-4
        if acc:
            best, g_best = cost, g
        moved = [int(i) for i in np.flatnonzero(np.abs(g - g_best) > 1e-9)] if not acc else []
        out.append({"k": k, "nll": c["nll"], "cost": cost, "best": best, "accepted": bool(acc),
                    "gain": r(np.exp(g), 4)})
    assert np.allclose(np.exp(g_best), gain_final, atol=1e-6), "replayed stage-B path does not end at the code's gain"
    return out


def run_fit(rest_block, holds, scorer, templates, window_s, budget, validate=True):
    from emg_app import calibration_v2 as V2
    log = Logger(scorer)
    orig = with_nll_log(log)
    try:
        t0 = time.time()
        res = V2.fit(rest_block, holds, log, templates=templates, time_budget=budget, window_s=window_s,
                     validate=validate)
        res["_wall"] = time.time() - t0
    finally:
        V2.nll = orig
    return res, log.calls


def decide_checks(res):
    """Every condition of decide(), with its numbers (decide() itself gives the verdict)."""
    out = []
    if "loho" in res:
        v1, v2 = res["loho"]["v1"], res["loho"]["v2"]
        out.append({"name": "LOHO: V2 nie je horšia ako V1 − 0,5 bodu", "value": f"V2 {v2*100:.1f} % vs V1 {v1*100:.1f} %",
                    "ok": not (v2 < v1 - 0.005)})
        out.append({"name": "LOHO: V2 aspoň 50 %", "value": f"{v2*100:.1f} %", "ok": not (v2 < 0.5)})
    else:
        out.append({"name": "LOHO (podržania mimo fitu)", "value": "NEPREBEHLO (menej ako 2 podržania na gesto alebo bez klasifikátora)",
                    "ok": None})
    sb, s1 = res["scores_in_sample"]["b"]["acc"], res["scores_in_sample"]["v1"]["acc"]
    if sb is not None:
        out.append({"name": "In-sample: V2 nie je o viac ako 2 body pod V1", "value": f"V2 {sb*100:.1f} % vs V1 {s1*100:.1f} %",
                    "ok": not (sb < s1 - 0.02)})
    spread = []
    for g, reps in res["medians"].items():
        a = np.vstack(reps)
        if len(a) >= 2:
            spread.append(float(np.median(np.std(a, 0) / np.maximum(np.mean(a, 0), 1.0))))
    if spread:
        out.append({"name": "Podržania sa zhodujú (medián rozptylu ≤ 45 %)", "value": f"{np.median(spread)*100:.0f} %",
                    "ok": not (float(np.median(spread)) > 0.45), "per_gesture": dict(zip(res["medians"], r(spread, 3)))})
    else:
        out.append({"name": "Podržania sa zhodujú", "value": "nedá sa merať (1 podržanie na gesto)", "ok": None})
    return out


def slim_fit(res, calls, prep, rest, window_s, lam=LAM):
    """The fit result + its logged evaluations split into phases."""
    starts = calls[:len([k for k in ("v1", "v1_pool", "templates")])]
    names = ["v1", "v1_pool", "templates"][:len(starts)]
    nb = int(res["stage_b"]["evals"]) if res["stage_b"]["evals"] else 0
    calls_b = calls[len(starts):len(starts) + nb]
    path = b_path(calls_b, np.asarray(res["rest"]), np.asarray(res["ref_a"]), lam, res["stage_b"]["gain"]) if nb else []
    return {
        "method": res["method"], "accept": bool(res["accept"]), "reason": res["reason"],
        "rest": r(res["rest"]), "ref_v1": r(res["ref_v1"]), "ref_a": r(res["ref_a"]), "ref_b": r(res["ref_b"]),
        "ref": r(res["ref"]), "start_costs": {n: c["nll"] for n, c in zip(names, starts)},
        "start_refs": {n: r(c["ref"]) for n, c in zip(names, starts)},
        "scores_in_sample": res["scores_in_sample"], "stage_b": res["stage_b"], "b_path": path,
        "loho": res.get("loho"), "loho_per_fold": res.get("loho_per_fold"), "n_holds": res["n_holds"],
        "n_windows": res["n_windows"], "seconds": res["seconds"], "notes": res["notes"],
        "decide": decide_checks(res), "window_s": window_s,
    }


# ============================================================================== compute
def compute():
    import emg_dataset_tool as T
    from emg_app import config as cfg
    from emg_app import calibration_v2 as V2
    from emg_app.calibration import calibration_record  # noqa: F401  (make_record uses it; pure)
    t_all = time.time()
    target = float(cfg.CALIBRATION_TARGET_LEVEL)
    out = {"created": time.strftime("%Y-%m-%d %H:%M"), "code": code_lines(), "target": target,
           "const": {"SKIP_START_S": V2.SKIP_START_S, "SKIP_END_S": V2.SKIP_END_S, "STRIDE_S": V2.STRIDE_S,
                     "MODEL_FS": V2.MODEL_FS, "CLAMP": list(V2.CLAMP), "PROB_CLIP": V2.PROB_CLIP,
                     "REST_WEIGHT": V2.REST_WEIGHT, "LAM": LAM, "STEPS": [0.30, 0.15, 0.07],
                     "REPS": cfg.CALIBRATION_V2_REPS, "HOLD_S": cfg.CALIBRATION_V2_HOLD_SECONDS,
                     "BUDGET_S": cfg.CALIBRATION_V2_SECONDS, "REST_S": cfg.CALIBRATION_REST_SECONDS,
                     "NOMINAL_RATE": float(T.nominal_rate())},
           "colors": {g: cfg.label_color(g) for g in ["REST"] + SWEEP_GESTURES}}

    print("loading dataset ...", flush=True)
    recs_raw = T.load_dataset(DATA_ROOT, stage="raw")
    recs_all = T.load_dataset(DATA_ROOT, stage="prefer_trimmed")
    templates, tsrc = load_templates_readonly(recs_all)
    out["templates"] = {g: r(v, 1) for g, v in templates.items()}
    out["templates_source"] = tsrc

    # ---------------------------------------------------------------- 1) real V1 sweep raw signal
    z = np.load(os.path.join(DATA_ROOT, "Dano", "adaptation_signal.npz"))
    fs = float(z["fs"])
    blocks = [np.asarray(z[f"b{i}"], float) for i in range(int(z["n"]))]
    log_recs = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "Dano", "calibration_log.jsonl"), encoding="utf-8")]
    rec00 = [d["record"] for d in log_recs if str(d["record"].get("created_iso", "")).startswith("2026-12-04T00:39")][0]
    per = rec00["gesture_sweep"]["per_gesture"]
    labels_b = ["REST"]
    for b in blocks[1:]:
        p95 = np.percentile(b, 95, axis=0)
        best = min(per, key=lambda g: float(np.abs(np.asarray(per[g]["levels"]) - p95).max()))
        assert float(np.abs(np.asarray(per[best]["levels"]) - p95).max()) < 1.0, "sweep block not identified"
        labels_b.append(best)
    assert len(set(labels_b)) == len(labels_b)
    holds_rs = {g: [(blocks[i], np.arange(len(blocks[i])) / fs)] for i, g in enumerate(labels_b) if g != "REST"}
    sc, win_s, pred = load_scorer()
    print(f"scorer: labels {sc.labels}, window {win_s} s", flush=True)
    prep_rs = V2.prepare(blocks[0], holds_rs, win_s)
    rs = {"fs": fs, "order": labels_b, "created": rec00["created_iso"], "source": rec00["source"],
          "log_rest": r(rec00["rest"]), "log_reference": r(rec00["reference"]),
          "blocks": {g: np.asarray(blocks[i]).astype(int).tolist() for i, g in enumerate(labels_b)},
          "medians": {g: r(v[0], 1) for g, v in prep_rs.medians.items()},
          "p95": {g: r(v[0], 1) for g, v in prep_rs.p95.items()}, "rest": r(prep_rs.rest, 1),
          "n_windows": int(len(prep_rs.y)), "windows": {}}
    for g, reps in holds_rs.items():
        wt, st = window_times(reps[0][1], win_s, V2.SKIP_START_S, V2.SKIP_END_S)
        assert len(wt) == len(V2._cut(reps[0][0], reps[0][1], win_s)[0])
        rs["windows"][g] = {"win": r(wt, 3), "steady": r(st, 3)}
    print("fit on the real V1 sweep (1 hold per gesture) ...", flush=True)
    res_rs, calls_rs = run_fit(blocks[0], holds_rs, sc, templates, win_s, float(cfg.CALIBRATION_V2_SECONDS))
    rs["fit"] = slim_fit(res_rs, calls_rs, prep_rs, prep_rs.rest, win_s)
    out["real_sweep"] = rs

    # ---------------------------------------------------------------- 2) the real V2 sweep result (no raw)
    rep = jload(os.path.join(DATA_ROOT, "Dano", "calibration_v2_report.json"))
    fake = V2.Prepared(np.zeros((1, 1, 8)), np.asarray(["X"]), np.zeros(1, int), np.asarray(rep["rest"], float),
                       {g: [np.asarray(m, float) for m in v] for g, v in rep["medians"].items()}, {}, 1.0)
    ref_a_now = V2.stage_a(fake, templates)
    out["real_v2"] = {k: rep.get(k) for k in ("method", "rest", "ref_v1", "ref_a", "ref", "accept", "reason",
                                               "n_holds", "n_windows", "n_rest", "n_effort", "created", "steps",
                                               "medians", "stage_b", "scores_in_sample", "loho")}
    out["real_v2"]["ref_a_recomputed_now"] = r(ref_a_now)
    out["real_v2"]["ref_a_max_rel_diff"] = float(np.max(np.abs(ref_a_now - np.asarray(rep["ref_a"])) /
                                                     np.asarray(rep["ref_a"])))
    out["real_v2"]["stage_a_table"] = stage_a_table(fake, templates, target)
    cal_now = jload(os.path.join(DATA_ROOT, "Dano", "calibration.json"))
    out["real_v2"]["calibration_json"] = {k: cal_now.get(k) for k in
                                          ("created_iso", "source", "calibration_version", "method_v2",
                                           "v2_accepted", "v2_reason", "v2_loho", "v2_gain", "v2_holds",
                                           "rest", "reference")}

    # ---------------------------------------------------------------- 3) stand-in V2 holds (Dano) + real fit
    rest_b, holds, names, rest_name = pick_holds(recs_raw, "Dano", SWEEP_GESTURES, REPS)
    prep = V2.prepare(rest_b, holds, win_s)
    prep10 = V2.prepare(rest_b, holds, 1.0)
    si = {"person": "Dano", "rest_name": rest_name, "names": names, "rest_block": rest_b.astype(int).tolist(),
          "holds": {}, "medians": {}, "p95": {}, "rest": r(prep.rest, 1), "n_windows": int(len(prep.y)),
          "n_windows_1s": int(len(prep10.y)), "n_holds": prep.n_holds}
    for g, reps in holds.items():
        si["holds"][g] = []
        for k, (e, t) in enumerate(reps):
            W, steady = V2._cut(e, t, win_s)
            wt, st = window_times(t, win_s, V2.SKIP_START_S, V2.SKIP_END_S)
            W1, _ = V2._cut(e, t, 1.0)
            wt1, _ = window_times(t, 1.0, V2.SKIP_START_S, V2.SKIP_END_S)
            assert len(wt) == len(W) and len(wt1) == len(W1)
            my_med = np.median(steady, axis=0)
            assert np.allclose(my_med, prep.medians[g][k]), "median differs from prepare()"
            si["holds"][g].append({"t": r(t, 3), "emg": e.astype(int).tolist(), "win": r(wt, 3), "win_1s": r(wt1, 3),
                                   "steady": r(st, 3), "median": r(my_med, 1),
                                   "p95": r(prep.p95[g][k], 1), "dur": float(t[-1])})
    t_rest = np.arange(len(rest_b)) / float(T.nominal_rate())
    wtr, str_ = window_times(t_rest, win_s, 0.2, 0.1)
    assert len(wtr) == int((prep.y == "REST").sum())
    si["rest_windows"] = {"win": r(wtr, 3), "steady": r(str_, 3), "t": r(t_rest, 3)}
    allp = np.vstack([e for reps in holds.values() for e, _ in reps])
    si["v1_pool"] = r(np.percentile(allp, 95, axis=0), 1)
    si["v1_pool_n"] = int(len(allp))
    si["v1"] = r(V2.stage_v1(prep), 1)
    si["stage_a_table"] = stage_a_table(prep, templates, target)

    print("fit on the stand-in holds (Dano) ...", flush=True)
    res, calls = run_fit(rest_b, holds, sc, templates, win_s, float(cfg.CALIBRATION_V2_SECONDS))
    si["fit"] = slim_fit(res, calls, prep, prep.rest, win_s)
    rec = V2.make_record(res, person_id="Dano", fs=None)
    si["record"] = {k: (r(v) if isinstance(v, (list, np.ndarray)) and k in ("rest", "reference") else v)
                    for k, v in rec.items() if k not in ("channel_names",)}

    # per-window probabilities under v1 / start / final
    yi = np.asarray([sc.labels.index(v) if v in sc.labels else -1 for v in prep.y])
    pw = {}
    for tag, ref in (("v1", res["ref_v1"]), ("start", res["ref_a"]), ("final", res["ref_b"])):
        P = sc.probs_for(prep.W, prep.rest, np.asarray(ref, float))
        pw[tag] = {"p_true": r(P[np.arange(len(yi)), yi], 3), "pred": [sc.labels[i] for i in P.argmax(1)]}
    si["per_window"] = {"y": prep.y.tolist(), "hold": prep.hold.tolist(), **pw}

    # one window, before / after the map
    g0 = "WAVE_LEFT" if "WAVE_LEFT" in holds else list(holds)[0]
    W0, _ = V2._cut(*holds[g0][0], win_s)
    w = W0[len(W0) // 2]
    ex = {"gesture": g0, "hold": 0, "index": int(len(W0) // 2), "raw": r(w, 1)}
    for tag, ref in (("v1", res["ref_v1"]), ("final", res["ref_b"])):
        scale = np.maximum(np.asarray(ref, float) - prep.rest, 1.0)
        mapped = np.maximum((w - prep.rest) * (target / scale), 0.0)      # = level_features_batch line 131
        F = V2.level_features_batch(w[None], prep.rest, np.asarray(ref, float))
        P = sc.probs(F)[0]
        ex[tag] = {"mapped": r(mapped, 1), "feat_mean": r(F[0, :8], 1), "feat_share": r(F[0, 32:40], 3),
                   "probs": dict(zip(sc.labels, r(P, 3)))}
    si["example_window"] = ex

    # cost landscape per channel around the final reference
    print("cost landscape ...", flush=True)
    cw = np.ones(len(sc.labels))
    cw[sc.labels.index("REST")] = V2.REST_WEIGHT
    keep = yi >= 0
    ref_b = np.asarray(res["ref_b"], float)
    land = []
    for c in range(8):
        row = []
        for k in GAIN_GRID:
            ref = ref_b.copy()
            ref[c] = prep.rest[c] + (ref_b[c] - prep.rest[c]) * k
            P = sc.probs_for(prep.W[keep], prep.rest, ref)
            row.append({"gain": float(k), "nll": V2.nll(P, yi[keep], cw), "acc": V2.accuracy(P, yi[keep])})
        land.append(row)
        print(f"  CH{c+1} done", flush=True)
    si["landscape"] = land

    # a longer stage B (same code, longer budget) -- to show what 20 s does not reach
    print("long stage B (120 s) ...", flush=True)
    log = Logger(sc)
    orig = with_nll_log(log)
    try:
        ref_long, info_long = V2.stage_b(prep, log, np.asarray(res["ref_a"], float), time_budget=120.0)
    finally:
        V2.nll = orig
    si["long_b"] = {"info": info_long, "ref": r(ref_long),
                    "path": b_path(log.calls, prep.rest, np.asarray(res["ref_a"]), LAM, info_long["gain"])}
    P = sc.probs_for(prep.W[keep], prep.rest, ref_long)
    si["long_b"]["acc_in_sample"] = V2.accuracy(P, yi[keep])
    out["standin"] = si

    # ---------------------------------------------------------------- 4) Barbora (not in V4 training)
    print("fit on Barbora (held out of the V4 training) ...", flush=True)
    rb, hb, nb, rnb = pick_holds(recs_raw, "Barbora", SWEEP_GESTURES, REPS)
    tmpl_b = V2.templates_from_recordings(recs_all, exclude=("Barbora",))
    prep_b = V2.prepare(rb, hb, win_s)
    res_bb, calls_bb = run_fit(rb, hb, sc, tmpl_b, win_s, float(cfg.CALIBRATION_V2_SECONDS))
    out["barbora"] = {"names": nb, "rest_name": rnb, "fit": slim_fit(res_bb, calls_bb, prep_b, prep_b.rest, win_s),
                      "templates": "templates_from_recordings(exclude=Barbora)"}

    # ---------------------------------------------------------------- 5) benchmarks (files)
    bench = jload(os.path.join(SRC, "results", "calib_v2_bench.json"))
    abl = jload(os.path.join(SRC, "results", "calib_v2_ablation_k3.json"))
    bm = {}
    for k in ("1", "3", "5"):
        bm[k] = {}
        for m in ("v1", "v1_pool", "v2a", "v2", "oracle"):
            xs = {P: v[k][m]["acc"] * 100 for P, v in bench.items() if v.get(k) and m in v[k]}
            bm[k][m] = {"mean": float(np.mean(list(xs.values()))) if xs else None, "people": xs}
    out["bench"] = bm
    out["ablation"] = {P: {kk: vv * 100 for kk, vv in v.items()} for P, v in abl.items()}
    out["model"] = {"ids": ML_IDS, "labels": sc.labels, "window_s": win_s, "adapt": sc.adapt is not None,
                    "calibration_mode": pred.calibration_mode}
    out["seconds_total"] = time.time() - t_all
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    print("written", OUT_JSON, f"{os.path.getsize(OUT_JSON)/1e6:.2f} MB, {out['seconds_total']:.0f} s", flush=True)
    return out


# ============================================================================== page
def render(data):
    tpl_path = os.path.join(SRC, "tools", "make_calib_v2_visual.py")
    src = open(tpl_path, encoding="utf-8").read()
    tpl = src.split("#@@TEMPLATE_START@@\n", 1)[1].split("#@@TEMPLATE_END@@", 1)[0]
    tpl = tpl[tpl.index("<!doctype"):tpl.rindex("</html>") + 7]
    page = tpl.replace("/*@@DATA@@*/null", json.dumps(data, ensure_ascii=False))
    with open(OUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(page)
    print("written", OUT_HTML, f"{len(page)/1e6:.2f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true", help="only rebuild the HTML from results/calib_v2_visual.json")
    a = ap.parse_args()
    data = jload(OUT_JSON) if a.render else compute()
    render(data)


if __name__ == "__main__":
    main()

# The page template follows. It is kept inside this file on purpose (one generator file).
TEMPLATE = r'''
#@@TEMPLATE_START@@
<!doctype html>
<html lang="sk"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kalibrácia V2 – krok za krokom na skutočných signáloch (mimo článku)</title>
<style>
:root{--bg:#0e1217;--p:#171c24;--p2:#1e2530;--t:#e6e9ee;--m:#97a1b1;--ml:#3b82f6;--nn:#f59e0b;--g:#22c55e;--r:#ef4444;--line:#2a3140;--v1:#94a3b8;--v2:#3b82f6;--a:#14b8a6}
*{box-sizing:border-box}
body{background:var(--bg);color:var(--t);font:15px/1.6 system-ui,Segoe UI,Roboto,sans-serif;max-width:1200px;margin:0 auto;padding:18px 22px 80px}
h1{font-size:29px;margin:10px 0 6px}
h2{font-size:23px;margin:54px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:17px;margin:26px 0 6px;color:#cdd5e2}
p{margin:8px 0} ul{margin:6px 0 6px 0;padding-left:22px} li{margin:3px 0}
code{background:#242c3a;padding:1px 5px;border-radius:4px;font-size:13px}
.ban{background:linear-gradient(90deg,#b91c1c,#ea580c);color:#fff;font-weight:900;font-size:19px;line-height:1.35;text-transform:uppercase;text-align:center;padding:14px 18px;border-radius:12px;border:3px solid #fecaca;margin:12px 0 18px}
.card{background:var(--p);border-radius:12px;padding:14px 18px;margin:14px 0;border:1px solid var(--line)}
.note{color:var(--m);font-size:13px}
.warn{background:#2a1d12;border:1px solid #7c4a12;border-left:5px solid var(--nn);border-radius:8px;padding:10px 14px;margin:12px 0}
.bad{background:#2a1416;border:1px solid #7f1d1d;border-left:5px solid var(--r);border-radius:8px;padding:10px 14px;margin:12px 0}
.ok{background:#12261b;border:1px solid #14532d;border-left:5px solid var(--g);border-radius:8px;padding:10px 14px;margin:12px 0}
.kpi{display:flex;gap:12px;flex-wrap:wrap}.kpi>div{background:var(--p);padding:10px 16px;border-radius:12px;flex:1;min-width:190px;border:1px solid var(--line)}
.kpi big{display:block;font-size:25px;font-weight:700}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{padding:5px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{color:var(--m);font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.pos{color:var(--g)}.neg{color:var(--r)}.dim{color:var(--m)}
nav{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}nav a{background:var(--p2);color:#cfd8e6;text-decoration:none;padding:4px 10px;border-radius:999px;font-size:13px;border:1px solid var(--line)}nav a:hover{background:#2b3547}
.tag{display:inline-block;font-size:11px;font-weight:700;letter-spacing:.3px;padding:1px 7px;border-radius:999px;margin-right:4px;vertical-align:1px;white-space:nowrap}
.t-real{background:#14532d;color:#bbf7d0}.t-stand{background:#7c4a12;color:#fde68a}.t-code{background:#1e3a8a;color:#bfdbfe}.t-ill{background:#4c1d95;color:#ddd6fe}.t-file{background:#334155;color:#e2e8f0}
.ctl{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:4px 0}
.ctl .lab{color:var(--m);font-size:12.5px;min-width:64px}
.ctl button{background:#2b3547;color:var(--t);border:1px solid #3a465c;border-radius:6px;padding:3px 10px;font-size:13px;cursor:pointer}
.ctl button:hover{background:#38455c}.ctl button.on{background:var(--ml);border-color:var(--ml);color:#fff}
.steps{display:flex;gap:4px;flex-wrap:wrap;margin:6px 0}
.steps button{flex:1;min-width:112px;background:#1b2230;border:1px solid #33405a;color:#cbd5e1;border-radius:8px;padding:6px 6px;font-size:12.5px;cursor:pointer;text-align:center}
.steps button.on{background:var(--ml);color:#fff;border-color:var(--ml)}
.steps button.done{border-color:#3b82f680}
input[type=range]{accent-color:var(--ml);width:100%}
.player{display:grid;grid-template-columns:1fr 360px;gap:14px}
@media(max-width:980px){.player{grid-template-columns:1fr}}
.info{background:var(--p2);border-radius:10px;padding:10px 14px;border:1px solid var(--line);font-size:14px}
.info h4{margin:8px 0 2px;color:#93c5fd;font-size:13px;text-transform:uppercase;letter-spacing:.4px}
.info .out{font-variant-numeric:tabular-nums}
svg{display:block;width:100%;height:auto}
svg text{fill:#dfe6f2;font-size:12px;font-family:system-ui,Segoe UI,sans-serif}
svg .dm{fill:#97a1b1}svg .sm{font-size:10.5px}svg .bd{font-weight:700}
#tip{position:fixed;pointer-events:none;background:#0b0f15ee;border:1px solid #3a465c;border-radius:8px;padding:6px 9px;font-size:12.5px;line-height:1.45;display:none;z-index:9;max-width:360px;font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}@media(max-width:900px){.grid4{grid-template-columns:repeat(2,1fr)}}
pre{background:#0b0f15;border:1px solid var(--line);border-radius:8px;padding:10px;overflow:auto;font-size:12px;max-height:380px}
.chip{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;margin:2px;border:1px solid #ffffff22}
.legend span{margin-right:12px;font-size:12.5px;white-space:nowrap}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:4px;vertical-align:-1px}
</style></head><body>
<div id="tip"></div>
<div class="ban">Mimo článku – interná dokumentácia robot control. Kalibrácia V2 do detailu.</div>
<h1>Kalibrácia V2 – krok za krokom, na skutočných signáloch</h1>
<p class="note" id="hdr"></p>
<nav>
<a href="#zdroj">Odkiaľ sú dáta</a><a href="#prehravac">Prehrávač krokov</a><a href="#zbiera">1. Čo sa zbiera</a><a href="#vytahuje">2. Čo sa vyťahuje</a>
<a href="#mapa">3. Mapa</a><a href="#sablony">Šablóny</a><a href="#stageA">Štádium A</a><a href="#multistart">Multi-start</a><a href="#stageB">Štádium B</a><a href="#brana">Brána</a><a href="#zaznam">Záznam</a>
<a href="#hlada">4. Čo to hľadá</a><a href="#nepouzije">5. Čo sa nepoužije</a><a href="#porovnanie">6. V1 vs V2</a><a href="#slovnik">Slovníček</a>
</nav>

<h2 id="zdroj">Odkiaľ sú dáta – prečítaj ako prvé</h2>
<div class="card">
<p>Každý graf a tabuľka má štítok, z čoho je:</p>
<ul>
<li><span class="tag t-real">SKUTOČNÝ SWEEP</span> signál alebo výsledok, ktorý vznikol pri naozajstnej kalibrácii s náramkom.</li>
<li><span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span> skutočný signál z datasetu (klipy gest), ktorý <b>hrá úlohu</b> podržaní zo sweepu V2. Nie je to sweep.</li>
<li><span class="tag t-code">VÝSTUP KÓDU</span> číslo vypočítal skutočný kód <code>emg_app/calibration_v2.py</code> na týchto dátach (nie ručný prepočet).</li>
<li><span class="tag t-ill">ILUSTRÁCIA</span> vysvetľujúci obrázok; čísla v ňom sú z dát, ale kreslenie/prepočet robí táto stránka.</li>
<li><span class="tag t-file">SÚBOR</span> čísla prečítané zo súboru v <code>results/</code> (staršie merania).</li>
</ul>
<div class="bad"><b>Surové podržania zo sweepu V2 sa nikde neukladajú.</b>
<ul>
<li><code>robot_control/calibrator.py</code> drží podržania len v pamäti (<code>self.takes</code>). Na disk zapíše iba výsledok: <code>calibration.json</code>, riadok v <code>calibration_log.jsonl</code> a <code>calibration_v2_report.json</code> (mediány podržaní, rest, ref – bez signálu).</li>
<li>Preto sú grafy „surového signálu podržaní V2" postavené zo <b>zástupných nahrávok</b>: 3 klipy na gesto z datasetu (každý skrátený na prvé 3 s, ako trvá podržanie V2).</li>
<li>Jediný uložený <b>surový signál zo skutočného sweepu</b> je <code>datasets/Dano/adaptation_signal.npz</code>: sweep <b>V1</b> (REST + 7 gest, <b>1 podržanie</b> po 2,5 s), uložený aplikáciou pri kalibrácii <span id="rsdate"></span>. Bez časových značiek – čas je dopočítaný z frekvencie.</li>
</ul></div>
<div id="srcList"></div>
</div>

<div class="kpi" id="kpi"></div>

<h2 id="prehravac">Prehrávač: celý algoritmus krok za krokom</h2>
<p><span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span><span class="tag t-code">VÝSTUP KÓDU</span> Dano, 3 podržania na gesto, skutočné <code>fit()</code> proti nasadenému ML hlasovaniu ROB_CONTROL_V4.</p>
<div class="card">
<div class="ctl"><span class="lab">Gesto</span><span id="pGest"></span></div>
<div class="ctl"><span class="lab">Podržanie</span><span id="pHold"></span></div>
<div class="ctl"><span class="lab">Kanál</span><span id="pCh"></span></div>
<div class="steps" id="pSteps"></div>
<div class="ctl"><button id="pPlay">▶ Prehrať</button><input type="range" id="pRange" min="0" max="7" step="1" value="0" style="flex:1"><span class="note" id="pStepTxt"></span></div>
<div class="player"><div id="pStage"></div><div class="info" id="pInfo"></div></div>
</div>

<h2 id="zbiera">1. Čo sa zbiera</h2>
<div class="card">
<ul>
<li><b>Plán V2:</b> najprv <b>REST</b> (uvoľnená ruka, <span class="v" data-k="REST_S"></span> s), potom každé gesto <b><span class="v" data-k="REPS"></span>×</b> po <b><span class="v" data-k="HOLD_S"></span> s</b> (dá sa nastaviť 2–8×, <code id="c_build_steps"></code>).</li>
<li>Poradie je „kolo po kole": FIST#1, OPEN#1, … potom FIST#2, … Skutočný plán z posledného sweepu V2 Dana <span class="tag t-real">SKUTOČNÝ SWEEP</span>:</li>
</ul>
<div id="planChips"></div>
<ul>
<li>Každé podržanie má <b>3 časti</b>: <b>nástup</b> (prvých <span class="v" data-k="SKIP_START_S"></span> s – ruka sa ešte hýbe), <b>ustálená časť</b> (to, čo sa použije) a <b>uvoľnenie</b> (posledných <span class="v" data-k="SKIP_END_S"></span> s).</li>
<li>Sivé pásy v grafe = časť, ktorá sa <b>zahodí</b>. Svetlý pás v strede = ustálená časť.</li>
</ul>
<h3><span class="tag t-real">SKUTOČNÝ SWEEP</span> Surový signál zo skutočného sweepu (V1, 1 podržanie, 2,5 s)</h3>
<div class="ctl"><span class="lab">Gesto</span><span id="rsGest"></span></div>
<div id="rsPlot"></div>
<p class="note">Os Y = surové čísla z náramku (counts). 8 čiar = 8 kanálov. Prejdi myšou nad grafom – ukáže hodnoty. Toto je sweep V1 (jedno podržanie 2,5 s); V2 by rovnaké gesto chcela 3× po 3 s. Tmavé pásy ukazujú, čo by V2 z tohto podržania zahodila.</p>
<h3><span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span> REST záznam použitý v ďalších krokoch</h3>
<div id="restPlot"></div>
<p class="note" id="restNote"></p>
</div>

<h2 id="vytahuje">2. Čo sa z toho vyťahuje</h2>
<div class="card">
<ul>
<li><b>rest[c]</b> = <b>medián</b> REST záznamu pre kanál c. <i>Medián</i> = prostredná hodnota, keď čísla zoradíš (polovica je menšia, polovica väčšia). Jedna špička ho nepohne.</li>
<li><b>Medián ustálenej časti</b> každého podržania: 8 čísel na podržanie (jedno na kanál). Toto je hlavný vstup V2.</li>
<li><b>p95</b> celého podržania (vrátane nástupu): <i>p95</i> = hodnota, pod ktorou je 95 % vzoriek („skoro maximum"). Používa sa <b>len</b> pre V1 kandidáta a zálohu.</li>
<li><b>v1</b> = pre každý kanál najväčšie (cez gestá) z mediánu p95 cez podržania (<code id="c_stage_v1"></code>).</li>
<li><b>v1_pool</b> = p95 zo <b>všetkých</b> vzoriek všetkých podržaní dokopy (<code id="c_multistart"></code>).</li>
<li><b>Okná</b>: ustálená časť sa prevzorkuje na 60 Hz a nareže na okná. Okno = krátky úsek signálu, ktorý dostane klasifikátor naraz. Krok medzi oknami 0,12 s (= 7 vzoriek pri 60 Hz). <code id="c__cut"></code>, <code id="c_prepare"></code>.</li>
<li>Dĺžka okna = okno nasadeného modelu. <code>prepare()</code> má predvolené 1,0 s, ale robot volá <code>fit(..., window_s=pred.window_seconds())</code> (<code id="c__scorer"></code>) a modely V4 majú <b id="winS"></b>.</li>
<li><b>REST okná</b> vznikajú z REST záznamu (zahodí sa len prvých 0,2 s a posledných 0,1 s – pri REST nie je nástup) <code id="c_rest_windows"></code>.</li>
</ul>
<div class="ctl"><span class="lab">Gesto</span><span id="exGest"></span></div>
<div class="grid2"><div id="exTable"></div><div id="exBars"></div></div>
<div id="winTable"></div>
<h3><span class="tag t-real">SKUTOČNÝ SWEEP</span><span class="tag t-code">VÝSTUP KÓDU</span> Mediány podržaní zo skutočného sweepu V2 (Dano, <span id="rv2date"></span>)</h3>
<p class="note">Tieto čísla zapísal kód do <code>datasets/Dano/calibration_v2_report.json</code>. Surový signál k nim neexistuje. Každý riadok = jedno podržanie, farba bunky = výška (svetlejšie = vyššie).</p>
<div id="rv2Med"></div>
</div>

<h2>3. Ako sa to použije na kalibráciu – celý reťazec</h2>
<h3 id="mapa">3.1 Afinná mapa (to, čo kalibrácia nakoniec robí)</h3>
<div class="card">
<ul>
<li>Kalibrácia sú len <b>dve čísla na kanál</b>: <code>rest[c]</code> a <code>ref[c]</code>. V2 mení iba <code>ref</code>; <code>rest</code> je vždy medián REST.</li>
<li>Každá vzorka sa prepočíta: <b>y = max((x − rest) · cieľ / (ref − rest), 0)</b>, cieľ = <code>CALIBRATION_TARGET_LEVEL</code> = <b id="tgt"></b> (<code id="c_level_features_batch"></code>).</li>
<li>Po slovensky: „pokoj je 0, hodnota <code>ref</code> je <span class="tgt2"></span>". Ak je <code>ref</code> príliš <b>nízko</b>, signál po mape vyjde <b>príliš veľký</b>; ak príliš <b>vysoko</b>, vyjde <b>malý</b>.</li>
<li>Potom pásmový filter a 50 „level" príznakov (priemer, medián, p90, std, podiel kanála, log priemeru, súčet, fokalita). Tie idú do lesov.</li>
</ul>
<div class="ctl"><span class="lab">Kanál</span><span id="mapCh"></span></div>
<div class="grid2"><div id="mapPlot"></div><div id="mapProb"></div></div>
<p class="note" id="mapNote"></p>
</div>

<h3 id="sablony">3.2 Šablóny <code>class_templates</code> – čo model „očakáva"</h3>
<div class="card">
<ul>
<li><i>Šablóna</i> = pre každé gesto a kanál typická kalibrovaná hladina, ktorú vyrobili ľudia v tréningových dátach (medián cez nahrávky; každý človek na svojej odvodenej kalibrácii) <code id="c_templates_from_recordings"></code>.</li>
<li>Je to „ako by mal vyzerať FIST po kalibrácii". V2 hľadá také <code>ref</code>, aby tvoje podržania na tieto šablóny sadli.</li>
<li id="tsrc"></li>
</ul>
<div id="tmplHeat"></div>
</div>

<h3 id="stageA">3.3 Štádium A – rýchly odhad z mediánov (bez modelu)</h3>
<div class="card">
<ul>
<li>Pre kanál c a gesto g: <b>u</b> = (medián mediánov podržaní) − rest. <b>T</b> = šablóna.</li>
<li>Odhad: <b>ref − rest = cieľ · u / T</b>. To je „aké <code>ref</code> by spravilo, že tvoje gesto g vyjde presne ako šablóna".</li>
<li>Každé gesto dá jeden odhad. Zoberie sa <b>vážený medián</b> (váha = T: gestá, kde je kanál hlasný, majú väčšie slovo) <code id="c__wmedian"></code>.</li>
<li>Preskočí sa gesto, kde <b>T &lt; 5 % cieľa</b> (kanál je pri ňom tichý – nič nehovorí) alebo kde <b>u ≤ 0</b> (podržanie nie je nad pokojom) <code id="c_stage_a"></code>.</li>
</ul>
<div class="ctl"><span class="lab">Dáta</span><span id="saSrc"></span></div>
<div class="ctl"><span class="lab">Kanál</span><span id="saCh"></span></div>
<div class="grid2"><div id="saTable"></div><div id="saPlot"></div></div>
<p class="note" id="saNote"></p>
</div>

<h3 id="multistart">3.4 Multi-start – odkiaľ začne hľadanie</h3>
<div class="card">
<ul>
<li>Traja kandidáti: <b>v1</b>, <b>v1_pool</b>, <b>templates</b> (= štádium A). Všetci sú „upravení" funkciou <code>_sane</code>: ref je aspoň rest + 20 <code id="c__sane"></code>.</li>
<li>Každý sa ohodnotí <b>NLL</b> na všetkých oknách (<code id="c_start_costs"></code>). <i>NLL</i> (negatívna log-vierohodnosť) = „ako veľmi je model prekvapený správnou odpoveďou". 0 = istý a správny; čím väčšie, tým horšie. Pravdepodobnosť sa oreže na min. 0,02 (jedno okno nemôže pokaziť všetko), každé gesto má rovnakú váhu a REST váhu 1,5.</li>
<li>Vyhrá kandidát s <b>najnižším NLL</b> a štádium B začne z neho.</li>
</ul>
<div class="grid2"><div id="msBars"></div><div id="msRefs"></div></div>
</div>

<h3 id="stageB">3.5 Štádium B – doladenie proti skutočnému modelu</h3>
<div class="card">
<ul>
<li>Pre každý kanál je jeden <b>gain</b> (zosilnenie): <code>ref − rest = (štart − rest) · gain</code>. Gain 1 = bez zmeny, 2 = dvojnásobok, 0,5 = polovica. Navyše jeden <b>globálny gain</b> pre všetky kanály naraz.</li>
<li><b>Coordinate descent</b> = skúšaj po jednom: kanál 1 trochu hore, trochu dole; ak sa cena zlepší, nechaj to a choď ďalej. Kroky v log-mierke <b>0,30 → 0,15 → 0,07</b> (najprv veľké, potom jemné).</li>
<li><b>Cena</b> = NLL + <b>λ · Σ (log gain)²</b>, λ = 0,01: malá pokuta za vzďaľovanie od štartu (pri 3 podržaniach je ľahké „preučiť sa").</li>
<li>Gain je obmedzený na <b>0,5× až 2×</b> (<code id="c_CLAMP"></code>). Časový limit <b><span class="v" data-k="BUDGET_S"></span> s</b> (<code id="c_stage_b"></code>).</li>
</ul>
<div class="grid2"><div id="sbTrace"></div><div id="sbGain"></div></div>
<p class="note" id="sbNote"></p>
</div>

<h3 id="brana">3.6 Brána leave-one-hold-out – prijme sa V2, alebo sa vráti V1?</h3>
<div class="card">
<ul>
<li><i>Leave-one-hold-out (LOHO)</i>: 3× zopakuj celé hľadanie <b>bez</b> jedného podržania každého gesta a otestuj na tom vynechanom. Tak sa zistí, či V2 funguje aj na podržaniach, ktoré „nevidela" (<code id="c_loho"></code>).</li>
<li>To isté sa spraví pre V1 z rovnakých podržaní. Porovná sa presnosť na vynechaných oknách (bez REST).</li>
<li>Pozor: v LOHO štádium B štartuje vždy zo štádia A (templates), nie z víťaza multi-startu – testuje sa teda trochu iný postup než ten, ktorý sa uloží.</li>
<li><code>decide()</code> (<code id="c_decide"></code>) <b>odmietne V2</b>, ak platí čokoľvek z tohto:</li>
</ul>
<ol>
<li>LOHO V2 &lt; LOHO V1 − 0,5 bodu,</li>
<li>LOHO V2 &lt; 50 %,</li>
<li>presnosť V2 na všetkých oknách (in-sample) &lt; V1 − 2 body,</li>
<li>podržania sa veľmi líšia: medián (std/priemer) cez kanály a gestá &gt; 45 %.</li>
</ol>
<ul><li>Ak sa V2 odmietne, uložia sa čísla V1 z rovnakých podržaní. Ak záznam V2 neprejde <code>validate_calibration</code>, tiež sa použije V1 (<code id="c__fit_v2"></code>).</li></ul>
<div id="gateTables"></div>
</div>

<h3 id="zaznam">3.7 Výsledný záznam (<code>make_record</code>)</h3>
<div class="card">
<ul>
<li>Rovnaký tvar ako V1 (<code>rest[]</code>, <code>reference[]</code>), takže tréning, živý klasifikátor aj NN to čítajú bez zmeny. V2 len pridá metadáta (<code id="c_make_record"></code>).</li>
<li>Nižšie: záznam, ktorý by <code>make_record()</code> vytvoril z fitu na zástupných podržaniach. <b>Nikam sa neuložil.</b></li>
</ul>
<pre id="recPre"></pre>
</div>

<h2 id="hlada">4. Čo celá úloha HĽADÁ</h2>
<div class="card">
<ul>
<li>Hľadá sa <b>8 čísel</b>: <code>ref[1..8]</code>.</li>
<li>Cieľ: keď sa tvoje podržania prepočítajú cez mapu, <b>nasadený klasifikátor</b> má na každom okne povedať <b>správne gesto</b> (to, ktoré sa práve cvičilo) a byť si tým istý.</li>
<li>Prečo to ide: počas kalibrácie <b>vieme</b>, aké gesto ukazuješ – každé okno je označený príklad.</li>
<li>Graf: <b>„krajina" ceny</b> pre každý kanál. Ostatných 7 kanálov je pevne na výsledku V2; mení sa len jeden gain od 0,5× do 2×. Nižšie = lepšie. Tenká zelená čiara = presnosť (horný okraj grafu = 100 %, spodný = 0 %).</li>
</ul>
<p><span class="tag t-code">VÝSTUP KÓDU</span> každý bod = skutočné <code>Scorer.probs_for</code> + <code>nll</code> s nasadeným ML hlasovaním V4 na oknách zástupných podržaní (bez penalty λ).</p>
<div class="grid4" id="land"></div>
<p class="note" id="landNote"></p>
</div>

<h2 id="nepouzije">5. Čo sa NEpoužije</h2>
<div class="card">
<ul>
<li><b>Dynamika</b>: ako rýchlo signál rastie, kmitá alebo padá. Štádium A berie len medián (jedno číslo na kanál a podržanie).</li>
<li><b>Nástup a uvoľnenie</b>: prvých 0,5 s a posledných 0,3 s každého podržania sa zahodí – ani do mediánu, ani do okien.</li>
<li><b>Vzťahy medzi kanálmi</b>: každý kanál má vlastné <code>ref</code>; kalibrácia nevie „otočiť" náramok ani zmiešať kanály (permutácia nie je zmena mierky).</li>
<li><b>Tvar v okne</b> sa síce do modelu dostane (príznaky), ale kalibrácia mení iba mierku kanála – tvar nevie opraviť.</li>
<li><b>p95</b> sa vo V2 použije len pre kandidátov v1 / v1_pool a ako záloha.</li>
<li><b>Neurónová sieť</b>: <code>Calibrator._scorer</code> vie použiť len ML model (<code>pred.model.predict_proba</code>). Keď robot beží s NN, štádium B nemá proti čomu ladiť (viď sekcia 6).</li>
</ul>
</div>

<h2 id="porovnanie">6. V1 vs V2</h2>
<div class="card">
<h3><span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span><span class="tag t-code">VÝSTUP KÓDU</span> Referencie na kanál</h3>
<div id="refCmp"></div>
<h3><span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span><span class="tag t-code">VÝSTUP KÓDU</span> Každé okno: pravdepodobnosť správneho gesta</h3>
<p class="note">Každý stĺpik = jedno okno. Výška = pravdepodobnosť správneho gesta od modelu. Hore V1, dole výsledok V2. Farba = gesto. Červená bodka pod stĺpikom = model povedal iné gesto.</p>
<div id="pwPlot"></div>
<div id="pwTable"></div>
<h3><span class="tag t-real">SKUTOČNÝ SWEEP</span> Fit na skutočnom sweepe V1 (1 podržanie na gesto)</h3>
<div id="rsFit"></div>
<h3><span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span> Barbora – človek, ktorého model V4 nikdy nevidel</h3>
<div id="barb"></div>
<h3><span class="tag t-file">SÚBOR</span> Benchmark <code>tools/calib_v2_bench.py</code> (<code>results/calib_v2_bench.json</code>)</h3>
<ul class="note"><li>Pre každého človeka: model natrénovaný <b>bez neho</b> (2 lesy po 200 stromov, nie nasadený model). Podržania = k jeho nahrávok na gesto, test = ostatné jeho nahrávky.</li><li>„oracle" = kalibrácia zo všetkých jeho nahrávok (vidí test – horná hranica, nie poctivé číslo).</li></ul>
<div id="benchT"></div>
<h3><span class="tag t-file">SÚBOR</span> Ablácia (k = 3, <code>results/calib_v2_ablation_k3.json</code>)</h3>
<div id="ablT"></div>
<div class="warn"><b>Poctivé upozornenia</b><ul id="caveats"></ul></div>
</div>

<h2 id="slovnik">Slovníček</h2>
<div class="card"><ul>
<li><b>Kanál</b> – jeden z 8 senzorov na náramku (CH1–CH8).</li>
<li><b>Podržanie</b> – jedno ukázanie gesta počas kalibrácie (V2: 3 s).</li>
<li><b>Medián</b> – prostredná hodnota zoradených čísel.</li>
<li><b>p95</b> – hodnota, pod ktorou je 95 % vzoriek.</li>
<li><b>Okno</b> – krátky úsek signálu (tu 0,7 s), ktorý model vidí naraz.</li>
<li><b>rest / ref</b> – dve čísla kalibrácie na kanál: pokoj a „plná" hladina.</li>
<li><b>Šablóna</b> – typická kalibrovaná hladina gesta z tréningových dát.</li>
<li><b>NLL</b> – miera prekvapenia modelu správnou odpoveďou (menej = lepšie).</li>
<li><b>Gain</b> – násobok, ktorým štádium B posunie (ref − rest) kanála.</li>
<li><b>LOHO</b> – leave-one-hold-out: test na podržaní, ktoré nebolo vo fite.</li>
<li><b>In-sample</b> – test na tých istých dátach, na ktorých sa ladilo (optimistické).</li>
</ul></div>
<p class="note" id="foot"></p>

<script>
const D=/*@@DATA@@*/null;
const NS="http://www.w3.org/2000/svg";
const CHC=["#60a5fa","#f472b6","#facc15","#34d399","#fb923c","#a78bfa","#22d3ee","#f87171"];
const tip=document.getElementById("tip");
const $=id=>document.getElementById(id);
const f0=x=>x==null?"–":Math.round(x).toString();
const f1=x=>x==null?"–":(+x).toFixed(1).replace(".",",");
const f2=x=>x==null?"–":(+x).toFixed(2).replace(".",",");
const f3=x=>x==null?"–":(+x).toFixed(3).replace(".",",");
const pc=x=>x==null?"–":(x*100).toFixed(1).replace(".",",")+" %";
const col=g=>(D.colors&&D.colors[g])||"#9ca3af";
const code=k=>(D.code&&D.code[k])||"?";
function S(tag,a,p){const e=document.createElementNS(NS,tag);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function T(p,x,y,s,a){const e=S("text",Object.assign({x:x,y:y},a||{}),p);e.textContent=s;return e}
function showTip(ev,html){tip.innerHTML=html;tip.style.display="block";const w=tip.offsetWidth;let x=ev.clientX+14;if(x+w>innerWidth-8)x=ev.clientX-w-14;tip.style.left=x+"px";tip.style.top=(ev.clientY+12)+"px"}
function hideTip(){tip.style.display="none"}
function nice(lo,hi,n){const span=hi-lo||1;const st=Math.pow(10,Math.floor(Math.log10(span/n)));const m=[1,2,2.5,5,10].find(m=>span/(st*m)<=n)||10;const s=st*m;const out=[];for(let v=Math.ceil(lo/s)*s;v<=hi+1e-9;v+=s)out.push(+v.toFixed(10));return out}
function frame(host,o){
  host.innerHTML="";const W=o.w||760,H=o.h||300,m=Object.assign({l:52,r:16,t:18,b:36},o.m||{});
  const svg=S("svg",{viewBox:`0 0 ${W} ${H}`},host);
  const x=v=>m.l+(v-o.x0)/(o.x1-o.x0)*(W-m.l-m.r), y=v=>H-m.b-(v-o.y0)/(o.y1-o.y0)*(H-m.t-m.b);
  const g=S("g",{},svg);
  if(!o.noYAxis){for(const v of (o.yt||nice(o.y0,o.y1,5))){S("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v),stroke:"#ffffff12"},g);T(g,m.l-6,y(v)+4,o.yf?o.yf(v):v,{"text-anchor":"end",class:"dm sm"})}}
  if(!o.noXAxis){for(const v of (o.xt||nice(o.x0,o.x1,8))){T(g,x(v),H-m.b+15,o.xf?o.xf(v):v,{"text-anchor":"middle",class:"dm sm"})}}
  S("line",{x1:m.l,x2:W-m.r,y1:H-m.b,y2:H-m.b,stroke:"#ffffff40"},g);
  if(o.xl)T(g,(m.l+W-m.r)/2,H-4,o.xl,{"text-anchor":"middle",class:"dm sm"});
  if(o.yl)T(g,12,(m.t+H-m.b)/2,o.yl,{"text-anchor":"middle",class:"dm sm",transform:`rotate(-90 12 ${(m.t+H-m.b)/2})`});
  return {svg,g,x,y,W,H,m};
}
function poly(g,xs,ys,F,a){let d="";for(let i=0;i<xs.length;i++)d+=(i?"L":"M")+F.x(xs[i]).toFixed(1)+","+F.y(ys[i]).toFixed(1);return S("path",Object.assign({d:d,fill:"none"},a),g)}
function btns(host,items,cur,onClick,colorOf){host.innerHTML="";items.forEach((it,i)=>{const b=document.createElement("button");b.textContent=it.label||it;const v=it.value!==undefined?it.value:it;if(v===cur)b.classList.add("on");if(colorOf&&v!==cur)b.style.borderColor=colorOf(v);b.onclick=()=>onClick(v);host.appendChild(b)})}
function heatColor(v,lo,hi){const t=Math.max(0,Math.min(1,(v-lo)/((hi-lo)||1)));const a=[23,37,84],b=[96,165,250],c=[254,240,138];const mix=(p,q,s)=>p.map((u,i)=>Math.round(u+(q[i]-u)*s));const r=t<.6?mix(a,b,t/.6):mix(b,c,(t-.6)/.4);return `rgb(${r[0]},${r[1]},${r[2]})`}
function table(host,head,rows,opt){let h="<table><tr>"+head.map((x,i)=>`<th${opt&&opt.num&&opt.num[i]?' class="n"':''}>${x}</th>`).join("")+"</tr>";for(const r of rows)h+="<tr>"+r.map((x,i)=>`<td${opt&&opt.num&&opt.num[i]?' class="n"':''}>${x}</td>`).join("")+"</tr>";host.innerHTML=h+"</table>"}
function codeFill(){document.querySelectorAll("code[id^=c_]").forEach(e=>{e.textContent=code(e.id.slice(2))});document.querySelectorAll(".v").forEach(e=>{e.textContent=String(D.const[e.dataset.k]).replace(".",",")})}

// ---------------------------------------------------------------- hold plot
function holdPlot(host,o){
  const n=o.emg.length, t=o.t||o.emg.map((_,i)=>i/o.fs);
  let ymax=o.ymax||Math.max(...o.emg.flat())*1.08;
  const F=frame(host,{w:o.w||760,h:o.h||290,x0:0,x1:t[n-1],y0:0,y1:ymax,xl:"čas v podržaní (s)",yl:o.yl||"surové counts",xf:v=>String(v).replace(".",",")});
  const g=F.g;
  if(o.steady){const [a,b]=o.steady;
    S("rect",{x:F.x(0),y:F.m.t,width:F.x(a)-F.x(0),height:F.H-F.m.t-F.m.b,fill:"#00000080"},g);
    S("rect",{x:F.x(b),y:F.m.t,width:F.x(t[n-1])-F.x(b),height:F.H-F.m.t-F.m.b,fill:"#00000080"},g);
    S("rect",{x:F.x(a),y:F.m.t,width:F.x(b)-F.x(a),height:F.H-F.m.t-F.m.b,fill:"#ffffff08"},g);
    T(g,F.x(a/2),F.m.t+12,o.labA||"nástup",{"text-anchor":"middle",class:"sm dm"});T(g,F.x((b+t[n-1])/2),F.m.t+12,o.labB||"uvoľnenie",{"text-anchor":"middle",class:"sm dm"});
    T(g,F.x((a+b)/2),F.m.t+12,"ustálená časť",{"text-anchor":"middle",class:"sm"});}
  if(o.wins){const rowH=7;o.wins.forEach((w,i)=>{const yy=F.H-F.m.b-10-(i%6)*rowH;S("rect",{x:F.x(w[0]),y:yy-4,width:Math.max(1,F.x(w[1])-F.x(w[0])),height:4,rx:1.5,fill:o.winColor||"#3b82f6",opacity:.85},g)})}
  for(let c=0;c<8;c++){const sel=o.ch==null||o.ch===c;poly(g,t,o.emg.map(r=>r[c]),F,{stroke:CHC[c],"stroke-width":sel&&o.ch!=null?2.4:1.3,opacity:sel?1:.22})}
  if(o.lines){for(const L of o.lines){S("line",{x1:F.x(L.a),x2:F.x(L.b),y1:F.y(L.v),y2:F.y(L.v),stroke:L.c,"stroke-width":L.w||2,"stroke-dasharray":L.dash||"",opacity:L.op||1},g);if(L.txt)T(g,F.x(L.b)+3,F.y(L.v)+4,L.txt,{class:"sm",fill:L.c})}}
  const ov=S("rect",{x:F.m.l,y:F.m.t,width:F.W-F.m.l-F.m.r,height:F.H-F.m.t-F.m.b,fill:"transparent"},F.svg);
  const cur=S("line",{y1:F.m.t,y2:F.H-F.m.b,stroke:"#fff",opacity:0},F.svg);
  ov.addEventListener("mousemove",ev=>{const pt=F.svg.createSVGPoint();pt.x=ev.clientX;pt.y=ev.clientY;const p=pt.matrixTransform(F.svg.getScreenCTM().inverse());const tv=(p.x-F.m.l)/(F.W-F.m.l-F.m.r)*t[n-1];let i=0,best=1e9;for(let k=0;k<n;k++){const d=Math.abs(t[k]-tv);if(d<best){best=d;i=k}}cur.setAttribute("x1",F.x(t[i]));cur.setAttribute("x2",F.x(t[i]));cur.setAttribute("opacity",.4);
    let h=`<b>t = ${t[i].toFixed(2)} s</b> (vzorka ${i+1}/${n})<br>`;for(let c=0;c<8;c++)h+=`<span style="color:${CHC[c]}">CH${c+1}</span> ${f0(o.emg[i][c])}${o.ch===c?" ◀":""}<br>`;if(o.steady)h+=(t[i]<o.steady[0]?"<i>nástup – zahodí sa</i>":t[i]>o.steady[1]?"<i>uvoľnenie – zahodí sa</i>":"<i>ustálená časť – použije sa</i>");showTip(ev,h)});
  ov.addEventListener("mouseleave",()=>{hideTip();cur.setAttribute("opacity",0)});
  const lg=S("g",{},F.svg);for(let c=0;c<8;c++){S("rect",{x:F.W-F.m.r-8*52+c*52,y:2,width:10,height:10,fill:CHC[c],rx:2},lg);T(lg,F.W-F.m.r-8*52+c*52+13,11,"CH"+(c+1),{class:"sm"})}
  return F;
}
function barsPlot(host,o){ // o.groups:[{name, vals:[..8], color}], per channel grouped
  const G=o.groups, mx=o.ymax||Math.max(...G.map(g=>Math.max(...g.vals)))*1.12;
  const F=frame(host,{w:o.w||560,h:o.h||260,x0:0,x1:8,y0:0,y1:mx,noXAxis:true,yl:o.yl||""});
  const bw=0.8/G.length;
  for(let c=0;c<8;c++){T(F.g,F.x(c+.5),F.H-F.m.b+15,"CH"+(c+1),{"text-anchor":"middle",class:"sm",fill:o.ch===c?"#fff":"#97a1b1"});
    G.forEach((g,j)=>{const v=g.vals[c];const r=S("rect",{x:F.x(c+.1+j*bw),y:F.y(v),width:F.x(bw)-F.x(0)-1,height:Math.max(0,F.y(0)-F.y(v)),fill:g.color,opacity:o.ch==null||o.ch===c?1:.4,rx:1.5},F.g);
      r.addEventListener("mousemove",ev=>showTip(ev,`<b>CH${c+1}</b> – ${g.name}<br>${(o.fmt||f1)(v)}`));r.addEventListener("mouseleave",hideTip)})}
  const lg=document.createElement("div");lg.className="legend";lg.innerHTML=G.map(g=>`<span><i style="background:${g.color}"></i>${g.name}</span>`).join("");host.appendChild(lg);
  return F;
}

// ---------------------------------------------------------------- state
const SI=D.standin, FIT=SI.fit, G7=Object.keys(SI.holds);
let st={g:G7.includes("FIST")?"FIST":G7[0],h:0,c:0,step:0};
const STEPS=["Surový signál","Orezanie","Medián","Okná","Mapa","Štádium A","Štádium B","Brána"];

function header(){
  $("hdr").innerHTML=`Vygenerované ${D.created} skriptom <code>src/tools/make_calib_v2_visual.py</code>; čísla v <code>src/results/calib_v2_visual.json</code>. Model: ${D.model.ids.map(x=>"<code>"+x+"</code>").join(" + ")} (soft vote, okno ${String(D.model.window_s).replace(".",",")} s, kalibrácia ${D.model.calibration_mode}).`;
  $("rsdate").textContent=D.real_sweep.created.replace("T"," ");
  $("rv2date").textContent=D.real_v2.created;
  $("winS").textContent=String(D.model.window_s).replace(".",",")+" s";
  $("tgt").textContent=D.target;document.querySelectorAll(".tgt2").forEach(e=>e.textContent=D.target);
  const L=[];L.push(`<span class="tag t-real">SKUTOČNÝ SWEEP</span> <code>datasets/Dano/adaptation_signal.npz</code> – sweep V1 ${D.real_sweep.created}, zdroj <code>${D.real_sweep.source}</code>; gesto každého bloku určené zhodou jeho p95 s úrovňami v <code>calibration_log.jsonl</code> (zhoda &lt; 1 count).`);
  L.push(`<span class="tag t-real">SKUTOČNÝ SWEEP</span> <code>datasets/Dano/calibration_v2_report.json</code> – výsledok sweepu V2 z ${D.real_v2.created} (${D.real_v2.n_holds} podržaní, bez surového signálu).`);
  L.push(`<span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span> REST: <code>${SI.rest_name}</code>; podržania (3 na gesto, prvé 3 s každého klipu):<br>`+Object.entries(SI.names).map(([g,v])=>`<b style="color:${col(g)}">${g}</b>: `+v.map(x=>"<code>"+x.split("/").pop()+"</code>").join(", ")).join("<br>"));
  L.push(`<span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span> Dano je v tréningu modelov V4 – tieto klipy model <b>videl pri tréningu</b>, skóre na nich je optimistické (in-sample). Barbora (sekcia 6) v tréningu nie je.`);
  $("srcList").innerHTML="<ul>"+L.map(x=>"<li>"+x+"</li>").join("")+"</ul>";
  const s=FIT.scores_in_sample;
  $("kpi").innerHTML=`<div><span class="note">Výsledok fitu (zástupné, Dano)</span><big style="color:${FIT.accept?'var(--g)':'var(--r)'}">${FIT.accept?"V2 prijatá":"V2 odmietnutá → V1"}</big><span class="note">${FIT.method}</span></div>
  <div><span class="note">LOHO (vynechané podržania)</span><big>${FIT.loho?`V2 ${pc(FIT.loho.v2)}`:"–"}</big><span class="note">${FIT.loho?`V1 ${pc(FIT.loho.v1)}`:""}</span></div>
  <div><span class="note">Všetky okná (in-sample)</span><big>V2 ${pc(s.b.acc)}</big><span class="note">V1 ${pc(s.v1.acc)}, štart ${pc(s.a.acc)}</span></div>
  <div><span class="note">Okná / podržania</span><big>${FIT.n_windows} / ${FIT.n_holds}</big><span class="note">fit trval ${f1(FIT.seconds)} s; štádium B ${FIT.stage_b.evals} vyhodnotení</span></div>`;
}

// ---------------------------------------------------------------- player
function playerControls(){
  btns($("pGest"),G7,st.g,v=>{st.g=v;st.h=0;player()},col);
  btns($("pHold"),SI.holds[st.g].map((_,i)=>({label:"#"+(i+1),value:i})),st.h,v=>{st.h=v;player()});
  btns($("pCh"),[0,1,2,3,4,5,6,7].map(c=>({label:"CH"+(c+1),value:c})),st.c,v=>{st.c=v;player()});
  const sb=$("pSteps");sb.innerHTML="";STEPS.forEach((s,i)=>{const b=document.createElement("button");b.textContent=(i+1)+". "+s;if(i===st.step)b.classList.add("on");else if(i<st.step)b.classList.add("done");b.onclick=()=>{st.step=i;player()};sb.appendChild(b)});
  $("pRange").value=st.step;$("pStepTxt").textContent=`krok ${st.step+1} z 8`;
}
function info(inp,what,out,cd,tags){return `<div>${(tags||[]).join("")}</div><h4>Vstup</h4><div>${inp}</div><h4>Čo sa robí</h4><div>${what}</div><h4>Výstup</h4><div class="out">${out}</div><h4>Kód</h4><div>${cd.map(k=>"<code>"+code(k)+"</code> <span class='dim'>"+k+"</span>").join("<br>")}</div>`}
function mapped(x,c,ref){const rest=FIT.rest[c],sc=Math.max(ref[c]-rest,1);return Math.max((x-rest)*D.target/sc,0)}
function player(){
  playerControls();
  const H=SI.holds[st.g][st.h], c=st.c, host=$("pStage"), I=$("pInfo");
  const TG={real:'<span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span>',code:'<span class="tag t-code">VÝSTUP KÓDU</span>',ill:'<span class="tag t-ill">ILUSTRÁCIA</span>'};
  const tEnd=H.t[H.t.length-1];
  if(st.step===0){holdPlot(host,{emg:H.emg,t:H.t,ch:c});
    I.innerHTML=info(`${st.g} podržanie #${st.h+1}: ${H.emg.length} vzoriek, ${f2(H.dur)} s, 8 kanálov (≈${Math.round(H.emg.length/H.dur)} Hz).`,"Nič – takto signál prichádza z náramku (už usmernená obálka, režim filtered).",`matica ${H.emg.length} × 8 surových čísel`,["_fit_v2","prepare"],[TG.real]);}
  if(st.step===1){holdPlot(host,{emg:H.emg,t:H.t,ch:c,steady:H.steady});
    const n=H.t.filter(x=>x>=H.steady[0]&&x<=H.steady[1]).length;
    I.innerHTML=info(`${H.emg.length} vzoriek (${f2(H.dur)} s)`,`Zahodí sa t &lt; ${D.const.SKIP_START_S} s (nástup) a t &gt; ${f2(tEnd)} − ${D.const.SKIP_END_S} s (uvoľnenie).`,`ustálená časť ${f2(H.steady[0])}–${f2(H.steady[1])} s = <b>${n} vzoriek</b>`,["_cut","SKIP"],[TG.real,TG.code]);}
  if(st.step===2){const lines=[];for(let k=0;k<8;k++){if(k!==c)continue;lines.push({a:H.steady[0],b:H.steady[1],v:H.median[k],c:"#fff",w:2.5,txt:"medián "+f0(H.median[k])});lines.push({a:0,b:tEnd,v:H.p95[k],c:"#fbbf24",dash:"5 4",w:1.5,txt:"p95 "+f0(H.p95[k])});lines.push({a:0,b:tEnd,v:FIT.rest[k],c:"#94a3b8",dash:"2 3",w:1.5,txt:"rest "+f1(FIT.rest[k])})}
    holdPlot(host,{emg:H.emg,t:H.t,ch:c,steady:H.steady,lines:lines});
    I.innerHTML=info(`ustálená časť (${st.g} #${st.h+1}) a REST záznam`,`<b>medián</b> ustálenej časti po kanáloch; <b>p95</b> celého podržania (len pre V1); <b>rest</b> = medián REST.`,
      `CH${c+1}: medián <b>${f1(H.median[c])}</b>, p95 ${f1(H.p95[c])}, rest ${f1(FIT.rest[c])}<br>všetkých 8 mediánov: ${H.median.map(f0).join(", ")}`,["prepare"],[TG.real,TG.code]);}
  if(st.step===3){holdPlot(host,{emg:H.emg,t:H.t,ch:c,steady:H.steady,wins:H.win});
    const nAll=SI.per_window.y.length, nRest=SI.per_window.y.filter(x=>x==="REST").length;
    I.innerHTML=info(`ustálená časť ${f2(H.steady[0])}–${f2(H.steady[1])} s`,`prevzorkovanie na 60 Hz, okno ${String(D.model.window_s).replace(".",",")} s (${Math.round(D.model.window_s*60)} vzoriek), krok 7 vzoriek (0,117 s). Modré pásiky = okná.`,
      `toto podržanie: <b>${H.win.length} okien</b> (pri okne 1,0 s by ich bolo ${H.win_1s.length})<br>všetky podržania + REST: <b>${nAll} okien</b>, z toho REST ${nRest}<br>pri okne 1,0 s spolu ${SI.n_windows_1s}`,["_cut","prepare","rest_windows"],[TG.real,TG.code]);}
  if(st.step===4){const em=H.emg.map(r=>r[c]);const steadyIdx=H.t.map((x,i)=>i);
    const y1=em.map(x=>mapped(x,c,FIT.ref_v1)), y2=em.map(x=>mapped(x,c,FIT.ref_b));
    const F=frame(host,{w:760,h:290,x0:0,x1:tEnd,y0:0,y1:Math.max(...y1,...y2,D.target)*1.1,xl:"čas v podržaní (s)",yl:`CH${c+1} po mape`});
    S("line",{x1:F.x(0),x2:F.x(tEnd),y1:F.y(D.target),y2:F.y(D.target),stroke:"#fff","stroke-dasharray":"4 4",opacity:.4},F.g);T(F.g,F.x(tEnd)-4,F.y(D.target)-4,"cieľ "+D.target,{"text-anchor":"end",class:"sm dm"});
    const Tg=D.templates[st.g];if(Tg){S("line",{x1:F.x(H.steady[0]),x2:F.x(H.steady[1]),y1:F.y(Tg[c]),y2:F.y(Tg[c]),stroke:col(st.g),"stroke-width":3,opacity:.8},F.g);T(F.g,F.x(H.steady[1])+3,F.y(Tg[c])+4,"šablóna "+f0(Tg[c]),{class:"sm",fill:col(st.g)})}
    poly(F.g,H.t,y1,F,{stroke:"#94a3b8","stroke-width":2});poly(F.g,H.t,y2,F,{stroke:"#3b82f6","stroke-width":2.2});
    const lg=document.createElement("div");lg.className="legend";lg.innerHTML=`<span><i style="background:#94a3b8"></i>s ref V1 = ${f0(FIT.ref_v1[c])}</span><span><i style="background:#3b82f6"></i>s ref V2 = ${f0(FIT.ref_b[c])}</span><span><i style="background:${col(st.g)}"></i>šablóna ${st.g}</span>`;host.appendChild(lg);
    I.innerHTML=info(`surové CH${c+1}, rest ${f1(FIT.rest[c])}`,`y = max((x − ${f1(FIT.rest[c])}) · ${D.target} / (ref − ${f1(FIT.rest[c])}), 0). Prepočet v prehliadači podľa vzorca z kódu (overený v sekcii 3.1).`,
      `medián ${f0(H.median[c])} → V1: <b>${f0(mapped(H.median[c],c,FIT.ref_v1))}</b>, V2: <b>${f0(mapped(H.median[c],c,FIT.ref_b))}</b>${Tg?`, šablóna ${f0(Tg[c])}`:""}`,["level_features_batch"],[TG.real,TG.ill]);}
  if(st.step===5){saDraw(host,SI.stage_a_table[c],c,FIT.rest[c]);
    const R=SI.stage_a_table[c];
    I.innerHTML=info(`mediány podržaní (všetky gestá), rest, šablóny, kanál CH${c+1}`,`pre každé gesto odhad (ref − rest) = ${D.target}·u/T; potom vážený medián (váha T).`,`vážený medián <b>${f1(R.wmedian)}</b> → ref = rest + ${f1(R.wmedian)} = <b>${f1(R.ref)}</b><br>po <code>_sane</code> (kandidát „templates"): ${f1(FIT.start_refs.templates?FIT.start_refs.templates[c]:null)}`,["stage_a","_wmedian","_sane"],[TG.real,TG.code]);}
  if(st.step===6){sbDraw(host,c);
    I.innerHTML=info(`štart: kandidát „${FIT.method.replace("+B","")}" (najnižšie NLL), ${FIT.n_windows} okien`,`coordinate descent na log-gainoch, kroky 0,30/0,15/0,07, λ = 0,01, gain 0,5–2×, limit ${D.const.BUDGET_S} s.`,
      `cena ${f3(FIT.stage_b.start_cost)} → <b>${f3(FIT.stage_b.end_cost)}</b> za ${FIT.stage_b.evals} vyhodnotení (${f1(FIT.stage_b.seconds)} s)<br>gain CH${c+1}: <b>${f2(FIT.stage_b.gain[c])}×</b><br>ref CH${c+1}: ${f0(FIT.ref_a[c])} → <b>${f0(FIT.ref_b[c])}</b>`,["stage_b","nll","CLAMP"],[TG.real,TG.code]);}
  if(st.step===7){host.innerHTML="";const d=document.createElement("div");host.appendChild(d);gateTable(d,FIT);
    I.innerHTML=info(`výsledok fitu + LOHO (3 foldy)`,`<code>decide()</code> skontroluje 4 podmienky; ak niektorá zlyhá, uloží sa V1.`,`<b style="color:${FIT.accept?'var(--g)':'var(--r)'}">${FIT.accept?"V2 PRIJATÁ":"V2 ODMIETNUTÁ – použije sa V1"}</b><br>${FIT.reason}`,["fit","decide","make_record"],[TG.real,TG.code]);}
}
let playT=null;
$("pPlay").onclick=()=>{if(playT){clearInterval(playT);playT=null;$("pPlay").textContent="▶ Prehrať";return}$("pPlay").textContent="⏸ Pauza";playT=setInterval(()=>{st.step=(st.step+1)%8;player()},2600)};
$("pRange").oninput=e=>{st.step=+e.target.value;player()};

// ---------------------------------------------------------------- stage A drawing
function saDraw(host,R,c,rest){
  const rows=R.rows.filter(r=>r.ratio!=null);
  host.innerHTML="";
  if(!rows.length){host.textContent="žiadne použiteľné gesto";return}
  const all=rows.map(r=>r.ratio).concat([R.wmedian]);const mx=Math.max(...all)*1.15;
  const F=frame(host,{w:600,h:Math.max(200,60+R.rows.length*28),x0:0,x1:mx,y0:0,y1:R.rows.length+.5,noYAxis:true,xl:"odhad (ref − rest) z daného gesta",m:{l:110}});
  R.rows.forEach((r,i)=>{const yy=F.y(R.rows.length-i);T(F.g,F.m.l-8,yy+4,r.g,{"text-anchor":"end",fill:col(r.g),class:"bd"});
    if(r.ratio==null){T(F.g,F.x(0)+6,yy+4,"preskočené: "+r.skip,{class:"sm dm"});return}
    const rad=4+10*Math.sqrt(r.T/D.target);const ci=S("circle",{cx:F.x(r.ratio),cy:yy,r:rad,fill:col(r.g),opacity:.85},F.g);
    ci.addEventListener("mousemove",ev=>showTip(ev,`<b>${r.g}</b> CH${c+1}<br>T (šablóna) = ${f1(r.T)}<br>m (medián podržaní) = ${f1(r.m)}<br>u = m − rest = ${f1(r.u)}<br>odhad = ${D.target}·${f1(r.u)}/${f1(r.T)} = <b>${f1(r.ratio)}</b><br>váha = T = ${f1(r.T)}`));ci.addEventListener("mouseleave",hideTip)});
  S("line",{x1:F.x(R.wmedian),x2:F.x(R.wmedian),y1:F.m.t,y2:F.H-F.m.b,stroke:"#fff","stroke-width":2,"stroke-dasharray":"5 3"},F.g);
  T(F.g,F.x(R.wmedian)+4,F.m.t+10,"vážený medián "+f0(R.wmedian),{class:"sm bd"});
  const n=document.createElement("div");n.className="note";n.textContent="Veľkosť bodu = váha (šablóna T). Prejdi myšou nad bodom.";host.appendChild(n);
}
function saTable(host,R,c,rest){
  table(host,["gesto","T šablóna","m medián","u = m − rest","odhad cieľ·u/T","stav"],R.rows.map(r=>[`<b style="color:${col(r.g)}">${r.g}</b>`,f1(r.T),f1(r.m),f1(r.u),r.ratio==null?"–":f1(r.ratio),r.skip?`<span class="neg">${r.skip}</span>`:"použité"]),{num:[0,1,1,1,1,0]});
  host.insertAdjacentHTML("beforeend",`<p>rest CH${c+1} = <b>${f1(rest)}</b>; vážený medián = <b>${f1(R.wmedian)}</b>; ref = <b>${f1(R.ref)}</b></p>`);
}
let saS={src:"standin",c:0};
function saSection(){
  btns($("saSrc"),[{label:"zástupné podržania (Dano)",value:"standin"},{label:"skutočný sweep V2 (Dano, mediány zo správy)",value:"real"}],saS.src,v=>{saS.src=v;saSection()});
  btns($("saCh"),[0,1,2,3,4,5,6,7].map(c=>({label:"CH"+(c+1),value:c})),saS.c,v=>{saS.c=v;saSection()});
  const isR=saS.src==="real";const R=(isR?D.real_v2.stage_a_table:SI.stage_a_table)[saS.c];const rest=(isR?D.real_v2.rest:FIT.rest)[saS.c];
  saTable($("saTable"),R,saS.c,rest);saDraw($("saPlot"),R,saS.c,rest);
  $("saNote").innerHTML=isR?`<span class="tag t-real">SKUTOČNÝ SWEEP</span><span class="tag t-code">VÝSTUP KÓDU</span> Mediány a rest sú zo správy sweepu; šablóny sú dnešné. <code>stage_a()</code> s nimi dá ref, ktoré sa od uloženého <code>ref_a</code> líši najviac o ${pc(D.real_v2.ref_a_max_rel_diff)} (šablóny sa medzitým mohli zmeniť s datasetom). Uložené ref_a CH${saS.c+1} = ${f1(D.real_v2.ref_a[saS.c])}.`
    :`<span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span><span class="tag t-code">VÝSTUP KÓDU</span> Tabuľka je rozpísaná slučka <code>stage_a()</code>; generátor overil (assert), že výsledok sa rovná <code>stage_a()</code>.`;
}

// ---------------------------------------------------------------- stage B drawing
function sbDraw(host,c,path,info){
  path=path||FIT.b_path;info=info||FIT.stage_b;host.innerHTML="";
  if(!path.length){host.textContent="štádium B neprebehlo";return}
  const ys=path.map(p=>p.cost);const lo=Math.min(...ys),hi=Math.max(...ys);
  const F=frame(host,{w:760,h:250,x0:0,x1:Math.max(1,path.length-1),y0:lo-(hi-lo)*.1-1e-3,y1:hi+(hi-lo)*.1+1e-3,xl:"vyhodnotenie č.",yl:"cena (NLL + λΣg²)",yf:v=>v.toFixed(2)});
  const acc=path.filter(p=>p.accepted);poly(F.g,acc.map(p=>p.k),acc.map(p=>p.best),F,{stroke:"#3b82f6","stroke-width":2.5});
  path.forEach(p=>{const ci=S("circle",{cx:F.x(p.k),cy:F.y(p.cost),r:p.accepted?5:3,fill:p.accepted?"#3b82f6":"#64748b",opacity:p.accepted?1:.7},F.g);
    ci.addEventListener("mousemove",ev=>showTip(ev,`<b>vyhodnotenie ${p.k}</b> ${p.accepted?"<span class='pos'>prijaté</span>":"<span class='dim'>zamietnuté (nie je lepšie)</span>"}<br>NLL ${f3(p.nll)}, cena ${f3(p.cost)}<br>gainy: ${p.gain.map((g,i)=>(i===c?"<b>":"")+"CH"+(i+1)+" "+g.toFixed(2)+(i===c?"</b>":"")).join(", ")}`));ci.addEventListener("mouseleave",hideTip)});
  // gain of channel c along the accepted path
  const lg=document.createElement("div");lg.className="legend";lg.innerHTML=`<span><i style="background:#3b82f6"></i>prijatý krok (najlepšia cena)</span><span><i style="background:#64748b"></i>skúšaný a zamietnutý</span>`;host.appendChild(lg);
}
function gainBars(host,gain,c){
  const F=frame(host,{w:560,h:250,x0:0,x1:8,y0:Math.log(0.5),y1:Math.log(2),noXAxis:true,yt:[0.5,0.7,1,1.4,2].map(Math.log),yf:v=>Math.exp(v).toFixed(1)+"×",yl:"gain (log)"});
  for(let k=0;k<8;k++){const v=Math.log(gain[k]);const y0=F.y(0),y1=F.y(v);const r=S("rect",{x:F.x(k+.15),y:Math.min(y0,y1),width:F.x(.7)-F.x(0),height:Math.max(1,Math.abs(y1-y0)),fill:CHC[k],opacity:c==null||c===k?1:.45,rx:2},F.g);
    r.addEventListener("mousemove",ev=>showTip(ev,`CH${k+1}: gain ${gain[k].toFixed(3)}×`));r.addEventListener("mouseleave",hideTip);
    T(F.g,F.x(k+.5),F.H-F.m.b+15,"CH"+(k+1),{"text-anchor":"middle",class:"sm"});}
  S("line",{x1:F.m.l,x2:F.W-F.m.r,y1:F.y(0),y2:F.y(0),stroke:"#fff",opacity:.5},F.g);
}
function sbSection(){
  sbDraw($("sbTrace"),null);gainBars($("sbGain"),FIT.stage_b.gain,null);
  const L=SI.long_b;
  $("sbNote").innerHTML=`<span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span><span class="tag t-code">VÝSTUP KÓDU</span> Body = každé volanie ceny počas skutočného <code>stage_b()</code> vo <code>fit()</code> (zaznamenané obalením <code>nll</code> v pamäti; dráha prijatých krokov je prehratá pravidlom z kódu a overená, že končí na gainoch, ktoré vrátil kód).
  <br>Na tomto počítači jedno vyhodnotenie 3 lesov na ${FIT.n_windows} oknách trvá ~${f2(FIT.stage_b.seconds/Math.max(1,FIT.stage_b.evals))} s; v limite ${D.const.BUDGET_S} s sa stihlo <b>${FIT.stage_b.evals} vyhodnotení</b> (${f1(FIT.stage_b.seconds)} s).
  <br><b>Pre porovnanie</b> to isté <code>stage_b()</code> s limitom 120 s (len táto stránka, robot to nerobí): ${L.info.evals} vyhodnotení za ${f1(L.info.seconds)} s ${L.info.seconds<110?"(skončilo samo – žiadny krok už nezlepšil cenu)":"(narazilo na limit)"}, cena ${f3(L.info.start_cost)} → ${f3(L.info.end_cost)} (v robote ${f3(FIT.stage_b.end_cost)}), presnosť in-sample ${pc(L.acc_in_sample)}, gainy ${L.info.gain.map(g=>g.toFixed(2)).join(" / ")}.`;
  const d=document.createElement("div");$("sbNote").appendChild(d);
}

// ---------------------------------------------------------------- gate
function gateTable(host,R,title){
  let h=title?`<h4>${title}</h4>`:"";
  h+="<table><tr><th>podmienka</th><th>hodnota</th><th>splnená?</th></tr>";
  for(const d of R.decide){h+=`<tr><td>${d.name}</td><td>${d.value}${d.per_gesture?"<br><span class='note'>"+Object.entries(d.per_gesture).map(([g,v])=>g+" "+Math.round(v*100)+" %").join(", ")+"</span>":""}</td><td>${d.ok===null?"<span class='dim'>nehodnotí sa</span>":d.ok?"<span class='pos'>áno</span>":"<span class='neg'>NIE</span>"}</td></tr>`}
  h+="</table>";
  if(R.loho_per_fold){h+="<table><tr><th>LOHO fold</th>"+R.loho_per_fold.v1.map((_,i)=>`<th class='n'>vynechané #${i+1}</th>`).join("")+"<th class='n'>priemer</th></tr>";
    for(const k of ["v1","v2"])h+=`<tr><td>${k.toUpperCase()}</td>`+R.loho_per_fold[k].map(v=>`<td class='n'>${pc(v)}</td>`).join("")+`<td class='n'><b>${pc(R.loho[k])}</b></td></tr>`;h+="</table>"}
  const s=R.scores_in_sample;
  h+=`<p>In-sample presnosť / NLL: V1 ${pc(s.v1.acc)} / ${f3(s.v1.nll)}, štart (${R.method.replace("+B","")}) ${pc(s.a.acc)} / ${f3(s.a.nll)}, V2 ${pc(s.b.acc)} / ${f3(s.b.nll)}</p>`;
  h+=`<div class="${R.accept?'ok':'bad'}"><b>${R.accept?"V2 prijatá":"V2 odmietnutá – použijú sa čísla V1"}</b>: ${R.reason}</div>`;
  host.innerHTML=h;
}
function gateSection(){
  const h=$("gateTables");h.innerHTML="";
  const a=document.createElement("div");h.appendChild(a);gateTable(a,FIT,'<span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span><span class="tag t-code">VÝSTUP KÓDU</span> Dano, 3 podržania na gesto');
  const RV=D.real_v2, CJ=RV.calibration_json;
  h.insertAdjacentHTML("beforeend",`<h4><span class="tag t-real">SKUTOČNÝ SWEEP</span> Posledný skutočný sweep V2 (Dano, ${RV.created})</h4>
  <div class="bad"><ul>
  <li>Metóda: <code>${RV.method}</code>. Štádium B <b>neprebehlo</b> (${RV.stage_b.evals} vyhodnotení, gainy ${RV.stage_b.gain.join(", ")}), LOHO <b>neprebehlo</b> (<code>v2_loho = ${CJ.v2_loho}</code>), presnosti sú <code>null</code>.</li>
  <li>Napriek tomu <code>accept = ${RV.accept}</code> a dôvod znie „<i>${RV.reason}</i>". To je <b>zavádzajúce</b>: <code>decide()</code> nenašla žiadny dôvod na odmietnutie, lebo nebolo s čím porovnávať – kontrola na vynechaných podržaniach sa nespravila.</li>
  <li>Prečo nebol klasifikátor: <code>Calibrator._scorer</code> (<code>${code("_scorer")}</code>) berie len ML model (<code>classifier.pred</code>). <code>robot_control/selection.json</code> má teraz <code>family: nn</code> – ak robot pri sweepe bežal s NN, scorer je <code>None</code>. (Odvodené z kódu a súborov, nie overené logom.)</li>
  <li>Uložená kalibrácia Dana (<code>calibration.json</code>, ${CJ.created_iso}) je teda čisté <b>štádium A</b> (šablóny), nie overená V2.</li></ul></div>`);
}

// ---------------------------------------------------------------- sections
function rsSection(){
  const RS=D.real_sweep;const gs=RS.order.filter(g=>g!=="REST");let cur=gs[0];
  const draw=()=>{btns($("rsGest"),gs,cur,v=>{cur=v;draw()},col);const b=RS.blocks[cur],w=RS.windows[cur];
    holdPlot($("rsPlot"),{emg:b,fs:RS.fs,steady:w.steady,wins:w.win});
    const n=document.createElement("p");n.className="note";n.innerHTML=`${cur}: ${b.length} vzoriek pri ${f1(RS.fs)} Hz. Medián ustálenej časti: ${RS.medians[cur].map(f0).join(", ")}. p95: ${RS.p95[cur].map(f0).join(", ")}. Okien ${String(D.model.window_s).replace(".",",")} s: ${w.win.length}.`;$("rsPlot").appendChild(n)};
  draw();
  const RB=SI.rest_block, rw=SI.rest_windows;
  holdPlot($("restPlot"),{emg:RB,t:rw.t,steady:rw.steady,wins:rw.win,winColor:col("REST"),labA:"0,2 s",labB:"0,1 s",h:230});
  $("restNote").innerHTML=`<code>${SI.rest_name}</code>: ${RB.length} vzoriek. rest = medián po kanáloch: <b>${FIT.rest.map(f1).join(", ")}</b>. REST okien: ${rw.win.length}. (Skutočný REST zo sweepu V1 mal medián ${D.real_sweep.rest.map(f0).join(", ")}.)`;
  // plan chips
  $("planChips").innerHTML=(D.real_v2.steps||[]).map(s=>{const g=s.split("#")[0];return `<span class="chip" style="background:${col(g)}33;border-color:${col(g)}">${s}</span>`}).join("");
}
let exG=null;
function exSection(){
  exG=exG||st.g;btns($("exGest"),G7,exG,v=>{exG=v;exSection()},col);
  const Hs=SI.holds[exG];
  const rows=[];Hs.forEach((H,i)=>rows.push([`medián #${i+1}`,...H.median.map(f0)]));Hs.forEach((H,i)=>rows.push([`<span class="dim">p95 #${i+1}</span>`,...H.p95.map(x=>`<span class="dim">${f0(x)}</span>`)]));
  rows.push(["<b>rest</b>",...FIT.rest.map(f1)]);rows.push(["<b>v1</b> (max cez gestá)",...SI.v1.map(f0)]);rows.push([`<b>v1_pool</b> (${SI.v1_pool_n} vzoriek)`,...SI.v1_pool.map(f0)]);
  table($("exTable"),["",..."12345678".split("").map(c=>"CH"+c)],rows,{num:[0,1,1,1,1,1,1,1,1]});
  barsPlot($("exBars"),{groups:Hs.map((H,i)=>({name:`${exG} medián #${i+1}`,vals:H.median,color:col(exG)+["ff","bb","77"][i]})).concat([{name:"rest",vals:FIT.rest,color:"#64748b"}]),yl:"counts"});
  const wr=G7.map(g=>[`<b style="color:${col(g)}">${g}</b>`,...SI.holds[g].map(H=>`${H.win.length} <span class="dim">(1,0 s: ${H.win_1s.length})</span>`),SI.holds[g].reduce((a,H)=>a+H.win.length,0)]);
  wr.push(["<b>REST</b>",SI.rest_windows.win.length,"","",SI.rest_windows.win.length]);
  wr.push(["<b>spolu</b>","","","",`<b>${SI.per_window.y.length}</b> <span class="dim">(1,0 s: ${SI.n_windows_1s})</span>`]);
  const d=$("winTable");table(d,["počet okien","podržanie #1","#2","#3","spolu"],wr,{num:[0,1,1,1,1]});
  d.insertAdjacentHTML("afterbegin",'<h4><span class="tag t-code">VÝSTUP KÓDU</span> Koľko okien vznikne (počty overené proti <code>_cut()</code>)</h4>');
  // real v2 medians heat
  const RV=D.real_v2.medians;let all=[];for(const v of Object.values(RV))for(const r of v)all=all.concat(r);const lo=Math.min(...all),hi=Math.max(...all);
  let h="<table><tr><th>gesto</th><th>#</th>"+[1,2,3,4,5,6,7,8].map(c=>`<th class='n'>CH${c}</th>`).join("")+"</tr>";
  for(const [g,v] of Object.entries(RV))v.forEach((r,i)=>{h+=`<tr><td style="color:${col(g)}"><b>${i?"":g}</b></td><td>${i+1}</td>`+r.map(x=>`<td class='n' style="background:${heatColor(Math.log1p(x),Math.log1p(lo),Math.log1p(hi))};color:#0b0f15">${f0(x)}</td>`).join("")+"</tr>"});
  h+=`<tr><td><b>rest</b></td><td></td>`+D.real_v2.rest.map(x=>`<td class='n'>${f1(x)}</td>`).join("")+"</tr></table>";$("rv2Med").innerHTML=h;
}
let mapC=0;
function mapSection(){
  const E=SI.example_window;btns($("mapCh"),[0,1,2,3,4,5,6,7].map(c=>({label:"CH"+(c+1),value:c})),mapC,v=>{mapC=v;mapSection()});
  const n=E.raw.length,t=E.raw.map((_,i)=>i/60);const raw=E.raw.map(r=>r[mapC]),a=E.v1.mapped.map(r=>r[mapC]),b=E.final.mapped.map(r=>r[mapC]);
  const mx=Math.max(...raw,...a,...b)*1.1;
  const F=frame($("mapPlot"),{w:560,h:270,x0:0,x1:t[n-1],y0:0,y1:mx,xl:`čas v okne (s) – ${E.gesture} podržanie #1, okno č. ${E.index+1}`,yl:`CH${mapC+1}`});
  poly(F.g,t,raw,F,{stroke:"#e5e7eb","stroke-width":1.5,"stroke-dasharray":"3 3"});poly(F.g,t,a,F,{stroke:"#94a3b8","stroke-width":2});poly(F.g,t,b,F,{stroke:"#3b82f6","stroke-width":2.4});
  const lg=document.createElement("div");lg.className="legend";lg.innerHTML=`<span><i style="background:#e5e7eb"></i>surové (60 Hz)</span><span><i style="background:#94a3b8"></i>po mape s ref V1 ${f0(FIT.ref_v1[mapC])}</span><span><i style="background:#3b82f6"></i>po mape s ref V2 ${f0(FIT.ref_b[mapC])}</span>`;$("mapPlot").appendChild(lg);
  // check JS formula = python
  let maxd=0;for(let i=0;i<n;i++)for(let c=0;c<8;c++){const tol=0.05*D.target/Math.max(FIT.ref_b[c]-FIT.rest[c],1)+0.06;maxd=Math.max(maxd,Math.abs(mapped(E.raw[i][c],c,FIT.ref_b)-E.final.mapped[i][c])/tol)}
  const labs=D.model.labels;
  const PF=frame($("mapProb"),{w:560,h:270,x0:0,x1:labs.length,y0:0,y1:1,noXAxis:true,yl:"pravdepodobnosť",yf:v=>Math.round(v*100)+" %"});
  labs.forEach((l,i)=>{[["v1","#94a3b8",0],["final","#3b82f6",.4]].forEach(([k,cc,o])=>{const v=E[k].probs[l];const r=S("rect",{x:PF.x(i+.1+o),y:PF.y(v),width:PF.x(.38)-PF.x(0),height:PF.y(0)-PF.y(v),fill:cc,rx:2},PF.g);r.addEventListener("mousemove",ev=>showTip(ev,`${l}: ${k==="v1"?"V1":"V2"} ${pc(v)}`));r.addEventListener("mouseleave",hideTip)});
    T(PF.g,PF.x(i+.5),PF.H-PF.m.b+14,l.replace("WAVE_","W_").replace("THUMB_UP","THUMB"),{"text-anchor":"middle",class:"sm",fill:l===E.gesture?col(l):"#97a1b1"})});
  $("mapNote").innerHTML=`<span class="tag t-stand">ZÁSTUPNÁ NAHRÁVKA</span><span class="tag t-code">VÝSTUP KÓDU</span> Okno a pravdepodobnosti spočítal Python (<code>level_features_batch</code> + nasadený model). Správne gesto: <b style="color:${col(E.gesture)}">${E.gesture}</b>: V1 ${pc(E.v1.probs[E.gesture])}, V2 ${pc(E.final.probs[E.gesture])}. Priemer kanálov (prvých 8 príznakov) V1: ${E.v1.feat_mean.map(f0).join(", ")}; V2: ${E.final.feat_mean.map(f0).join(", ")}.
  <br>Kontrola vzorca v prehliadači oproti Pythonu: najväčší rozdiel = ${maxd.toFixed(2)}× tolerancie zaokrúhlenia ${maxd<=1?"<span class='pos'>✓ zhoda (zaokrúhlenie)</span>":"<span class='neg'>NEZHODA</span>"}.`;
}
function tmplSection(){
  const gs=Object.keys(D.templates);let mx=0;for(const g of gs)mx=Math.max(mx,...D.templates[g]);
  let h="<table><tr><th>gesto</th>"+[1,2,3,4,5,6,7,8].map(c=>`<th class='n'>CH${c}</th>`).join("")+"</tr>";
  for(const g of gs)h+=`<tr><td style="color:${col(g)}"><b>${g}</b></td>`+D.templates[g].map(x=>`<td class='n' style="background:${heatColor(x,0,mx)};color:#0b0f15" title="${g} CH: ${f1(x)}${x<0.05*D.target?' (pod 5 % cieľa – štádium A ho preskočí)':''}">${f0(x)}${x<0.05*D.target?"*":""}</td>`).join("")+"</tr>";
  $("tmplHeat").innerHTML=h+"</table><p class='note'>* = pod 5 % cieľa (&lt; "+(0.05*D.target)+"): štádium A tento pár gesto/kanál preskočí. Kalibrovaná mierka: 0 = pokoj, "+D.target+" = ref.</p>";
  $("tsrc").innerHTML=`<span class="tag t-code">VÝSTUP KÓDU</span> Zdroj: ${D.templates_source}. Robot volá <code>class_templates()</code> (<code>${code("class_templates")}</code>), ktorá pri zmene datasetu cache prepíše – táto stránka nie.`;
}
function msSection(){
  const sc=FIT.start_costs, names=Object.keys(sc);const mx=Math.max(...Object.values(sc))*1.15;
  const F=frame($("msBars"),{w:520,h:220,x0:0,x1:mx,y0:0,y1:names.length,noYAxis:true,xl:"NLL štartu (menej = lepšie)",m:{l:90}});
  const win=FIT.method.replace("+B","");
  names.forEach((n,i)=>{const yy=F.y(names.length-i-.5);S("rect",{x:F.x(0),y:yy-11,width:F.x(sc[n])-F.x(0),height:22,fill:n===win?"#3b82f6":"#475569",rx:3},F.g);T(F.g,F.m.l-6,yy+4,n,{"text-anchor":"end",class:n===win?"bd":""});T(F.g,F.x(sc[n])+5,yy+4,f3(sc[n])+(n===win?"  ← víťaz":""),{class:"sm"})});
  barsPlot($("msRefs"),{groups:names.map((n,i)=>({name:n,vals:FIT.start_refs[n],color:["#94a3b8","#cbd5e1","#14b8a6"][i]})),yl:"ref (counts)",fmt:f0});
}
function landSection(){
  const h=$("land");h.innerHTML="";
  SI.landscape.forEach((row,c)=>{const d=document.createElement("div");h.appendChild(d);
    const xs=row.map(p=>Math.log(p.gain)),ys=row.map(p=>p.nll),ac=row.map(p=>p.acc);const lo=Math.min(...ys),hi=Math.max(...ys);
    const F=frame(d,{w:300,h:200,x0:Math.log(.5),x1:Math.log(2),y0:lo-(hi-lo)*.1-1e-3,y1:hi+(hi-lo)*.1+1e-3,xt:[.5,.7,1,1.4,2].map(Math.log),xf:v=>Math.exp(v).toFixed(1)+"×",yf:v=>v.toFixed(2),m:{l:40,b:30,t:22,r:10}});
    T(F.g,F.m.l,14,`CH${c+1}`,{class:"bd",fill:CHC[c]});
    S("line",{x1:F.x(0),x2:F.x(0),y1:F.m.t,y2:F.H-F.m.b,stroke:"#fff","stroke-dasharray":"3 3",opacity:.5},F.g);
    const ay=v=>F.H-F.m.b-v*(F.H-F.m.t-F.m.b);
    let dd="";ac.forEach((v,i)=>dd+=(i?"L":"M")+F.x(xs[i]).toFixed(1)+","+ay(v).toFixed(1));S("path",{d:dd,fill:"none",stroke:"#22c55e","stroke-width":1.4,opacity:.7},F.g);
    poly(F.g,xs,ys,F,{stroke:CHC[c],"stroke-width":2.2});
    let bi=0;ys.forEach((v,i)=>{if(v<ys[bi])bi=i});S("circle",{cx:F.x(xs[bi]),cy:F.y(ys[bi]),r:4,fill:"#fff"},F.g);
    row.forEach((p,i)=>{const ci=S("circle",{cx:F.x(xs[i]),cy:F.y(ys[i]),r:6,fill:"transparent"},F.g);ci.addEventListener("mousemove",ev=>showTip(ev,`CH${c+1}, gain ${p.gain.toFixed(2)}× (ref ${f0(FIT.rest[c]+(FIT.ref_b[c]-FIT.rest[c])*p.gain)})<br>NLL ${f3(p.nll)}<br>presnosť ${pc(p.acc)}`));ci.addEventListener("mouseleave",hideTip)})});
  const flat=SI.landscape.map((row,c)=>{const ys=row.map(p=>p.nll);return {c,span:Math.max(...ys)-Math.min(...ys)}}).sort((a,b)=>b.span-a.span);
  $("landNote").innerHTML=`Čiarkovaná čiara = výsledok V2 (gain 1×). Biely bod = najnižšia cena na mriežke. Najviac záleží na ${flat.slice(0,3).map(x=>"CH"+(x.c+1)+" (rozdiel NLL "+f2(x.span)+")").join(", ")}; najmenej na ${flat.slice(-2).map(x=>"CH"+(x.c+1)+" ("+f2(x.span)+")").join(", ")}. Ak biely bod nie je na čiarkovanej čiare, štádium B v časovom limite nedošlo k minimu (alebo ho drží penalta λ). Pozor: in-sample, Dano bol v tréningu modelu.`;
}
function cmpSection(){
  barsPlot($("refCmp"),{w:1100,h:280,groups:[{name:"V1 (max p95)",vals:FIT.ref_v1,color:"#94a3b8"},{name:"v1_pool",vals:FIT.start_refs.v1_pool,color:"#cbd5e1"},{name:"štádium A (templates)",vals:FIT.start_refs.templates,color:"#14b8a6"},{name:"V2 výsledok (po B)",vals:FIT.ref_b,color:"#3b82f6"},{name:"skutočný sweep V2: ref_v1",vals:D.real_v2.ref_v1,color:"#64748b"},{name:"skutočný sweep V2: ref_a",vals:D.real_v2.ref_a,color:"#0d9488"}],yl:"ref (counts)",fmt:f0});
  $("refCmp").insertAdjacentHTML("beforeend",`<p class="note">Posledné dva stĺpiky sú zo <span class="tag t-real">SKUTOČNÝ SWEEP</span> (iný deň, iné podržania) – len na porovnanie veľkostí. V2 dáva typicky <b>nižšie ref</b> ako V1, lebo V1 berie „skoro maximum" (p95) a V2 typickú hladinu (medián) prirovnanú k šablóne.</p>`);
  // per window
  const P=SI.per_window,n=P.y.length,host=$("pwPlot");host.innerHTML="";
  const W=1100,H=260,m={l:50,r:10,t:16,b:24};const svg=S("svg",{viewBox:`0 0 ${W} ${H}`},host);const bw=(W-m.l-m.r)/n;const hh=(H-m.t-m.b-20)/2;
  [["v1","V1",m.t],["final","V2",m.t+hh+20]].forEach(([k,lab,y0])=>{T(svg,6,y0+hh/2,lab,{class:"bd"});S("line",{x1:m.l,x2:W-m.r,y1:y0+hh,y2:y0+hh,stroke:"#ffffff30"},svg);S("line",{x1:m.l,x2:W-m.r,y1:y0+hh*.5,y2:y0+hh*.5,stroke:"#ffffff12"},svg);
    P[k].p_true.forEach((v,i)=>{const g=P.y[i];const r=S("rect",{x:m.l+i*bw,y:y0+hh-v*hh,width:Math.max(.8,bw-.3),height:v*hh,fill:col(g)},svg);
      if(P[k].pred[i]!==g)S("circle",{cx:m.l+i*bw+bw/2,cy:y0+hh+4,r:1.8,fill:"#ef4444"},svg);
      r.addEventListener("mousemove",ev=>showTip(ev,`okno ${i+1}: <b>${g}</b> (podržanie ${P.hold[i]})<br>${lab}: P(správne) ${pc(v)}<br>model povedal: ${P[k].pred[i]}`));r.addEventListener("mouseleave",hideTip)})});
  let gs=[...new Set(P.y)];const rows=gs.map(g=>{const idx=P.y.map((y,i)=>y===g?i:-1).filter(i=>i>=0);const acc=k=>idx.filter(i=>P[k].pred[i]===g).length/idx.length;return [`<b style="color:${col(g)}">${g}</b>`,idx.length,pc(acc("v1")),pc(acc("start")),pc(acc("final"))]});
  table($("pwTable"),["gesto","okien","V1","štart (A)","V2"],rows,{num:[0,1,1,1,1]});
  // real sweep fit
  const RF=D.real_sweep.fit;const d=$("rsFit");
  d.innerHTML=`<ul><li>Skutočné <code>fit()</code> na surovom signáli skutočného sweepu V1 (REST + 7 gest, <b>1 podržanie</b> na gesto) proti nasadenému ML hlasovaniu V4.</li><li>Pri 1 podržaní na gesto sa <b>LOHO nedá spraviť</b> a ani rozptyl podržaní sa nedá zmerať – brána má len in-sample porovnanie.</li></ul>`;
  const g=document.createElement("div");d.appendChild(g);gateTable(g,RF);
  // barbora
  const BF=D.barbora.fit;const b=$("barb");
  b.innerHTML=`<ul><li>Barbora <b>nie je</b> v tréningu modelov V4 (Dano, Betka, Bruno, Miso). Šablóny sú tu spočítané <b>bez nej</b> (<code>${D.barbora.templates}</code>), aby fit nevidel jej dáta dvakrát.</li><li>Gestá UP/DOWN nemá, takže fit beží na 5 gestách + REST (model ich stále pozná – môže na ne chybne ukázať).</li></ul>`;
  const g2=document.createElement("div");b.appendChild(g2);gateTable(g2,BF);
  b.insertAdjacentHTML("beforeend",`<p class="note">Gainy štádia B: ${BF.stage_b.gain.map(x=>x.toFixed(2)).join(" / ")} (${BF.stage_b.evals} vyhodnotení).</p>`);
  // bench
  const B=D.bench;const ppl=Object.keys(B["3"].v1.people);
  const br=[];for(const k of ["1","3","5"]){for(const mth of ["v1","v1_pool","v2a","v2","oracle"]){const e=B[k][mth];if(!e||e.mean==null)continue;br.push([k,mth==="v2a"?"v2 len štádium A":mth,...ppl.map(p=>e.people[p]==null?"–":f1(e.people[p])),`<b>${f1(e.mean)}</b>`])}}
  table($("benchT"),["k podržaní","metóda",...ppl,"priemer"],br,{num:[1,0,...ppl.map(_=>1),1]});
  const A=D.ablation, ak=Object.keys(A[Object.keys(A)[0]]);
  table($("ablT"),["variant",...Object.keys(A)],ak.map(k=>[k,...Object.keys(A).map(p=>f1(A[p][k]))]),{num:[0,...Object.keys(A).map(_=>1)]});
  const v1b=B["3"].v1.people.Barbora,v2b=B["3"].v2.people.Barbora;
  $("caveats").innerHTML=[
    `<b>Nič z toho nebolo overené na hardvéri.</b> Všetky čísla sú offline; žiadny živý test robota s V2 neprebehol.`,
    `<b>Málo ľudí.</b> Benchmark pri k = 1 a 3: ${ppl.length} ľudí; pri k = 5 len ${Object.keys(B["5"].v1.people).length} (${Object.keys(B["5"].v1.people).join(", ")}). Model v ňom nie je nasadený model (2 lesy po 200 stromov, 6 gest bez UP/DOWN).`,
    `<b>Barbore V2 v benchmarku nepomohla</b>: k = 3 V1 ${f1(v1b)} %, V2 ${f1(v2b)} %${v2b<v1b?" (V2 horšie)":""}. Ablácia s rovnakým protokolom (iný beh) jej pritom ukazuje ${f1(Math.min(...ak.filter(k=>k!=="v1").map(k=>A.Barbora[k])))}–${f1(Math.max(...ak.filter(k=>k!=="v1").map(k=>A.Barbora[k])))} % – výsledky pre ňu si protirečia a príčinu som neoveroval. Pri k = 1 jej V2 pomohla (${f1(B["1"].v1.people.Barbora)} → ${f1(B["1"].v2.people.Barbora)} %).`,
    `Fit na tejto stránke beží na <b>zástupných</b> klipoch a pre Dana <b>in-sample</b> (jeho dáta sú v tréningu V4) – presnosti pre Dana sú optimistické.`,
    `Štádium B tu za ${D.const.BUDGET_S} s stihlo ${FIT.stage_b.evals} vyhodnotení (bez limitu by skončilo po ${SI.long_b.info.evals}). Rýchlosť závisí od počítača a veľkosti modelov – na slabšom stroji (napr. SBC na robote) by sa stihlo menej.`,
    `Pri Barbore štádium B zvýšilo presnosť na všetkých oknách (in-sample ${pc(D.barbora.fit.scores_in_sample.v1.acc)} → ${pc(D.barbora.fit.scores_in_sample.b.acc)}), ale na vynechaných podržaniach bola V2 horšia (${pc(D.barbora.fit.loho.v2)} vs ${pc(D.barbora.fit.loho.v1)}) – typický znak preučenia na 3 podržaniach. Brána to správne zachytila.`,
    `Posledný skutočný sweep V2 Dana sa uložil <b>bez štádia B a bez LOHO</b>, so zavádzajúcim dôvodom „at least as good" (sekcia 3.6).`,
    `LOHO v <code>fit()</code> štartuje štádium B zo štádia A, nie z víťaza multi-startu – brána testuje trochu iný postup, než aký sa uloží.`,
    `<code>NNWorkerScorer</code> (ladenie proti NN) sa nikdy nespustil; táto stránka ho tiež nepoužíva.`].map(x=>"<li>"+x+"</li>").join("");
}
function recSection(){const R=Object.assign({},SI.record);$("recPre").textContent=JSON.stringify(R,null,1)}
function foot(){$("foot").innerHTML=`Generátor: <code>src/tools/make_calib_v2_visual.py</code> (výpočet ${f0(D.seconds_total)} s). Čísla: <code>src/results/calib_v2_visual.json</code>. Stránka nič nezapisuje.`}

// ---------------------------------------------------------------- boot
codeFill();header();player();rsSection();exSection();mapSection();tmplSection();saSection();msSection();sbSection();gateSection();recSection();landSection();cmpSection();foot();
</script>
</body></html>
#@@TEMPLATE_END@@
'''
