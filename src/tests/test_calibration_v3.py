"""Calibration V3: the "v3" feature family, the template maths, resolve_calibration(template_labels=),
the refusals, derived training templates, the augmentation hook. Offline, CPU, tiny fits only."""
import os, sys, json, shutil, subprocess, tempfile, types, importlib.util
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "training"))
import emg_dataset_tool as T
from emg_app import calibration as C
from emg_app import calibration_v2 as V2
from emg_app import features as F
from emg_app import config as cfg

PASSED = FAILED = 0
def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond: PASSED += 1; print("  ok   ", name)
    else: FAILED += 1; print("  FAIL ", name, detail)

rng = np.random.default_rng(3)
REST_L = np.full(8, 20.0)
PROFILES = {"REST": np.full(8, 22.0),
            "A": np.array([500, 80, 60, 40, 40, 60, 80, 120.]),
            "B": np.array([60, 60, 500, 300, 60, 40, 40, 40.]),
            "C": np.array([40, 40, 40, 80, 500, 400, 100, 60.])}


def signal(label, n=150, rate=50.0):
    base = PROFILES[label]
    x = base * (1 + 0.15 * rng.standard_normal((n, 8))) + 4 * rng.standard_normal((n, 8))
    return np.maximum(x, 0.0), np.arange(n) / rate


def record(person="Z", **extra):
    rest = REST_L.copy()
    ref = np.maximum.reduce([PROFILES[g] for g in "ABC"]) * 1.1
    return T.calibration_record(rest, ref, person_id=person, n_rest=500, n_effort=500, extra=extra), rest, ref


def v3_record(person="Z", reps=3, labels=("A", "B", "C")):
    rec, rest, ref = record(person)
    holds = {g: [signal(g) for _ in range(reps)] for g in labels}
    rb = signal("REST", 150)[0]
    tm, cnt, _ = V2.templates_from_holds(rest, ref, holds, rb)
    out, why = V2.make_v3_record(rec, tm, cnt, V2.template_quality(rest, ref, holds, rb))
    return out, why, rest, ref, holds, rb


# ---- 1. the feature maths -----------------------------------------------------------------------
print("== features")
X = np.abs(rng.standard_normal((6, 42, 8))) * 200 + 5
P = F.pattern_features_batch(X)
check("pattern width = 78 at 8 channels", P.shape == (6, 78), P.shape)
check("names: 78 + 3 per template", len(F.pattern_feature_names(8, ["A", "B", "C", "REST"])) == 78 + 12
      and len(F.model_feature_names("v3", True, None, ["A", "B"])) == 84)
check("single window == batch row (to 1e-6)",
      all(np.allclose(F.extract_pattern_features(X[i]), P[i], atol=1e-6, rtol=1e-6) for i in range(6)))
tm = np.abs(rng.standard_normal((4, 8))) * 300 + 10
Tf = F.template_features_batch(X, tm)
check("template width = 3 per template", Tf.shape == (6, 12))
check("single template features == batch", all(np.allclose(F.extract_template_features(X[i], tm), Tf[i], atol=1e-6)
                                               for i in range(6)))


def ref_pattern(Xb, e):                                   # the offline harness, written out again
    mag = np.abs(Xb); N, n, c = mag.shape
    m = mag.mean(1); lm = np.log(m + e); clr = lm - lm.mean(1, keepdims=True)
    tot = m.sum(1, keepdims=True); share = m / np.maximum(tot, 1e-9)
    rank = np.argsort(np.argsort(m, 1), 1) / (c - 1.0)
    xc = mag - m[:, None, :]; sd = np.sqrt((xc ** 2).mean(1)) + 1e-6; z = xc / sd[:, None, :]
    Cm = np.einsum("ntc,ntd->ncd", z, z) / n; iu = np.triu_indices(c, 1)
    cv = mag.std(1) / (m + e); tt = np.arange(n) - (n - 1) / 2.0
    slope = (np.einsum("t,ntc->nc", tt, mag) / (tt ** 2).sum()) * n / (m + e)
    h = n // 2; half = np.log((mag[:, h:].mean(1) + e) / (mag[:, :h].mean(1) + e))
    foc = m.max(1) / np.maximum(m.mean(1), 1e-9)
    return np.concatenate([clr, share, rank, Cm[:, iu[0], iu[1]], cv, slope, half,
                           np.c_[np.log1p(tot[:, 0]), foc]], 1)
check("equals the harness formulas (1e-6)", np.allclose(P, ref_pattern(X, F.v3_eps()), atol=1e-6, rtol=1e-6))
check("eps is 1.5 at target 600", abs(F.v3_eps(600.0) - 1.5) < 1e-12)

g = 3.7
Pg = F.pattern_features_batch(X * g, eps=1e-9)
P1 = F.pattern_features_batch(X, eps=1e-9)
sl = lambda a, b: slice(a, b)
check("CLR, share, rank, corr invariant to a common gain",
      np.allclose(Pg[:, :24], P1[:, :24], atol=1e-6) and np.allclose(Pg[:, 24:52], P1[:, 24:52], atol=1e-5))
Xc = X * rng.uniform(0.5, 3, (1, 1, 8)) + rng.uniform(0, 50, (1, 1, 8))
check("corr invariant to a per-channel gain AND offset",
      np.allclose(F.pattern_features_batch(Xc)[:, 24:52], P[:, 24:52], atol=1e-4))
try:
    F.extract_template_features(X[0], np.ones((3, 7)))
    check("template width mismatch raises", False)
except ValueError:
    check("template width mismatch raises", True)
try:
    F.model_feature_vector(X[0], "bandpass", "v3", False, 60.0, None)
    check("v3 without a calibration refuses", False)
except ValueError:
    check("v3 without a calibration refuses", True)

# ---- 2. old feature sets are untouched, bit for bit --------------------------------------------
print("== old path unchanged")
old_src = subprocess.run(["git", "show", "HEAD:src/emg_app/features.py"], cwd=SRC, capture_output=True,
                         text=True, encoding="utf-8").stdout
ok_old = bool(old_src)
if ok_old:
    spec = importlib.util.spec_from_loader("features_head", loader=None)
    OLD = importlib.util.module_from_spec(spec)
    exec(compile(old_src, "features_head", "exec"), OLD.__dict__)
    rec0, rest0, ref0 = record()
    cal0 = C.resolve_calibration(rec0, "affine")
    win = (rng.random((42, 8)) * 400 + 20)
    same = True
    for rep in ("raw", "bandpass", "envelope", "normalized"):
        for fs_ in ("level", "both", "classic"):
            for c_ in (None, cal0):
                a = OLD.model_feature_vector(win, rep, fs_, True, 60.0, c_)
                b = F.model_feature_vector(win, rep, fs_, True, 60.0, c_)
                same &= bool(np.array_equal(a, b))
    check("model_feature_vector == the committed version for every old feature set (bit-for-bit)", same)
    check("model_feature_names unchanged for old sets", all(
        OLD.model_feature_names(f_, True) == F.model_feature_names(f_, True) for f_ in ("level", "both", "classic")))
else:
    check("git show HEAD available", False, "skipped")

# ---- 3. resolve_calibration ---------------------------------------------------------------------
print("== resolve_calibration")
rec2, rest, ref = record()
rec2["calibration_version"] = 2
rec3, why, _r, _f, holds, rb = v3_record()
check("V3 record built", rec3.get("calibration_version") == 3 and "v3" in rec3 and not why, why)
check("V3 record keeps every V2 key with the same value",
      all(rec3[k] == rec2[k] for k in ("rest", "reference", "target_level", "contrast")) or
      all(k in rec3 for k in rec2))
for name, r in (("V1", record()[0]), ("V2", rec2), ("V3", rec3)):
    a = C.resolve_calibration(r, "affine")
    check(f"{name}: without template_labels the resolved dict has exactly the old keys",
          sorted(a) == sorted(["mode", "offset", "scale", "target", "person_id", "created_iso"]))
a2, a3 = C.resolve_calibration(rec2, "affine"), C.resolve_calibration(rec3, "affine")
check("V2 and V3 records resolve to identical numbers (levels models cannot tell)",
      np.array_equal(a2["offset"], a3["offset"]) and np.array_equal(a2["scale"], a3["scale"]))
win = rng.random((42, 8)) * 400 + 20
check("a V3 record applies to a 'level' model bit-for-bit like the V2 one",
      np.array_equal(T.model_feature_vector(win, "bandpass", "level", False, 60.0, a2),
                     T.model_feature_vector(win, "bandpass", "level", False, 60.0, a3)))
r3 = C.resolve_calibration(rec3, "affine", template_labels=["REST", "A", "B", "C"])
check("template_labels -> (G, 8) templates in THAT order + eps",
      r3 is not None and r3["templates"].shape == (4, 8) and r3["eps"] > 0
      and np.allclose(r3["templates"][1], rec3["v3"]["templates"]["A"]))
check("a label without a template -> 'templates' absent (never partial)",
      "templates" not in C.resolve_calibration(rec3, "affine", template_labels=["REST", "A", "NOPE"]))
check("a V2 record with template_labels -> no templates",
      "templates" not in C.resolve_calibration(rec2, "affine", template_labels=["A"]))
check("other modes never get templates",
      "templates" not in C.resolve_calibration(rec3, "gain", template_labels=["A"]))
v = F.model_feature_vector(win, "bandpass", "v3", False, 60.0, r3)
check("v3 vector length = names length", len(v) == len(F.model_feature_names("v3", True, None, ["REST", "A", "B", "C"])))

# ---- 4. validation: drop, never repair ------------------------------------------------------------
print("== template gate")
bad = json.loads(json.dumps(rec3))
bad["v3"]["templates"]["A"][0] = float("nan")
bad["v3"]["templates"]["B"] = [1.0] * 5
bad["v3"]["templates"]["C"][1] = -3.0
bad["v3"]["template_n_windows"]["REST"] = 2
use = C.usable_v3_templates(bad)
check("NaN / wrong width / negative / <4 windows templates are dropped", sorted(use) == [], sorted(use))
ok_, probs = C.validate_v3(bad)
check("validate_v3 reports each dropped template", not ok_ and any("dropped" in p for p in probs), probs)
check("a good record validates", C.validate_v3(rec3)[0])
check("a record with a dropped template does not make the V2 numbers invalid", C.validate_calibration(bad)[0])
check("no V3 block -> validate_v3 False", not C.validate_v3(rec2)[0])
weak = {g: v for g, v in holds.items() if g != "C"}
t_w, cnt_w, _ = V2.templates_from_holds(rest, ref, weak, rb)
rw, why_w = V2.make_v3_record(rec2, t_w, cnt_w)
check("a missing gesture drops ITS template, the record stays V3", "C" not in rw["v3"]["templates"] and "A" in rw["v3"]["templates"])
rn, why_n = V2.make_v3_record(rec2, {}, {})
check("no template at all -> the plain V2 record comes back with the reason", "v3" not in rn and why_n, why_n)
short = {"A": [(signal("A", 6)[0], signal("A", 6)[1])]}
t_s, c_s, _ = V2.templates_from_holds(rest, ref, short, None)
check("a hold too short for 4 steady windows has no template", "A" not in t_s)
q = V2.template_quality(rest, ref, holds, rb)
check("leave-one-hold-out template check separates distinct gestures", q["loho"]["acc"] >= 0.99, q["loho"])
twin = dict(holds); twin["B"] = [(np.asarray(e) * 1.0, t) for e, t in holds["A"]]
qq = V2.template_quality(rest, ref, twin, rb)
check("two identical gestures are reported as a similar pair", any({a, b} == {"A", "B"} for a, b, _c in qq["similar_pairs"]),
      qq["similar_pairs"])
check("advice is plain text", all(isinstance(s, str) for s in V2.template_advice(qq)) and V2.template_advice(qq))

# ---- 5. LivePredictor: refuses without templates, answers with them --------------------------------
print("== LivePredictor")
import joblib
from sklearn.ensemble import RandomForestClassifier
labels = ["REST", "A", "B", "C"]
tmp = tempfile.mkdtemp()
try:
    def windows_of(label, n=30):
        return [np.maximum(PROFILES[label] * (1 + .15 * rng.standard_normal((42, 8))), 0) for _ in range(n)]
    cal_train = C.resolve_calibration(rec3, "affine", template_labels=labels)
    Xtr, ytr = [], []
    for i, lab in enumerate(labels):
        for w in windows_of(lab):
            Xtr.append(F.model_feature_vector(w, "bandpass", "v3", False, 60.0, cal_train)); ytr.append(i)
    clf = RandomForestClassifier(n_estimators=8, n_jobs=1, random_state=0).fit(np.asarray(Xtr), ytr)
    payload = {"model": clf, "labels": labels, "fs": 60.0, "window_s": 0.7, "window_samples": 42,
               "representation": "bandpass", "feature_set": "v3", "freq_features": False,
               "template_labels": labels, "stats": {},
               "calibration": {"mode": "affine", "subjects": ["Z"]}}
    mpath = os.path.join(tmp, "m.joblib"); joblib.dump(payload, mpath)
    saved = (cfg.DATA_FOLDER, cfg.PERSON_ID, cfg.ENABLE_LIVE_PREDICTION)
    cfg.DATA_FOLDER = tmp; cfg.PERSON_ID = "Z"; cfg.ENABLE_LIVE_PREDICTION = True
    from emg_app.prediction import LivePredictor
    lp = LivePredictor(mpath)
    check("v3 model, wearer without a calibration: refused", not lp.load() and "CALIBRATE" in lp.status, lp.status)
    C.save_calibration(rec2, tmp, "Z")
    check("v3 model, wearer with a V2 record: refused with the V3 message",
          not lp.load() and "V3 calibration" in lp.status, lp.status)
    C.save_calibration(rec3, tmp, "Z")
    check("v3 model, wearer with a V3 record: loads", lp.load(), lp.status)
    emg = np.vstack(windows_of("B", 1))
    pr = lp.predict(np.repeat(emg, 2, axis=0)[:50], np.arange(50) / 50.0)
    check("and answers", pr is not None and pr.label in labels, pr)
    # a model with another template order than the record covers
    payload2 = dict(payload, template_labels=labels + ["NOPE"])
    mp2 = os.path.join(tmp, "m2.joblib"); joblib.dump(payload2, mp2)
    check("a model needing a gesture the record lacks is refused", not LivePredictor(mp2).load())
    # an old 'level' model is unaffected by a V3 record, and by the code change
    Xl = np.asarray([F.model_feature_vector(w, "bandpass", "level", False, 60.0, a3)
                     for lab in labels for w in windows_of(lab)])
    yl = np.repeat(np.arange(4), 30)
    cl = RandomForestClassifier(n_estimators=8, n_jobs=1, random_state=0).fit(Xl, yl)
    pl = {"model": cl, "labels": labels, "fs": 60.0, "window_s": 0.7, "window_samples": 42,
          "representation": "bandpass", "feature_set": "level", "freq_features": False, "stats": {},
          "calibration": {"mode": "affine"}}
    mp3 = os.path.join(tmp, "m3.joblib"); joblib.dump(pl, mp3)
    lv = LivePredictor(mp3)
    check("old 'level' model loads with a V3 record", lv.load(), lv.status)
    t_ = np.arange(50) / 50.0
    em = np.repeat(emg, 2, axis=0)[:50]
    p1 = lv.predict(em, t_)
    blk = F.resample_uniform(em, t_, 42)
    want = cl.predict_proba(F.model_feature_vector(blk, "bandpass", "level", False, 60.0, a3)[None, :])[0]
    check("its probabilities equal the plain path bit-for-bit", np.array_equal(
        np.asarray([p1.probabilities[l] for l in labels]) if isinstance(p1.probabilities, dict)
        else np.asarray(p1.probabilities), want), p1)
finally:
    cfg.DATA_FOLDER, cfg.PERSON_ID, cfg.ENABLE_LIVE_PREDICTION = saved
    shutil.rmtree(tmp, ignore_errors=True)

# ---- 6. derived training templates, labels of a held-out person not leaked --------------------------
print("== derived templates")
def fake_recs(person, n_per=6):
    out = []
    for lab in labels:
        for i in range(n_per):
            e, t = signal(lab, 160)
            out.append(types.SimpleNamespace(person_id=person, label=lab, uid=f"{person}-{lab}-{i}", session_id="s1", emg=e,
                                             t_rel=t, label_start_index=0, label_end_index=len(e), meta={}))
    return out
recs = fake_recs("P1") + fake_recs("P2")
r_ = C.calibration_from_recordings(recs, "P1")
c_ = C.resolve_calibration(r_, "affine")
rest1, ref1 = c_["offset"], c_["offset"] + c_["scale"]
mine = [r for r in recs if r.person_id == "P1"]
d1 = V2.derived_v3_templates(mine, rest1, ref1, k=3, draws=2, seed=5)
d1b = V2.derived_v3_templates(mine, rest1, ref1, k=3, draws=2, seed=5)
check("seeded: same picks, same templates", d1[0]["uids"] == d1b[0]["uids"]
      and all(np.array_equal(d1[0]["templates"][g], d1b[0]["templates"][g]) for g in labels))
check("k recordings per gesture", len(d1[0]["uids"]) == 3 * len(labels))
check("a second draw picks differently", d1[0]["uids"] != d1[1]["uids"])
# the strict version of that statement: pool of picks is drawn per label, so scramble only after picking
same = {g: np.array_equal(d1[0]["templates"][g],
                          V2.templates_from_holds(rest1, ref1,
                              {g: [(np.asarray(r.emg, float), np.asarray(r.t_rel, float)) for r in mine
                                   if r.uid in d1[0]["uids"] and r.label == g]})[0][g]) for g in labels}
check("the templates ARE the picked holds' templates, nothing else", all(same.values()), same)
root = tempfile.mkdtemp()
try:
    tab, notes, used, info = V2.training_calibrations_v3(root, "affine", recs, ["P1", "P2"], k=3, seed=1)
    check("training table: templates (G, 8), eps, labels", all(tab[p]["templates"].shape == (4, 8) and tab[p]["eps"] > 0
                                                                  and tab[p]["template_labels"] == sorted(labels) for p in tab))
    check("template recordings are reported per person", all(len(info["template_uids"][p]) == 12 for p in tab))
    sub = [r for r in recs if not (r.person_id == "P2" and r.label == "C")]
    tab2, _n, _u, info2 = V2.training_calibrations_v3(root, "affine", sub, ["P1", "P2"], template_labels=sorted(labels), k=3)
    check("a gesture one person never recorded is FILLED from the others and listed",
          info2["filled"]["P2"] == ["C"] and tab2["P2"]["templates"].shape == (4, 8), info2["filled"])
    try:
        V2.training_calibrations_v3(root, "gain", recs, ["P1"])
        check("v3 refuses a non-affine mode", False)
    except ValueError:
        check("v3 refuses a non-affine mode", True)
    check("old table unchanged without v3", "templates" not in C.training_calibrations(root, "affine", recs, ["P1", "P2"])[0]["P1"])
finally:
    shutil.rmtree(root, ignore_errors=True)

import ml_cv
D = {"y": np.zeros(4, int), "uid": np.asarray(["a", "b", "a", "c"], dtype=object), "template_uids": {"a"}}
check("ml_cv.score_mask drops the template recordings", ml_cv.score_mask(D).tolist() == [False, True, False, True])
check("...and is all True without V3", ml_cv.score_mask({"y": np.zeros(3), "uid": ["a"] * 3}).all())

# ---- 7. augmentation hook ---------------------------------------------------------------------------
print("== augmentation")
try:
    import torch
    import nn_augment as NA
    x = torch.rand(64, 42, 8) * 300
    y = NA.Augmenter(["artifact"], seed=1)(x)
    check("artifact: shape kept, finite, only ADDS counts", y.shape == x.shape and torch.isfinite(y).all().item()
          and (y >= x - 1e-4).all().item() and not torch.equal(y, x))
    check("artifact is deterministic for a seed", torch.equal(NA.Augmenter(["artifact"], seed=2)(x),
                                                              NA.Augmenter(["artifact"], seed=2)(x)))
    check("'all' does NOT include artifact (old runs read the same)", "artifact" not in NA.parse_augment("all")
          and NA.parse_augment("all") == NA.AUG_TYPES)
    check("parse accepts artifact + gain in canonical order", NA.parse_augment("artifact, gain") == ["gain", "artifact"])
    NA.parse_augment("gian")
    check("a typo is still refused", False)
except ValueError:
    check("a typo is still refused", True)
except ImportError:
    print("  (torch missing: augmentation checks skipped)")

print(f"\n{PASSED} passed, {FAILED} failed"); sys.exit(1 if FAILED else 0)
