"""Calibration V3 training code (train_rob_control.py --v3): ids, dry run, the fitted vote, features with
templates, sweeps with templates, a 1-epoch CPU net with the artefact augmentation. NOTHING is trained for
real, no GPU, nothing is written to models/ (the zoo root is redirected to a temp folder)."""
import os, sys, types, tempfile, shutil, subprocess, io, contextlib
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "training"))
import emg_dataset_tool as T
from emg_app import calibration as C
from emg_app import calibration_v2 as V2
from emg_app import zoo
import train_rob_control as R
import ml_cv
import zoo_roster as ZR
import train_model as TM

PASSED = FAILED = 0
def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond: PASSED += 1; print("  ok   ", name)
    else: FAILED += 1; print("  FAIL ", name, detail)

# ---- ids --------------------------------------------------------------------------------------------------
R.V3_MODE = False
check("without --v3 the ids are exactly the old ones", R.rob_id("nn-gru") == "ROB_CONTROL_V2-nn-gru"
      and R.rob_id("ml-rf-500") == "ROB_CONTROL_V2-ml-rf-500")
R.V3_MODE = True; R.PREFIX = R.V3_PREFIX
check("--v3 ids: gru / circ / ml", (R.rob_id("nn-gru"), R.rob_id("nn-circ-gru"), R.rob_id(R.V3_ML_ID))
      == ("ROB_CONTROL_V5CALIBV3", "ROB_CONTROL_V5CALIBV3-circ", "ROB_CONTROL_V5CALIBV3-ml"))
check("none of them is an existing V4W2 id", all("V4W2" not in R.rob_id(i) for i in ("nn-gru", "nn-circ-gru", R.V3_ML_ID)))
R.V3_MODE = False; R.PREFIX = "ROB_CONTROL_V2"

# ---- --help and the dry run write nothing ----------------------------------------------------------------------
out = subprocess.run([sys.executable, os.path.join(SRC, "training", "train_rob_control.py"), "--help"],
                     capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
check("--help works and lists --v3 / --dry-run / --nn-kind", out.returncode == 0 and "--v3" in out.stdout
      and "--dry-run" in out.stdout and "--nn-kind" in out.stdout, out.stderr[-300:])
tmp = tempfile.mkdtemp()
orig_root = zoo.zoo_root
zoo.zoo_root = lambda: tmp
try:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R.main(["--v3", "--dry-run", "--nn-kind", "gru", "circ_gru"])
    text = buf.getvalue()
    check("dry run prints the plan and the three ids", "ROB_CONTROL_V5CALIBV3-ml" in text and "-circ" in text
          and "DRY RUN" in text and "0.7 s" in text, text[-300:])
    check("dry run created nothing", os.listdir(tmp) == [])
    R.V3_MODE = False; R.PREFIX = "ROB_CONTROL_V2"
    os.makedirs(os.path.join(tmp, "ROB_CONTROL_V5CALIBV3-circ"))
    try:
        R.main(["--v3", "--dry-run", "--nn-kind", "gru", "circ_gru"])
        check("an existing id is refused (never overwritten)", False)
    except SystemExit as exc:
        check("an existing id is refused (never overwritten)", "refusing" in str(exc), str(exc))
finally:
    zoo.zoo_root = orig_root
    shutil.rmtree(tmp, ignore_errors=True)
    R.V3_MODE = False; R.PREFIX = "ROB_CONTROL_V2"

# ---- synthetic data ------------------------------------------------------------------------------------------------
rng = np.random.default_rng(5)
labels = ["A", "B", "C", "REST"]
PROFILES = {"REST": np.full(8, 22.0), "A": np.array([500, 80, 60, 40, 40, 60, 80, 120.]),
            "B": np.array([60, 60, 500, 300, 60, 40, 40, 40.]), "C": np.array([40, 40, 40, 80, 500, 400, 100, 60.])}
def sig(lab, n=160):
    x = np.maximum(PROFILES[lab] * (1 + .15 * rng.standard_normal((n, 8))) + 4 * rng.standard_normal((n, 8)), 0)
    return x, np.arange(n) / 50.0
def fake_recs(person, n_per=5):
    out = []
    for lab in labels:
        for i in range(n_per):
            e, t = sig(lab)
            out.append(types.SimpleNamespace(person_id=person, label=lab, uid=f"{person}-{lab}-{i}", session_id="s",
                                             emg=e, t_rel=t, label_start_index=0, label_end_index=len(e), meta={}))
    return out
recs = fake_recs("P1") + fake_recs("P2")
root = tempfile.mkdtemp()
try:
    cal, _n, _u, info = V2.training_calibrations_v3(root, "affine", recs, ["P1", "P2"], k=3)
    # a few windows, each carrying its wearer's calibration (what TransitionData builds)
    W, y, cals = [], [], []
    for r in recs:
        for a in (0, 30, 60):
            blk = T.resample_uniform(r.emg[a:a + 70], r.t_rel[a:a + 70], 42)
            W.append(blk.astype(np.float32)); y.append(labels.index(r.label)); cals.append(cal[r.person_id])
    W = np.asarray(W); y = np.asarray(y)
    setup = dict(ZR.ML_SETUP, window_s=0.7, feature_set="v3")
    Fv = ml_cv.featurize(W, cals, setup)
    check("v3 features for real-shaped windows: 78 + 3 x labels", Fv.shape == (len(W), 78 + 3 * 4), Fv.shape)
    check("finite", np.isfinite(Fv).all())

    # ---- the fitted vote ------------------------------------------------------------------------------------------
    from emg_app.prediction import FitVote, MeanProba
    by_id = {ZR.ml_id(s[0]): s for s in ZR.ML_ROSTER}
    small = lambda base, seed: ml_cv.make_pipeline(
        (by_id[base][0], by_id[base][1], by_id[base][2], dict(by_id[base][3], n_estimators=5)), seed, 1)
    vote = FitVote([small(ZR.ml_id(n), k) for k, n in enumerate(R.V3_ML_PARTS)])
    R._balance(vote)
    vote.fit(Fv, y)
    P = vote.predict_proba(Fv)
    check("FitVote: probabilities sum to 1, classes known", P.shape == (len(y), 4) and np.allclose(P.sum(1), 1)
          and list(vote.classes_) == [0, 1, 2, 3])
    check("it is the mean of its two members", np.allclose(P, np.mean([m.predict_proba(Fv) for m in vote.members], 0)))
    check("it fits the easy synthetic windows", (P.argmax(1) == y).mean() > 0.9)
    import joblib
    f = os.path.join(root, "v.joblib"); joblib.dump({"model": vote}, f)
    check("it survives joblib (importable from emg_app, not from a script)",
          np.allclose(joblib.load(f)["model"].predict_proba(Fv), P))
    check("a vote of the V3 recipe has ET and RF members",
          [type(m.named_steps["clf"]).__name__ for m in vote.members] == ["ExtraTreesClassifier", "RandomForestClassifier"])

    # ---- sweeps get templates under THEIR OWN rest/reference ----------------------------------------------------------
    base = C.resolve_calibration(C.calibration_from_recordings(recs, "P1"), "affine")
    sweep2 = dict(base, offset=base["offset"] * 1.0, scale=base["scale"] * 1.7)
    sw = R.sweeps_with_templates([("2026-01-01T00:00:00", base), ("2026-01-02T00:00:00", sweep2)],
                                 recs, "P1", labels)
    check("every sweep variant gets (G, 8) templates", len(sw) == 2 and all(c["templates"].shape == (4, 8) for _i, c in sw))
    check("a bigger reference scale (a different sweep) gives smaller calibrated templates",
          sw[1][1]["templates"].sum() < sw[0][1]["templates"].sum())
    check("the sweep's own offset/scale are untouched", np.array_equal(sw[1][1]["scale"], sweep2["scale"]))
    Fs = ml_cv.featurize(W[:6], [sw[0][1]] * 6, setup)
    check("and they featurize", Fs.shape == (6, 90))
    try:
        ml_cv.featurize(W[:2], [base] * 2, setup)
        check("a sweep WITHOUT templates is refused by the v3 path (never guessed)", False)
    except ValueError:
        check("a sweep WITHOUT templates is refused by the v3 path (never guessed)", True)

    # ---- the payload keys ---------------------------------------------------------------------------------------------------
    TM.V3_INFO.update(labels=labels, eps=1.5, filled={"P2": []})
    check("feature names for the saved model have the template columns",
          len(TM.feature_names_for("v3", False)) == 90)
    TM.V3_INFO.update(labels=[], eps=None, filled={})

    # ---- a tiny net on the CPU, gain + artifact, 2 epochs ----------------------------------------------------------------------
    try:
        import torch, nn_cv, nn_arch
        D = {"X": np.asarray([T.nn_input_block(w, c) for w, c in zip(W, cals)], dtype=np.float32), "y": y,
             "persons": np.asarray(["P1"] * len(y), dtype=object), "labels": labels}
        for kind in ("gru", "circ_gru"):
            model, mean, std, table, acc = nn_cv.fit_final(kind, D, torch.device("cpu"), 2, seed=0,
                                                           augment=("gain", "artifact"))
            check(f"{kind}: 2 epochs on CPU with gain + artifact run", np.isfinite(acc) and 0 <= acc <= 1, acc)
    except ImportError:
        print("  (torch missing: net check skipped)")
finally:
    shutil.rmtree(root, ignore_errors=True)

print(f"\n{PASSED} passed, {FAILED} failed"); sys.exit(1 if FAILED else 0)
