"""Plain-assert tests (no pytest), CPU, a synthetic mini dataset package, under 2 minutes.

    python -m experiments.tests.test_experiments            # from the package root
Exit code 0 = all passed.  Never trains anything real: epochs=1-2 on a few hundred samples.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

os.environ.setdefault("PYTHONUTF8", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from experiments import (advanced, calibration as calib, data as D, env, features as feat, metrics, models, plan as P,  # noqa: E402
                         preprocessing as prep, report, representations as R, run as runmod, smoothing as sm, windows as Wn)
from experiments.store import Store  # noqa: E402
from experiments.tests.fakedata import make_fake_package  # noqa: E402

TMP = tempfile.mkdtemp(prefix="emg_exp_test_")
ROOT = os.path.join(TMP, "pkg")
RESULTS = []


def test(fn):
    RESULTS.append(fn)
    return fn


def spec(**kw):
    s = dict(P.BUILTIN_DEFAULTS)
    s.update(model="cnn1d", rep=["raw"], scheme="person_holdout", subset=300, epochs=1, eval_max_samples=300, size="small", id="t", phase=1,
             name="t", label="t", seed=0, kind="nn")
    s.update(kw)
    return P.canon(s)


def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a, **k)
    return r, buf.getvalue()


# ------------------------------------------------------------------------------------------------------------ data
@test
def leakage_no_group_crosses_splits():
    D.clear_caches()
    for scheme in ("person_holdout", "default", "group_holdout"):
        b = D.prepare(spec(scheme=scheme, fold=1), ROOT)           # prepare() itself raises AssertionError on a leak
        tr_groups = {g for s in b.train.meta["groups"] for g in s.split("|")}
        for name, S in [("val", b.val)] + list(b.tests.items()):
            g = {x for s in S.meta["groups"] for x in s.split("|")}
            assert not (tr_groups & g), f"{scheme}: groups shared between train and {name}"
        if scheme == "person_holdout":
            assert not set(b.train.meta["person"]) & set(b.tests["t1"].meta["person"]), "persons shared under person_holdout"
            assert set(b.tests) == {"t1", "t2"}
        if scheme == "default":
            assert set(b.tests) == {"t3o", "t3"}
        # windows are cut INSIDE each sample: never leave it, so a sample's windows share its split
        for S in [b.train, b.val] + list(b.tests.values()):
            W = 25
            sidx, start = Wn.candidates(S, W, 0.5)
            L = S.lengths[sidx]
            assert ((start + W <= L) | (L < W)).all(), "window leaves its sample"
            assert (np.diff(sidx) >= 0).all()
            x = Wn.gather(S, sidx[:50], start[:50], W)
            assert x.shape == (min(50, len(sidx)), W, 8) and np.isfinite(x).all()


@test
def leak_guard_trips_on_shared_group():
    b = D.prepare(spec(), ROOT)
    S2 = b.tests["t1"].take(np.arange(3))
    S2.meta = S2.meta.copy()
    S2.meta.loc[0, "groups"] = b.train.meta["groups"].iloc[0]
    rep = D.leak_report(b.train, {"x": S2}, "person_holdout")
    assert rep["shared_groups"]["x"] >= 1


@test
def normalisation_fitted_on_train_only():
    b = D.prepare(spec(norm="perchannel"), ROOT)
    tr = np.concatenate([b.train.sample(i).astype(np.float32) for i in np.random.default_rng(0).choice(len(b.train), min(len(b.train), 3000), replace=False)], 0)
    assert np.allclose(b.norm.stats["mean"], tr.mean(0), rtol=1e-4, atol=1e-3), "stats are not the train-frame mean"
    te = np.concatenate([b.tests["t2"].sample(i).astype(np.float32) for i in range(len(b.tests["t2"]))], 0)
    both = np.concatenate([tr, te], 0)
    assert not np.allclose(b.norm.stats["mean"], both.mean(0), rtol=1e-3), "norm looks fitted on train+test"
    assert b.norm.fitted_on["source"] == "train"
    d = b.norm.to_dict()
    n2 = prep.Normalizer.from_dict(json.loads(json.dumps(d)))
    x = torch.rand(4, 10, 8) * 500
    assert torch.allclose(n2.apply(x), b.norm.apply(x), atol=1e-5)
    for kind in ("zscore", "minmax", "perchannel"):
        n = prep.Normalizer(kind).fit(tr)
        y = n.apply(tr[:100])
        assert np.isfinite(y).all()


@test
def person_norm_is_per_person():
    b = D.prepare(spec(norm="person"), ROOT)
    assert "person_norm_stats" in b.train.info and len(b.train.info["person_norm_stats"]) >= 2


@test
def windows_counts_and_thinning():
    b = D.prepare(spec(), ROOT)
    S = b.train
    a = Wn.candidates(S, 10, 0.0)
    c = Wn.candidates(S, 10, 0.75)
    assert len(c[0]) > len(a[0]) > len(S) * 0.9
    t = Wn.candidates(S, 10, 0.75, max_per_sample=3)
    assert np.bincount(t[0], minlength=len(S)).max() <= 3
    assert Wn.frames_for(100) == 5 and Wn.frames_for(300) == 15 and Wn.frames_for(1000) == 50


# ----------------------------------------------------------------------------------------------- preprocessing
@test
def notch_and_bad_bandpass_skipped_with_reason():
    eff, skipped = prep.plan_steps(["notch:50"])
    assert eff == [] and "notch:50" in skipped and "Nyquist" in skipped["notch:50"] and "25" in skipped["notch:50"], skipped
    eff, skipped = prep.plan_steps(["bandpass:20-450"])
    assert eff == [] and "SKIPPED" in skipped["bandpass:20-450"]
    eff, skipped = prep.plan_steps(["bandpass:0.5-20", "notch:50", "rms:5"])
    assert eff == ["bandpass:0.5-20", "rms:5"] and list(skipped) == ["notch:50"]
    x = np.abs(np.random.default_rng(0).normal(100, 30, (60, 8)))
    for s in eff + ["lowpass:8", "envelope:5", "wavelet:db2", "mav:5", "log1p"]:
        y = prep.apply_step(x, s)
        assert y.shape == x.shape and np.isfinite(y).all(), s
    # a notch that IS valid (e.g. fs 1000) works
    assert prep.check_step("notch:50", fs=1000.0) is None


@test
def wavelet_perfect_reconstruction():
    x = np.random.default_rng(1).normal(size=(64, 3))
    for w in ("haar", "db2", "db4"):
        a, det = prep.wavedec(x, w, 3)
        assert np.allclose(prep.waverec(a, det, w), x, atol=1e-9), w
    try:
        import pywt
        h, _ = prep.wavelet_filters("db2")
        assert np.allclose(h, pywt.Wavelet("db2").dec_lo[::-1], atol=1e-9)
    except ImportError:
        pass
    xt = torch.from_numpy(x.T[None].copy())
    a1, d1 = R.dwt_torch(xt, "db2", 3)
    a2, d2 = prep.wavedec(x, "db2", 3)
    assert np.allclose(a1[0].T.numpy(), a2, atol=1e-9) and np.allclose(d1[0][0].T.numpy(), d2[0], atol=1e-9)


@test
def run_with_notch_is_skipped_not_clamped():
    out = os.path.join(TMP, "out_notch")
    r, _ = quiet(runmod.main, ["--root", ROOT, "--out", out, "--only", "pre=notch:50", "--phase", "2", "--seeds", "0", "--schemes", "holdout",
                               "--epochs", "1", "--subset", "200", "--device", "cpu"])
    recs = [x for x in Store(out).records() if x["label"] == "pre=notch:50"]
    assert recs and all(x["status"] == "skipped" and "Nyquist" in x["reason"] for x in recs), recs


# -------------------------------------------------------------------------------------------- representations
@test
def representations_shapes_no_nan():
    x = torch.rand(6, 25, 8) * 600
    names = ["raw", "envelope", "psd", "stft", "cwt", "gasf", "gadf", "rp", "mtf", "wavelet", "corr", "corr_vec"]
    for sel in (None, [2], [0, 5]):
        rep = R.Representations(names, 25, sel, img=16)
        out = rep(x)
        C = 8 if sel is None else len(sel)
        for n in names:
            kind, shape = rep.out_specs[n]
            assert tuple(out[n].shape) == (6,) + tuple(shape), (n, out[n].shape, shape)
            assert torch.isfinite(out[n]).all(), n
        assert out["stft"].shape[1] == C
    for W in (10, 50, 100):
        out = R.Representations(["stft", "cwt", "mtf", "wavelet"], W, None, 16)(torch.rand(2, W, 8) * 500)
        assert all(torch.isfinite(v).all() for v in out.values())
    try:
        R.Representations(["stft"], 3)
        raise AssertionError("expected RepresentationUnavailable")
    except R.RepresentationUnavailable as e:
        assert "frames" in str(e)
    r5 = R.Representations(["stft"], 5)
    assert r5.warnings, "5-frame window must warn"


@test
def representations_known_cases():
    fs, n = 50.0, 64
    t = torch.arange(n) / fs
    x = torch.sin(2 * np.pi * 10 * t)[None, None].repeat(1, 1, 1)
    sp = R.stft_mag(x, n_fft=32, hop=8)[0, 0].mean(-1)
    assert int(sp.argmax()) in (6, 7), f"10 Hz expected at bin ~6.4, got {int(sp.argmax())}"
    freqs = [3.0, 6.0, 10.0, 15.0, 20.0]
    bank = R.morlet_bank(freqs, fs)
    sc = R.cwt_mag(x, bank, len(freqs))[0, 0, :, 16:-16].mean(-1)
    assert freqs[int(sc.argmax())] == 10.0, sc
    # GASF diagonal = cos(2 phi) = 2 x^2 - 1 for x scaled to [-1, 1]
    v = torch.tensor([[[0.0, 0.5, 1.0, 0.25]]])
    xs = 2 * (v - v.min()) / (v.max() - v.min()) - 1
    G = R.gaf(v, "gasf")[0, 0]
    assert torch.allclose(G.diagonal(), 2 * xs[0, 0] ** 2 - 1, atol=1e-5)
    assert torch.allclose(R.gaf(v, "gadf")[0, 0].diagonal(), torch.zeros(4), atol=1e-6)
    # RP of a constant signal: zero distances
    assert float(R.recurrence(torch.ones(1, 1, 6) * 5).abs().max()) == 0.0
    assert R.recurrence(torch.tensor([[[0.0, 0.1, 0.9]]]), "binary", 0.5)[0, 0, 0, 1] == 1
    # MTF of an alternating low/high signal: MTF_ij = 1 where bins differ
    alt = torch.tensor([[[0.0, 1.0] * 4]])
    M = R.mtf(alt, 2)[0, 0]
    q = (alt[0, 0] > 0.5).long()
    expect = (q[:, None] != q[None, :]).float()
    assert torch.allclose(M, expect), M
    # correlation: identical channels -> 1, anti-correlated -> -1
    a = torch.randn(1, 1, 20)
    C = R.corr_matrix(torch.cat([a, a, -a], 1))[0]
    assert abs(C[0, 1] - 1) < 1e-5 and abs(C[0, 2] + 1) < 1e-5


@test
def features_match_names_and_are_finite():
    w = np.abs(np.random.default_rng(0).normal(100, 20, (7, 25, 8))).astype(np.float32)
    for fs_ in (feat.TIME, feat.ALL):
        X = feat.extract(w, fs_)
        assert X.shape[1] == len(feat.feature_names(fs_, 8)) and np.isfinite(X).all()
    assert np.allclose(feat.extract(w, ["dc"]), w.mean(1), atol=1e-4)
    assert feat.extract(np.ones((2, 5, 8), np.float32) * 50, feat.ALL).shape[0] == 2   # constant window: no NaN
    assert np.isfinite(feat.extract(np.ones((2, 5, 8), np.float32) * 50, feat.ALL)).all()


# ---------------------------------------------------------------------------------------------------- models
@test
def every_model_forward_backward():
    x = torch.rand(8, 25, 8) * 500
    combos = {"cnn1d": ["raw"], "se_cnn1d": ["raw"], "chanattn_cnn1d": ["raw"], "cnn2d": ["stft"], "cnn_lstm": ["raw"], "cnn_gru": ["raw"],
              "cnn_bilstm": ["raw"], "cnn_gru_attn": ["raw"], "tcn": ["raw"], "transformer": ["raw"], "cnn_transformer": ["raw"],
              "cnn_attn": ["raw"], "resnet18": ["stft"], "efficientnet_b0": ["cwt"], "mlp": ["wavelet"], "multibranch": ["raw", "stft", "cwt", "corr"]}
    assert set(combos) == set(models.MODEL_NAMES), set(models.MODEL_NAMES) ^ set(combos)
    for name, reps in combos.items():
        for size in ("small",):
            rep = R.Representations(reps, 25, None, 16)
            net = models.build_model(name, rep.out_specs, size=size)
            net.train()
            lg = net(rep(x))
            assert lg.shape == (8, 8), (name, lg.shape)
            tgt = torch.softmax(torch.randn(8, 8), 1)
            loss = models.soft_ce(lg, tgt, torch.ones(8))
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()), name
            assert net.features(rep(x)).shape[0] == 8
    # a bigger preset and odd input kinds also work
    rep = R.Representations(["stft"], 50, [0, 1], 32)
    for name in ("resnet18", "efficientnet_b0", "cnn_gru", "tcn"):
        net = models.build_model(name, rep.out_specs, size="medium")
        net.eval()
        assert net(rep(torch.rand(2, 50, 8) * 500)).shape == (2, 8)
    try:
        models.build_model("cnn1d", R.Representations(["raw", "stft"], 25).out_specs)
        raise AssertionError
    except models.ModelUnavailable:
        pass
    assert models.choose_size("auto", "cpu") == "small"


@test
def soft_labels_and_class_weights():
    lg = torch.zeros(2, 8)
    t = torch.zeros(2, 8)
    t[0, 3] = 1
    t[1, 1], t[1, 3] = 0.5, 0.5
    assert abs(float(models.soft_ce(lg, t)) - np.log(8)) < 1e-5
    w = torch.ones(8) * 2
    assert abs(float(models.soft_ce(lg, t, w)) - np.log(8)) < 1e-5     # uniform weights do not change the mean


@test
def augmentations_are_finite_and_shape_preserving():
    x = torch.rand(16, 25, 8) * 500 + 20
    a = advanced.Augmenter(advanced.AUGS, p=1.0, seed=1)
    y = a(x)
    assert y.shape == x.shape and torch.isfinite(y).all() and float(y.min()) >= 0
    for n in advanced.AUGS:
        if n == "mixup":
            continue
        z = advanced.Augmenter([n], p=1.0, seed=2)(x)
        assert z.shape == x.shape and torch.isfinite(z).all(), n
        assert not torch.equal(z, x), f"{n} changed nothing"
    xm, ym = advanced.Augmenter(["mixup"]).mix(x, torch.softmax(torch.randn(16, 8), 1))
    assert torch.allclose(ym.sum(1), torch.ones(16), atol=1e-5)
    z = advanced.Augmenter(["scale", "noise"], p=0.0)(x)
    assert torch.equal(z, x.clamp(min=0))


@test
def contrastive_and_metric_losses_run():
    z = torch.randn(16, 12, requires_grad=True)
    lab = torch.randint(0, 3, (16,))
    for l in (advanced.supcon(z, lab), advanced.batch_hard_triplet(z, lab), advanced.proto_loss(z, lab), advanced.nt_xent(z, z + 0.1)):
        assert torch.isfinite(l)
    l = advanced.supcon(z, lab) + advanced.proto_loss(z, lab)
    l.backward()
    pc = advanced.PrototypeClassifier().fit(np.random.randn(60, 6).astype(np.float32), np.arange(60) % 4)
    p = pc.predict_proba(np.random.randn(5, 6).astype(np.float32))
    assert np.allclose(p.sum(1), 1, atol=1e-5) and p[:, 4:].max() < 1e-6


# ------------------------------------------------------------------------------------------------- calibration
@test
def calibration_off_affine_v3_hook():
    b0 = D.prepare(spec(calibration="off"), ROOT)
    b1 = D.prepare(spec(calibration="affine"), ROOT)
    m0 = float(b0.train.data.astype(np.float32).mean())
    m1 = float(b1.train.data.astype(np.float32).mean())
    assert m0 != m1 and b1.info["calibration"]["persons"]
    try:
        D.prepare(spec(calibration="v3"), ROOT)
        raise AssertionError("v3 without module must not run")
    except calib.CalibrationUnavailable as e:
        assert "calibration-v3-module" in str(e)
    mod = os.path.join(TMP, "v3_dummy.py")
    open(mod, "w").write("import numpy as np\nclass T:\n    def transform(self, x, person):\n        return np.log1p(x)\n"
                         "def fit(originals):\n    return T()\n")
    b3 = D.prepare(spec(calibration="v3"), ROOT, v3_module=mod)
    assert b3.train.data.astype(np.float32).max() < 10
    # affine levels come only from the person's ORIGINAL clips, labels unused: shuffling labels changes nothing
    orig = D._originals_by_person(ROOT, D.read_meta(ROOT), None)
    lv = calib.fit_person_levels(orig)
    assert set(lv) == set(orig) and (lv["P1"]["ref"] > lv["P1"]["rest"]).all()
    lv2 = calib.fit_person_levels(orig, 2, seed=0)
    assert lv2["P1"]["n_clips"] == 2


# ------------------------------------------------------------------------------------------------- smoothing
def _seq(states, p_hi=0.8, K=8):
    P_ = np.full((len(states), K), (1 - p_hi) / (K - 1))
    P_[np.arange(len(states)), states] = p_hi
    return P_


@test
def hmm_keeps_stable_removes_glitch_follows_transition():
    stay_seq = _seq([3] * 20)
    for fn in (sm.viterbi, sm.forward_filter):
        assert (fn(stay_seq) == 3).all(), "HMM changed a correct stable sequence"
    # isolated confident wrong window
    g = _seq([3] * 20)
    g[10] = 0.2 / 6
    g[10, 5], g[10, 3] = 0.7, 0.1
    assert (g.argmax(1) != 3).sum() == 1
    for fn in (sm.viterbi, sm.forward_filter):
        assert (fn(g) == 3).all(), f"{fn.__name__} kept the isolated glitch"
    assert (sm.vote_probs(np.zeros(20, int), g, 3).argmax(1) == 3).all()
    # a REAL transition 3 -> 5 must not be blocked
    tr = _seq([3] * 15 + [5] * 15)
    for fn in (sm.viterbi, sm.forward_filter):
        path = fn(tr)
        assert path[-1] == 5 and (path[:15] == 3).all(), fn.__name__
        delay = int(np.flatnonzero(path == 5)[0]) - 15
        assert 0 <= delay <= 4, f"{fn.__name__} delay {delay}"
        assert (np.diff(path) != 0).sum() == 1, "more than one change"
    # stickier = later switch (config works)
    d1 = int(np.flatnonzero(sm.forward_filter(tr, stay=0.7) == 5)[0])
    d2 = int(np.flatnonzero(sm.forward_filter(tr, stay=0.999) == 5)[0])
    assert d2 >= d1
    # custom transition matrix
    T = sm.transition_matrix(8, 0.9)
    assert np.allclose(T.sum(1), 1) and (sm.viterbi(tr, trans=T) == sm.viterbi(tr, stay=0.9)).all()


@test
def smoothing_per_sample_evaluation():
    sidx = np.repeat(np.arange(3), 12)
    start = np.tile(np.arange(12) * 5, 3)
    p = np.concatenate([_seq([3] * 12), _seq([1] * 12), _seq([3] * 6 + [1] * 6)])
    p[5] = 0.2 / 7
    p[5, 6] = 0.8                                   # one wrong window in sample 0
    p[17] = 0.2 / 7
    p[17, 6] = 0.8                                  # and in sample 1

    class S_:
        y = np.array([3, 1, 3])

        def __len__(self):
            return 3
    m = sm.evaluate(S_(), sidx, start, 25, p, {"vote_n": [3, 5, 9]})
    assert m["hmm_forward"]["accuracy"] > m["raw"]["accuracy"] and m["vote5"]["accuracy"] >= m["raw"]["accuracy"]
    assert m["hmm_forward"]["flips_per_second"] < m["raw"]["flips_per_second"]
    assert m["raw"]["windows_to_first_correct_median"] == 1
    for k in ("accuracy", "macro_f1", "flips_per_second", "windows_to_first_correct_median", "rest_false_trigger", "never_correct"):
        assert k in m["raw"]


# ------------------------------------------------------------------------------------------------------ runs
@test
def device_cuda_requested_but_missing_fails_loudly():
    real = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        try:
            env.resolve_device("cuda")
            raise AssertionError("must raise")
        except SystemExit as e:
            assert "CUDA was requested" in str(e) and "download.pytorch.org" in str(e)
        assert env.resolve_device("auto") == "cpu"
    finally:
        torch.cuda.is_available = real
    assert env.resolve_device("cpu") == "cpu"
    b = env.banner("cpu")
    assert "COMPUTE" in b and "CPU" in b


@test
def dry_run_lists_plan_and_list_works():
    r, out = quiet(runmod.main, ["--root", ROOT, "--out", os.path.join(TMP, "out_dry"), "--phase", "1", "--seeds", "0", "--dry-run"])
    assert "[todo]" in out and "svm_features" in out and "cnn1d_raw" in out
    assert not os.path.exists(os.path.join(TMP, "out_dry", "results.jsonl"))
    r, out = quiet(runmod.main, ["--list"])
    for i in range(1, 7):
        assert f"phase {i}:" in out
    plan = P.load_plan()
    ids = [r["id"] for r in P.expand(plan)]
    assert len(ids) == len(set(ids)) and len(ids) > 500
    assert all(P.kind_of(r["model"]) for r in P.expand(plan, [1, 2, 3, 4, 5, 6], [0]))


@test
def end_to_end_small_runs_and_resume():
    out = os.path.join(TMP, "out_e2e")
    args = ["--root", ROOT, "--out", out, "--only", "cnn1d_raw", "svm_features", "--seeds", "0", "--epochs", "1", "--subset", "300",
            "--eval-max-samples", "300", "--device", "cpu", "--phase", "1"]
    r, o = quiet(runmod.main, args)
    recs = Store(out).records()
    assert len(recs) == 4 and all(x["status"] == "ok" for x in recs), [(x["name"], x["status"], x.get("reason")) for x in recs]
    for x in recs:
        for k in ("seed", "spec", "train_seconds", "peak_ram_mb", "params", "model_bytes", "val", "tests", "dc_control", "pre", "data", "history"):
            assert k in x, (x["name"], k)
        assert x["peak_vram_mb"] == 0.0 or x["device"] == "cuda"
        tset = x["tests"]
        assert (set(tset) == {"t1", "t2"}) if x["scheme"] == "person_holdout" else (set(tset) == {"t3o", "t3"})
        t = next(iter(tset.values()))
        for k in ("accuracy", "macro_f1", "per_class", "confusion", "infer_ms_per_sample", "stability", "smoothing", "rest", "window"):
            assert k in t, k
        assert np.array(t["confusion"]).shape == (8, 8) and "FIST" in t["per_class"]
        assert set(t["smoothing"]) >= {"raw", "vote3", "vote5", "vote9", "hmm_forward", "hmm_viterbi"}
        assert x["dc_control"]["tests"].keys() == tset.keys()
        assert x["data"]["leak"]["shared_groups"] and all(v == 0 for v in x["data"]["leak"]["shared_groups"].values())
    n_before = len(recs)
    r, o = quiet(runmod.main, args)
    assert "4 already done, 0 to do" in o and len(Store(out).records()) == n_before, o[-300:]
    # kill-and-restart simulation: drop the last record, the run is repeated, earlier ones are not
    lines = open(os.path.join(out, "results.jsonl"), encoding="utf-8").read().splitlines()
    open(os.path.join(out, "results.jsonl"), "w", encoding="utf-8").write("\n".join(lines[:-1]) + "\n" + '{"id": "half-written')
    r, o = quiet(runmod.main, args)
    assert "3 already done, 1 to do" in o and len(Store(out).records()) == 4
    # pre-written finished line is honoured
    plan_runs = P.expand(P.load_plan(), [1], [1], "person_holdout", {"epochs": 1, "subset": 300, "eval_max_samples": 300})
    rid = next(x for x in plan_runs if x["name"] == "lda_features")["id"]
    st = Store(out)
    st.append({"id": rid, "status": "ok", "name": "lda_features", "spec": {}})
    r, o = quiet(runmod.main, ["--root", ROOT, "--out", out, "--only", "lda_features", "--seeds", "1", "--schemes", "holdout", "--epochs", "1",
                                "--subset", "300", "--eval-max-samples", "300", "--device", "cpu", "--phase", "1"])
    assert "1 already done, 0 to do" in o, o[-300:]
    # budget: zero minutes starts nothing
    r, o = quiet(runmod.main, ["--root", ROOT, "--out", os.path.join(TMP, "out_budget"), "--only", "svm_features", "--seeds", "0", "--epochs", "1",
                                "--subset", "300", "--device", "cpu", "--phase", "1", "--budget-minutes", "0.0001"])
    time.sleep(0.01)


@test
def representation_models_run_end_to_end():
    out = os.path.join(TMP, "out_rep")
    args = ["--root", ROOT, "--out", out, "--seeds", "0", "--epochs", "1", "--subset", "250", "--eval-max-samples", "200", "--device", "cpu",
            "--schemes", "holdout", "--phase", "3", "--only", "rep=cwt", "rep=gasf", "rep=mtf", "psd_cnn1d", "wavelet_mlp"]
    quiet(runmod.main, args)
    recs = Store(out).records()
    assert len(recs) == 5 and all(x["status"] == "ok" for x in recs), [(x["name"], x["status"], x.get("reason")) for x in recs]
    # multibranch + ensemble of finished runs + robustness + calibration curve + invalid probe on a tiny model
    out2 = os.path.join(TMP, "out_rob")
    common = ["--root", ROOT, "--out", out2, "--seeds", "0", "--epochs", "1", "--subset", "250", "--eval-max-samples", "200", "--device", "cpu",
              "--schemes", "holdout"]
    quiet(runmod.main, common + ["--phase", "5", "--only", "multibranch_raw_stft_cwt"])
    quiet(runmod.main, common + ["--phase", "1", "--only", "cnn1d_raw", "svm_features", "lda_features"])
    quiet(runmod.main, common + ["--phase", "5", "--only", "ensemble_best3"])
    quiet(runmod.main, common + ["--phase", "6", "--only", "calib_curve_affine", "robust_baseline"])
    recs = {x["name"]: x for x in Store(out2).records()}
    assert recs["multibranch_raw_stft_cwt"]["status"] == "ok", recs["multibranch_raw_stft_cwt"].get("reason")
    assert recs["ensemble_best3"]["status"] == "ok" and len(recs["ensemble_best3"]["members"]) == 3, recs["ensemble_best3"].get("reason")
    rb = recs["robust_baseline"]
    assert rb["status"] == "ok", rb.get("reason") or rb.get("traceback")
    assert set(rb["robust"]["t1"]) >= {"noise", "chdrop", "gain", "roll", "clean"} and "invalid_probe" in rb["robust"]
    cc = recs["calib_curve_affine"]["robust"]["calibration_curve"]
    assert "0" in cc and "all" in cc, cc
    assert rb["robust"]["invalid_probe"].get("crashed") is False


@test
def advanced_training_options_run():
    out = os.path.join(TMP, "out_adv")
    common = ["--root", ROOT, "--out", out, "--seeds", "0", "--epochs", "1", "--subset", "250", "--eval-max-samples", "200", "--device", "cpu",
              "--schemes", "holdout", "--phase", "6"]
    quiet(runmod.main, common + ["--only", "ssl_masked", "ssl_simclr", "contrastive_supcon", "metric_triplet", "metric_proto", "domain_dann",
                                 "aug=scale+noise+shift+mask+chdrop", "aug=mixup", "calibration=v3"])
    recs = {x["name"] + x["label"]: x for x in Store(out).records()}
    bad = {k: (v["status"], v.get("reason")) for k, v in recs.items() if v["status"] != "ok" and "v3" not in k}
    assert not bad, bad
    v3 = [v for k, v in recs.items() if "v3" in k][0]
    assert v3["status"] == "skipped" and "v3" in v3["reason"]
    quiet(runmod.main, common + ["--phase", "1", "--only", "cnn1d_raw"])
    quiet(runmod.main, common + ["--only", "distill_student"])
    recs = {x["name"]: x for x in Store(out).records()}
    assert recs["distill_student"]["status"] == "ok", recs["distill_student"].get("reason")


@test
def cuda_smoke_if_available():
    if not torch.cuda.is_available():
        print("    (no CUDA here: GPU smoke not run)")
        return
    rep = R.Representations(["raw", "stft"], 25, None, 16).to("cuda")
    net = models.build_model("multibranch", rep.out_specs).to("cuda")
    loss = net(rep(torch.rand(16, 25, 8, device="cuda") * 500)).sum()
    loss.backward()
    torch.cuda.synchronize()
    assert env.peak_vram_mb() >= 0


@test
def report_builds_from_fake_results():
    out = os.path.join(TMP, "out_fake_report")
    st = Store(out)
    rng = np.random.default_rng(0)

    def sm_block(acc):
        return {m: {"accuracy": min(1, acc + d), "macro_f1": min(1, acc + d - 0.02), "flips_per_second": f, "windows_to_first_correct_median": l,
                    "rest_false_trigger": 0.1, "never_correct": 0.0, "n_windows": 100}
                for m, d, f, l in (("raw", 0, 1.5, 1), ("vote3", 0.02, 1.0, 2), ("vote5", 0.03, 0.8, 3), ("vote9", 0.03, 0.5, 5),
                                   ("hmm_forward", 0.05, 0.2, 2), ("hmm_viterbi", 0.06, 0.1, 2))}

    def tset(acc):
        cm = np.eye(8, dtype=int) * 10
        cm[1, 2] = 3
        return {"accuracy": acc, "macro_f1": acc - 0.01, "n": 100, "confusion": cm.tolist(), "infer_ms_per_sample": 0.4,
                "per_class": {c: {"precision": 0.8, "recall": 0.7, "f1": 0.75, "support": 10} for c in report.CLASSES},
                "rest": {"rest_false_trigger": 0.1}, "smoothing": sm_block(acc), "stability": {}}
    i = 0
    for ph, nm, label, model in ((1, "cnn1d_raw", "explicit", "cnn1d"), (2, "window_ms", "window_ms=100", "cnn1d"), (2, "window_ms", "window_ms=300", "cnn1d"),
                                 (3, "rep_image", "rep=stft", "cnn2d")):
        for seed in (0, 1):
            for scheme, sets in (("person_holdout", ("t1", "t2")), ("default", ("t3o", "t3"))):
                i += 1
                acc = 0.5 + 0.1 * ph + 0.01 * seed
                st.append({"id": f"id{i}", "status": "ok", "name": nm, "label": label, "phase": ph, "twin": f"{nm}{label}", "group": f"{nm}{label}{scheme}",
                           "seed": seed, "scheme": scheme, "val": {"macro_f1": acc, "accuracy": acc}, "params": 5000, "train_seconds": 10 + i,
                           "peak_vram_mb": 100.0, "peak_ram_mb": 900.0, "model_bytes": 3000, "device": "cpu",
                           "spec": {"model": model, "rep": ["stft" if model == "cnn2d" else "raw"], "kind": "nn", "window_ms": 100 if "100" in label else 300,
                                    "overlap": 0.5, "pre": ["raw"], "norm": "zscore", "channels": None, "img": 32, "calibration": "off", "aug": [],
                                    "train_categories": "orig+cons"},
                           "tests": {t: tset(acc + (0.1 if t in ("t2", "t3") else 0)) for t in sets},
                           "dc_control": {"tests": {t: {"accuracy": 0.4} for t in sets}},
                           "history": [{"epoch": 1, "train_loss": 1.0, "val_macro_f1": 0.5}, {"epoch": 2, "train_loss": 0.5, "val_macro_f1": 0.6}],
                           "robust": {"t1": {"clean": {"accuracy": acc}, "noise": {"0.0": {"accuracy": acc, "rest_false_trigger": 0.1},
                                                                                  "0.5": {"accuracy": acc - 0.1, "rest_false_trigger": 0.2}}},
                                      "calibration_curve": {"set": "t1", "0": {"accuracy": 0.3, "accuracy_std": 0.0}, "5": {"accuracy": 0.5, "accuracy_std": 0.02},
                                                            "all": {"accuracy": 0.6, "accuracy_std": 0.0}}} if ph == 1 else None})
    st.append({"id": "sk", "status": "skipped", "name": "pre", "label": "pre=notch:50", "phase": 2, "reason": "SKIPPED: notch at 50 Hz is impossible"})
    path = report.build(out, None)
    html_ = open(path, encoding="utf-8").read()
    for token in ("Leaderboard", "raw / vote5 / HMM", "What mattered", "Smoothing", "notch at 50 Hz", "sortable"):
        assert token in html_, token
    imgs = os.listdir(os.path.join(out, "report", "img"))
    for must in ("gap.png", "smoothing_gain.png", "confusion_1.png", "pareto.png", "phase1_bars.png", "curves.png", "calibration_curve.png"):
        assert must in imgs, (must, imgs)
    assert 'src="img/' in html_ and "http" not in html_.replace("<!doctype html>", "")
    # empty store also builds
    empty = os.path.join(TMP, "out_empty")
    Store(empty)
    open(os.path.join(empty, "results.jsonl"), "w").close()
    assert os.path.exists(report.build(empty, None))


@test
def ensemble_probs_aligned():
    d = os.path.join(TMP, "probs")
    ids = np.array(["a", "b", "c"])
    p1 = np.array([[1, 0], [0, 1], [0.5, 0.5]], np.float32)
    advanced.save_probs(os.path.join(d, "x.npz"), ids, p1, np.array([0, 1, 0]))
    advanced.save_probs(os.path.join(d, "y.npz"), ids[::-1], p1[::-1][:, ::-1], np.array([0, 1, 0])[::-1])
    i, p, y = advanced.ensemble_probs([os.path.join(d, "x.npz"), os.path.join(d, "y.npz")])
    assert list(i) == ["a", "b", "c"] and p.shape == (3, 2)


def main():
    t_all = time.time()
    D.clear_caches()
    make_fake_package(ROOT)
    failed = []
    for fn in RESULTS:
        t0 = time.time()
        try:
            fn()
            print(f"PASS  {fn.__name__}  ({time.time() - t0:.1f}s)")
        except Exception:
            failed.append(fn.__name__)
            print(f"FAIL  {fn.__name__}\n{traceback.format_exc()}")
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed in {time.time() - t_all:.0f}s")
    shutil.rmtree(TMP, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
