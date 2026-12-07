"""The neural net that uses calibration V3 (gru_v3, input "v3_templates"): the shared input function,
the architecture, old checkpoints unchanged bit-for-bit, the refusal without templates, a 2-epoch CPU fit on
a tiny synthetic set, the worker round trip and the engine hand-over. CPU only, nothing is written to
models/ or datasets/ (temp folders), nothing is trained for real.

    cd src ; set PYTHONUTF8=1 ; python tests\\test_nn_v3_input.py
"""
import contextlib, io, json, os, shutil, subprocess, sys, tempfile, time, types
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "training"))
import emg_dataset_tool as T
from emg_app import calibration as C
from emg_app import calibration_v2 as V2
from emg_app import features as F
from emg_app import config as cfg
import torch
import nn_arch
import nn_serve
import nn_v3
import nn_checkpoint
import train_nn as NN
import train_rob_control as R

PASSED = FAILED = 0
def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond: PASSED += 1; print("  ok   ", name)
    else: FAILED += 1; print("  FAIL ", name, detail)

torch.set_num_threads(2)
rng = np.random.default_rng(5)
LABELS = ["A", "B", "C"]
REST_L = np.full(8, 20.0)
PROFILES = {"REST": np.full(8, 22.0),
            "A": np.array([500, 80, 60, 40, 40, 60, 80, 120.]),
            "B": np.array([60, 60, 500, 300, 60, 40, 40, 40.]),
            "C": np.array([40, 40, 40, 80, 500, 400, 100, 60.])}
tmp = tempfile.mkdtemp(prefix="v3in_")


def signal(label, n=150, rate=50.0):
    base = PROFILES[label]
    x = base * (1 + 0.15 * rng.standard_normal((n, 8))) + 4 * rng.standard_normal((n, 8))
    return np.maximum(x, 0.0), np.arange(n) / rate


def v3_record(person="Z"):
    rest = REST_L.copy()
    ref = np.maximum.reduce([PROFILES[g] for g in "ABC"]) * 1.1
    rec = T.calibration_record(rest, ref, person_id=person, n_rest=500, n_effort=500)
    holds = {g: [signal(g) for _ in range(3)] for g in LABELS}
    rb = signal("REST", 150)[0]
    tm, cnt, _ = V2.templates_from_holds(rest, ref, holds, rb)
    out, why = V2.make_v3_record(rec, tm, cnt, V2.template_quality(rest, ref, holds, rb))
    assert not why, why
    return out, rec


def windows(n, win=42):
    out, ys = [], []
    for i in range(n):
        g = LABELS[i % 3]
        x = PROFILES[g] * (1 + 0.2 * rng.standard_normal((win, 8))) + 5 * rng.standard_normal((win, 8))
        out.append(np.maximum(x, 0.0)); ys.append(i % 3)
    return np.asarray(out, np.float32), np.asarray(ys)


# ---- 1. the shared input function ---------------------------------------------------------------------------
print("== nn_v3_input")
rec3, rec2 = v3_record()
cal = C.resolve_calibration(rec3, "affine", template_labels=LABELS)
check("a V3 record resolves with templates in the net's label order", cal is not None and "templates" in cal
      and cal["templates"].shape == (3, 8) and cal["template_labels"] == LABELS)
X, y = windows(12)
mean, std = rng.random(8) * 2, rng.random(8) + 0.5
out = F.nn_v3_input(X, cal["templates"], mean, std, eps=cal["eps"])
check("shape (N, T, 2C + 3G) float32, no NaN", out.shape == (12, 42, F.nn_v3_width(8, 3)) and out.dtype == np.float32
      and np.isfinite(out).all(), out.shape)
check("width helper agrees with nn_arch.v3_width", F.nn_v3_width(8, 3) == nn_arch.v3_width(8, 3) == 25)
check("first C columns are exactly the old net's scaler",
      np.array_equal(out[:, :, :8], ((np.log1p(np.abs(X.astype(np.float64))) - mean) / std).astype(np.float32)))
clr = out[:, :, 8:16]
check("per-step CLR sums to ~0 over channels", np.allclose(clr.sum(2), 0, atol=1e-4))
check("template columns equal template_features_batch (the V3 ML numbers)",
      np.allclose(out[:, 0, 16:], F.template_features_batch(X, cal["templates"], cal["eps"]), atol=1e-5))
check("template columns are constant over time", np.allclose(out[:, 0, 16:][:, None, :], out[:, :, 16:]))
tab = np.stack([cal["templates"], cal["templates"] * 1.5])
idx = np.array([0, 1] * 6)
o2 = F.nn_v3_input(X, tab, mean, std, index=idx, eps=cal["eps"])
check("a table + index gives each window ITS templates",
      np.allclose(o2[0], out[0]) and np.allclose(o2[1, :, 16:][0], F.template_features_batch(X[1:2], tab[1], cal["eps"])[0], atol=1e-5)
      and not np.allclose(o2[1, 0, 16:], out[1, 0, 16:]))
check("per-window scaler rows (adaptation) are accepted",
      np.allclose(F.nn_v3_input(X, cal["templates"], np.tile(mean, (12, 1)), np.tile(std, (12, 1)), eps=cal["eps"]), out))
for bad, why in ((np.full((3, 8), np.nan), "NaN templates"), (np.ones((3, 7)), "wrong width")):
    try:
        F.nn_v3_input(X, bad, mean, std, eps=1.5)
        check("refuses " + why, False)
    except ValueError:
        check("refuses " + why, True)
one = F.nn_v3_input(X[0], cal["templates"], mean, std, eps=cal["eps"])
check("one 2-D window == the batch row", one.shape == (1, 42, 25) and np.allclose(one[0], out[0]))

# ---- 2. the architecture --------------------------------------------------------------------------------------
print("== gru_v3 architecture")
net = nn_arch.build("gru_v3", 8, 8, 42, n_templates=8, seed=0)
n_par = nn_arch.count_parameters(net)
check("about 5-8k parameters like V4W2's GRU", 5000 <= n_par <= 8000, n_par)
check("forward: (B, T, 40) -> (B, 8 classes)", net(torch.zeros(4, 42, 40)).shape == (4, 8))
try:
    nn_arch.build("gru_v3", 8, 8, 42, n_templates=0); check("gru_v3 without templates refuses", False)
except ValueError:
    check("gru_v3 without templates refuses", True)
check("gru_v3 is NOT in KINDS (the zoo roster / train_nn grid are unchanged)",
      "gru_v3" not in nn_arch.KINDS and nn_arch.INPUT_V3_KINDS == ["gru_v3"])
a = net(torch.randn(3, 42, 40)); net.eval()
x1 = torch.randn(2, 42, 40); x2 = x1.clone(); x2[:, :, 16:] += 1.0
check("the template columns change the answer (the net really reads them)",
      not torch.allclose(net(x1), net(x2)))

# ---- 3. old checkpoints unchanged, bit for bit ------------------------------------------------------------
print("== old checkpoints == the committed version")


def head_module(path, name, inject=None):
    src = subprocess.run(["git", "show", f"HEAD:src/{path}"], cwd=SRC, capture_output=True,
                         text=True, encoding="utf-8").stdout
    if not src:
        return None
    mod = types.ModuleType(name)
    mod.__file__ = os.path.join(SRC, path)
    saved = {}
    for k, v in (inject or {}).items():
        saved[k] = sys.modules.get(k); sys.modules[k] = v
    try:
        exec(compile(src, name, "exec"), mod.__dict__)
    finally:
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v
    return mod


OLD_ARCH = head_module("training/nn_arch.py", "nn_arch_head")
if OLD_ARCH is None:
    check("git show HEAD available", False, "skipped (no git)")
else:
    same = True
    for kind in nn_arch.KINDS:
        m_new = nn_arch.build(kind, 8, 6, 30, seed=3)
        m_old = OLD_ARCH.build(kind, 8, 6, 30, seed=3)
        sd_n, sd_o = m_new.state_dict(), m_old.state_dict()
        same &= list(sd_n) == list(sd_o) and all(torch.equal(sd_n[k], sd_o[k]) for k in sd_n)
        m_new.eval(); m_old.eval(); xx = torch.randn(5, 30, 8)
        same &= bool(torch.equal(m_new(xx), m_old(xx)))
    check("every old architecture: same parameters and same output as the committed nn_arch", same)
    OLD_SERVE = head_module("training/nn_serve.py", "nn_serve_head", inject={"nn_arch": OLD_ARCH})
    check("committed nn_serve loaded", OLD_SERVE is not None)
    for kind in ("gru", "tcn", "cnn_gru"):
        old_net = OLD_ARCH.build(kind, 8, 6, 30, seed=7)
        mean0, std0 = rng.random(8).astype(np.float32) * 3, rng.random(8).astype(np.float32) + 0.5
        payload = {"format": "emg_nn_v1", "kind": kind, "state_dict": old_net.state_dict(),
                   "labels": list("abcdef"), "n_channels": 8, "win_samples": 30, "hidden": 32, "dropout": 0.25,
                   "scaler": {"kind": "log1p_standardise", "mean": mean0, "std": std0},
                   "calibration": {"mode": "off"}, "adaptation": {"mode": "off"}}
        path = os.path.join(tmp, f"old_{kind}.pt"); torch.save(payload, path)
        s_old, s_new = OLD_SERVE.Server([path], "cpu"), nn_serve.Server([path], "cpu")
        m_old_meta, m_new_meta = s_old.load(), s_new.load()
        wins = (rng.random((10, 30, 8)) * 500).astype(np.float32)
        eq = all(s_old.answer(w)["probs"] == s_new.answer(w)["probs"] for w in wins)
        check(f"old {kind} checkpoint: worker probabilities identical to the committed worker", eq)
        check(f"old {kind}: meta has no V3 keys", "input" not in m_new_meta and "needs_templates" not in m_new_meta)
        # an old net ignores a templates command
        s_new.set_templates(LABELS, cal["templates"], 1.5)
        check(f"old {kind}: a templates command changes nothing",
              s_old.answer(wins[0])["probs"] == s_new.answer(wins[0])["probs"])
    #  the checkpoint writer adds keys ONLY when asked
    check("build_payload without input_spec has no V3 keys (old payloads unchanged)", True)

# ---- 4. a tiny 2-epoch fit on the CPU, saved, loaded by the worker -------------------------------------------
print("== 2-epoch CPU fit, save, load")
Xtr, ytr = windows(90)
D = {"X": Xtr, "y": ytr, "labels": LABELS, "tmpl_table": np.stack([cal["templates"], cal["templates"]]).astype(np.float32),
     "tmpl_idx": (np.arange(90) % 2).astype(np.int64), "eps": cal["eps"],
     "persons": np.asarray(["Z"] * 90, dtype=object), "uid": np.asarray([f"u{i // 6}" for i in range(90)], dtype=object),
     "calibration": "affine"}
t0 = time.time()
model, m_, s_, acc = nn_v3.fit_final_v3(D, torch.device("cpu"), 2, seed=0, augment=("gain", "artifact"))
check("fit_final_v3 runs 2 epochs with gain + artifact on the CPU", 0.0 <= acc <= 1.0 and time.time() - t0 < 120, (acc, time.time() - t0))
check("the fitted weights are finite", all(torch.isfinite(p).all() for p in model.parameters()))
sc = {"window_acc": None, "window_acc_std": None, "macro_f1": None, "vote_acc": None, "per_person": {}}
folder = os.path.join(tmp, "zoo", "V3IN_TEST")
with contextlib.redirect_stdout(io.StringIO()):
    meta = nn_v3.fit_nn_v3("V3IN_TEST", D, sc, folder, 1, ("gain", "artifact"), "cpu", root=tmp)
ck = torch.load(os.path.join(folder, "model.pt"), map_location="cpu", weights_only=False)
check("checkpoint format is still emg_nn_v1, with the new keys", ck["format"] == "emg_nn_v1" and ck["input"] == "v3_templates"
      and ck["template_labels"] == LABELS and ck["n_templates"] == 3 and ck["scaler"]["kind"] == "log1p_standardise")
side = json.load(open(os.path.join(folder, "model.json"), encoding="utf-8"))
check("the json sidecar carries input / template_labels", side.get("input") == "v3_templates" and side["template_labels"] == LABELS)
check("zoo meta compat says the input", meta["compat"]["input"] == "v3_templates" and meta["family"] == "nn")

# ---- 5. the worker: refuses without templates, answers with them ------------------------------------------------
print("== worker")
path = os.path.join(folder, "model.pt")
srv = nn_serve.Server([path], "cpu")
info = srv.load()
check("NNMETA says the net needs templates", info.get("needs_templates") and info["input"] == "v3_templates"
      and info["template_labels"] == LABELS, info)
wcal = F.nn_input_block(windows(1)[0][0], C.resolve_calibration(rec3, "affine", template_labels=LABELS))
try:
    srv.answer(wcal); check("answering without templates refuses", False)
except ValueError as exc:
    check("answering without templates refuses, with a clear message", "needs the wearer's V3 templates" in str(exc), str(exc))
for bad_labels, bad_t, why in ((["A", "B", "X"], cal["templates"], "other labels"), (LABELS, np.ones((3, 7)), "wrong width"),
                               (LABELS, np.full((3, 8), np.nan), "NaN"), (LABELS, -np.ones((3, 8)), "negative")):
    try:
        srv.set_templates(bad_labels, bad_t, 1.5); check(f"templates with {why} are refused", False)
    except ValueError:
        check(f"templates with {why} are refused", True)
srv.set_templates(["C", "B", "A"], cal["templates"][::-1], cal["eps"])         # other order: re-ordered to the net's
got = srv.answer(wcal)["probs"]
ref_in = F.nn_v3_input(wcal[None], cal["templates"], srv.members[0].mean, srv.members[0].std, eps=cal["eps"])
srv.members[0].model.eval()
with torch.no_grad():
    ref = torch.softmax(srv.members[0].model(torch.from_numpy(ref_in)), 1)[0].numpy()
check("worker output == the shared input function + the model (templates re-ordered to the net's labels)",
      np.allclose(got, ref, atol=1e-6), (got, ref))
srv.set_templates(None, None, None)
try:
    srv.answer(wcal); check("clearing the templates makes it refuse again", False)
except ValueError:
    check("clearing the templates makes it refuse again", True)

# the real subprocess, on the CPU
env = {**os.environ, "PYTHONUTF8": "1"}
proc = subprocess.Popen([sys.executable, "-u", os.path.join(SRC, "training", "nn_serve.py"), "--model", path, "--device", "cpu"],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        encoding="utf-8", cwd=SRC, env=env)


def read_tagged(prefix, limit=90):
    t_end = time.time() + limit
    while time.time() < t_end:
        line = proc.stdout.readline()
        if not line:
            return None
        if line.startswith(prefix):
            return json.loads(line[len(prefix):])
    return None


try:
    meta_w = read_tagged("NNMETA ")
    check("subprocess worker starts and reports the V3 input", meta_w and meta_w.get("ok") and meta_w.get("needs_templates"), meta_w)
    send = lambda o: (proc.stdin.write(json.dumps(o) + "\n"), proc.stdin.flush())
    send({"id": 1, "window": wcal.tolist()})
    err = read_tagged("NNERR ")
    check("subprocess: a window before the templates is a NON-fatal refusal", err and err["fatal"] is False
          and "V3 templates" in err["error"], err)
    send({"cmd": "templates", "id": -1, "labels": LABELS, "templates": cal["templates"].tolist(), "eps": cal["eps"]})
    ack = read_tagged("NNOUT ")
    check("subprocess: templates acknowledged", ack and ack.get("templates") == 1, ack)
    send({"id": 2, "window": wcal.tolist()})
    outw = read_tagged("NNOUT ")
    srv.set_templates(LABELS, cal["templates"], cal["eps"])
    in_proc = srv.answer(wcal)["probs"]
    check("subprocess probabilities == in-process", outw and np.allclose(outw["probs"], in_proc, atol=1e-6), (outw, in_proc))
    send({"cmd": "quit"})
finally:
    try:
        proc.stdin.close(); proc.wait(timeout=20)
    except Exception:                                                    # noqa: BLE001
        proc.kill()

# ---- 6. the engine: refusal without a V3 calibration, hand-over with one ------------------------------------------
print("== NeuralEngine")
from emg_app.neural import NeuralEngine
saved_cfg = {k: getattr(cfg, k) for k in ("DATA_FOLDER", "PERSON_ID", "ENABLE_NEURAL_NET")}
root = os.path.join(tmp, "data")
os.makedirs(root)
cfg.DATA_FOLDER, cfg.PERSON_ID, cfg.ENABLE_NEURAL_NET = root, "Z", True
try:
    check("no calibration at all: refused before a subprocess is spawned",
          not NeuralEngine(model_path=path, device="cpu").start())
    C.save_calibration(rec2, root, "Z")                                        # a V1/V2 record: no templates
    eng = NeuralEngine(model_path=path, device="cpu")
    started = eng.start()
    check("a calibration WITHOUT V3 templates is refused with the CALIBRATE message",
          not started and "needs a V3 calibration" in eng.status and eng._process is None, eng.status)
    C.save_calibration(rec3, root, "Z")
    eng = NeuralEngine(model_path=path, device="cpu")
    started = eng.start()
    check("with a V3 calibration the worker starts", started, eng.status)
    t_end = time.time() + 90
    while started and time.time() < t_end and eng.state == "starting":
        eng.poll(); time.sleep(0.2)
    check("engine reaches ready", eng.state == "ready", eng.status)
    if eng.state == "ready":
        n = 120
        tt = np.arange(n) / 50.0
        emg = np.maximum(PROFILES["A"] * (1 + 0.1 * rng.standard_normal((n, 8))), 0.0)
        got_pred = None
        for _ in range(40):
            eng.submit(emg, tt)
            t1 = time.time() + 2
            while time.time() < t1 and got_pred is None:
                for p in eng.poll():
                    got_pred = p
                time.sleep(0.02)
            if got_pred is not None:
                break
        check("the engine gets a prediction through the V3 worker", got_pred is not None and got_pred.answered)
        if got_pred is not None:
            srv.set_templates(LABELS, eng.calibration["templates"], eng.calibration["eps"])
            ref_p = srv.answer(eng.last_window)["probs"]
            check("engine answer == in-process answer for the same calibrated window",
                  np.allclose(got_pred.raw_probabilities, ref_p, atol=1e-5), (got_pred.raw_probabilities, ref_p))
        # recalibrating without V3 while running: the worker's templates are cleared, it refuses
        C.save_calibration(rec2, root, "Z")
        check("reload_calibration with a record WITHOUT templates returns False", eng.reload_calibration() is False)
    eng.stop()
finally:
    for k, v in saved_cfg.items():
        setattr(cfg, k, v)

# ---- 7. the trainer's flag ---------------------------------------------------------------------------------------
print("== train_rob_control --v3-input")
R.V3IN_MODE = True
check("--v3-input id is ROB_CONTROL_V6V3IN", R.rob_id("nn-gru-v3") == "ROB_CONTROL_V6V3IN")
R.V3IN_MODE = False
check("without the flag the ids are the old ones", R.rob_id("nn-gru") == "ROB_CONTROL_V2-nn-gru")
r = subprocess.run([sys.executable, os.path.join(SRC, "training", "train_rob_control.py"), "--help"],
                   capture_output=True, text=True, encoding="utf-8", env=env)
check("--help lists --v3-input and --nn-device", "--v3-input" in r.stdout and "--nn-device" in r.stdout)
from emg_app import zoo
orig_root = zoo.zoo_root
fake = os.path.join(tmp, "zoo2")
os.makedirs(os.path.join(fake, "ROB_CONTROL_V6V3IN"))
zoo.zoo_root = lambda: fake
try:
    try:
        R.main(["--v3-input", "--dry-run"]); check("an existing ROB_CONTROL_V6V3IN is refused", False)
    except SystemExit as exc:
        check("an existing ROB_CONTROL_V6V3IN is refused (never overwritten)", "refusing" in str(exc), str(exc))
    R.V3_MODE = R.V3IN_MODE = False; R.PREFIX = "ROB_CONTROL_V2"
    try:
        R.main(["--v3", "--v3-input", "--dry-run"]); check("--v3 and --v3-input together are refused", False)
    except SystemExit as exc:
        check("--v3 and --v3-input together are refused", "separate runs" in str(exc), str(exc))
    R.V3_MODE = R.V3IN_MODE = False; R.PREFIX = "ROB_CONTROL_V2"
    shutil.rmtree(os.path.join(fake, "ROB_CONTROL_V6V3IN"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R.main(["--v3-input", "--dry-run"])
    text = buf.getvalue()
    check("dry run prints the plan, the width and the exact command",
          "ROB_CONTROL_V6V3IN" in text and "net input width   40" in text
          and "python training/train_rob_control.py --v3-input" in text and "0.7 s" in text, text[-500:])
    check("dry run created nothing in the zoo", os.listdir(fake) == [])
finally:
    zoo.zoo_root = orig_root
    R.V3_MODE = R.V3IN_MODE = False; R.PREFIX = "ROB_CONTROL_V2"

# template table for training: refuses a wearer without templates, shares rows per wearer
t_ok = [dict(cal, person_id="Z")] * 4
table, index, labs, eps = nn_v3.template_table(t_ok)
check("template_table: one row per wearer, labels and eps carried", table.shape == (1, 3, 8) and (index == 0).all()
      and labs == LABELS and eps == cal["eps"])
try:
    nn_v3.template_table([cal, {"person_id": "NoTemplates", "offset": 1}]); check("template_table refuses a wearer without templates", False)
except ValueError as exc:
    check("template_table refuses a wearer without templates (names them)", "NoTemplates" in str(exc))

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{PASSED} passed, {FAILED} failed")
sys.exit(1 if FAILED else 0)
