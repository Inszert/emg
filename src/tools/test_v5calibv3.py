"""
Offline check of a zoo NN model against a previous one (CPU, no robot, no GUI).

    cd src
    set PYTHONUTF8=1
    python tools\\test_v5calibv3.py --new ROB_CONTROL_V5CALIBV3-nn-gru --old ROB_CONTROL_V4W2-nn-gru --out results\\v5calibv3_test.md

What it does (everything read-only: models/ and datasets/ are never written):
  1. sanity   : both load through training/nn_serve.Server (the live worker's own
                loader), labels / window / parameters / size / CPU latency.
  2. in-sample: windows (0.7 s, step 0.175 s) from every recording, built exactly like
                the trainers (resample span to 60 Hz, derived affine calibration per
                person, sliding windows) -> accuracy, macro-F1, per person / gesture.
                ALL of these were seen in training -> optimistic, not generalisation.
  3. SIMULATED noise robustness: arm-swing bursts, gain x0.6 / x1.6, dead channel,
                additive noise; accuracy and REST false-trigger rate, 3 seeds.
  4. verdict generated from the numbers only + what this test cannot show.

A model whose checkpoint says `input: "v3_templates"` (ROB_CONTROL_V6V3IN, training/nn_v3.py) is fed
EXACTLY what the live worker feeds it: emg_app.features.nn_v3_input over the calibrated window and
the templates of the person the window belongs to (derived from that person's own recordings,
k = 3 per gesture, labels used only for that person's templates -- the same derivation as training,
so the templates and the scored windows overlap: in-sample). Section 2b then swaps the templates
(rolled gesture order, another person's) to show whether the net really reads them.

    python tools\\test_v5calibv3.py --new ROB_CONTROL_V6V3IN-DOES-NOT-EXIST --old ROB_CONTROL_V4W2-nn-gru   (see --help)
    python tools\\test_v5calibv3.py --new ROB_CONTROL_V6V3IN --old ROB_CONTROL_V4W2-nn-gru --out results\\v6v3in_test.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
for p in (SRC, os.path.join(SRC, "training")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

KNOWN_KEYS = {"format", "kind", "architecture", "state_dict", "labels", "n_channels",
              "win_samples", "window_s", "overlap", "model_fs", "hidden", "dropout",
              "emg_mode", "scaler", "calibration", "adaptation", "augmentation", "data",
              "stats", "device_trained_on", "created", "created_iso"}
MIN_CONF = 0.5
PERTS = ["clean", "arm_swing_bursts", "gain_x0.6", "gain_x1.6", "dead_channel", "add_noise"]


# ----------------------------------------------------------------------------- models
class Loaded:
    def __init__(self, zid, zoo_root, device):
        import nn_serve
        self.id = zid
        d = os.path.join(zoo_root, zid)
        self.path = os.path.join(d, "model.pt")
        for f in ("model.pt", "model.json"):
            if not os.path.isfile(os.path.join(d, f)):
                raise SystemExit(f"ERROR: zoo model '{zid}' is missing {f} "
                                 f"(looked in {d}). Is the training finished?")
        self.size = os.path.getsize(self.path)
        self.json = json.load(open(os.path.join(d, "model.json"), encoding="utf-8"))
        self.meta_zoo = {}
        mp = os.path.join(d, "meta.json")
        if os.path.isfile(mp):
            self.meta_zoo = json.load(open(mp, encoding="utf-8"))
        self.server = nn_serve.Server([self.path], device)
        self.info = self.server.load()
        self.member = self.server.members[0]
        self.labels = list(self.server.labels)
        self.win = self.server.win_samples
        self.params = self.info["n_parameters"]
        self.extra_keys = sorted(set(self.member.payload) - KNOWN_KEYS)
        self.cal_v3 = ("calibration_v3" in self.json) or ("calibration_v3" in self.member.payload)
        self.trained_on = list(self.meta_zoo.get("trained_on_persons") or
                               (self.member.payload.get("calibration") or {}).get("subjects") or [])
        self.cal_mode = (self.member.payload.get("calibration") or {}).get("mode", "off")
        self.needs_templates = bool(self.member.needs_templates)
        self.template_labels = list(self.member.template_labels)
        self.input = self.member.input

    def latency_ms(self, W, n=200):
        n = min(n, len(W))
        for i in range(5):
            self.server.answer(W[i % len(W)])
        ts = []
        for i in range(n):
            t0 = time.perf_counter()
            self.server.answer(W[i])
            ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts)), n

    def proba(self, W, bs=4096, tmpl=None):
        """`tmpl` = (table (K, G, 8), index (len(W),)): each window's wearer's templates, only read
        by a net with the V3 input (it goes through the same Member.prepare_batch the worker uses)."""
        import torch
        out = []
        m = self.member
        with torch.no_grad():
            for i in range(0, len(W), bs):
                blk = np.asarray(W[i:i + bs], dtype=np.float32)
                if m.needs_templates:
                    if tmpl is None:
                        raise SystemExit(f"ERROR: {self.id} needs V3 templates and none were built")
                    x = m.prepare_batch(blk, tmpl[0], tmpl[1][i:i + bs])
                else:
                    x = m.scale(blk)
                out.append(torch.softmax(m.model(torch.from_numpy(x)), 1).numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)), np.float32)


# ----------------------------------------------------------------------------- data
def build_windows(root, labels, win, step, cal_mode, max_windows, seed, log, need_templates=False):
    """... + (when a model needs V3 templates) the per-person templates: returns tmpl = (table, idx,
    eps, persons_with_templates) with idx aligned to the returned windows, else tmpl = None."""
    import emg_dataset_tool as T
    recs = T.load_dataset(root, stage="prefer_trimmed", prefer="npz")
    people = sorted({r.person_id for r in recs})
    log(f"loaded {len(recs)} recordings, people: {', '.join(people)}")
    info = None
    if need_templates:
        from emg_app import calibration_v2 as V2
        table, _notes, _used, info = V2.training_calibrations_v3(root, cal_mode, recs, people,
                                                                  template_labels=list(labels))
        log(f"V3 templates for: {', '.join(sorted(info['template_uids'])) or 'nobody'}; "
            f"filled from others: { {p: f for p, f in info['filled'].items() if f} or 'none'}")
    else:
        table, _notes, _used = T.training_calibrations(root, cal_mode, recs, people)
    log(f"calibrations ({cal_mode}): {', '.join(sorted(table)) or 'none'}")
    index = {n: i for i, n in enumerate(labels)}
    row_of = {p: i for i, p in enumerate(sorted(p for p in table if "templates" in table[p]))} if need_templates else {}
    Ws, ys, ps, skipped, rows = [], [], [], {}, []
    for rec in recs:
        if rec.label not in index:
            skipped[rec.label] = skipped.get(rec.label, 0) + 1
            continue
        if need_templates and rec.person_id not in row_of:
            skipped[f"(no V3 templates for {rec.person_id})"] = skipped.get(f"(no V3 templates for {rec.person_id})", 0) + 1
            continue
        a, b = rec.label_start_index, rec.label_end_index
        if b - a < 4:
            continue
        seconds = max(1e-6, float(rec.t_rel[b - 1] - rec.t_rel[a]))
        n_out = max(win, int(round(seconds * 60.0)))
        block = T.resample_uniform(rec.emg[a:b], rec.t_rel[a:b], n_out)
        block = T.nn_input_block(block, table.get(rec.person_id))
        w = T.sliding_windows(block, win, step)
        if w.shape[0] == 0:
            continue
        Ws.append(np.ascontiguousarray(w, dtype=np.float32))
        ys.append(np.full(w.shape[0], index[rec.label], dtype=np.int64))
        ps.append(np.full(w.shape[0], rec.person_id, dtype=object))
        rows.append(np.full(w.shape[0], row_of.get(rec.person_id, 0), dtype=np.int64))
    W, y, p = np.concatenate(Ws), np.concatenate(ys), np.concatenate(ps)
    ridx = np.concatenate(rows)
    del Ws, recs
    total = len(W)
    if max_windows and total > max_windows:
        sel = np.sort(np.random.default_rng(seed).choice(total, max_windows, replace=False))
        W, y, p, ridx = W[sel], y[sel], p[sel], ridx[sel]
    tmpl = None
    if need_templates:
        persons = sorted(row_of, key=row_of.get)
        tmpl = (np.stack([np.asarray(table[q]["templates"], dtype=np.float32) for q in persons]), ridx,
                float(table[persons[0]]["eps"]), persons)
    return W, y, p, total, skipped, table, tmpl


# ----------------------------------------------------------------------------- metrics
def macro_f1(y, pred, k):
    f = []
    for c in range(k):
        tp = np.sum((y == c) & (pred == c))
        fp = np.sum((y != c) & (pred == c))
        fn = np.sum((y == c) & (pred != c))
        if tp + fp + fn == 0:
            continue
        f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else float("nan")


def rest_false_trigger(P, y, labels):
    r = labels.index("REST")
    m = y == r
    if not m.any():
        return float("nan")
    pred = P[m].argmax(1)
    conf = P[m].max(1)
    return float(np.mean((pred != r) & (conf >= MIN_CONF)))


def robot_pred(P, labels):
    r = labels.index("REST")
    pred = P.argmax(1)
    return np.where(P.max(1) >= MIN_CONF, pred, r)


# ----------------------------------------------------------------------------- perturbations
def perturb(name, W, rng):
    X = W.astype(np.float32).copy()
    n, L, C = X.shape
    fs = 60.0
    if name == "clean":
        return X
    if name == "gain_x0.6":
        return X * 0.6
    if name == "gain_x1.6":
        return X * 1.6
    if name == "dead_channel":
        X[np.arange(n), :, rng.integers(0, C, n)] = 0.0
        return X
    if name == "add_noise":
        X += rng.normal(0.0, 15.0, X.shape).astype(np.float32)
        return np.maximum(X, 0.0)
    if name == "arm_swing_bursts":
        t = np.arange(L) / fs
        freq = rng.uniform(0.5, 2.5, n)
        phase = rng.uniform(0, 1, n)
        for i in range(n):
            period = 1.0 / freq[i]
            k0 = -1
            sig = np.zeros(L, np.float32)
            while True:
                t0 = (k0 + phase[i]) * period
                k0 += 1
                if t0 > t[-1]:
                    break
                dur = rng.uniform(0.04, 0.15)
                if t0 + dur < 0:
                    continue
                amp = rng.uniform(20, 150)
                u = (t - t0) / dur
                inside = (u >= 0) & (u <= 1)
                sig[inside] += amp * np.sin(np.pi * u[inside]) ** 2
            gains = rng.uniform(0.5, 1.0, C).astype(np.float32)
            X[i] += sig[:, None] * gains[None, :]
        return X
    raise ValueError(name)


# ----------------------------------------------------------------------------- report
def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"


def verdict_word(new, old, spread, higher_better=True, floor=0.005):
    if new is None or old is None or np.isnan(new) or np.isnan(old):
        return "n/a", float("nan")
    d = new - old
    tol = max(spread, floor)
    if abs(d) <= tol:
        return "equal", d
    good = (d > 0) == higher_better
    return ("new better" if good else "new worse"), d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu"], help="CPU only (GPU may be busy)")
    ap.add_argument("--root", default=os.path.join(SRC, "datasets"))
    ap.add_argument("--zoo", default=os.path.join(SRC, "models", "zoo"))
    ap.add_argument("--window-s", type=float, default=0.7)
    ap.add_argument("--overlap", type=float, default=0.75)
    ap.add_argument("--max-windows", type=int, default=0, help="subsample windows (0 = all)")
    ap.add_argument("--pert-windows", type=int, default=20000,
                    help="windows used per perturbation run (random subset of the above)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)

    t_start = time.time()

    def log(s):
        print(f"[{time.time() - t_start:6.1f}s] {s}", flush=True)

    import torch
    torch.set_num_threads(max(1, a.threads))

    new, old = Loaded(a.new, a.zoo, a.device), Loaded(a.old, a.zoo, a.device)
    same = a.new == a.old
    log(f"loaded {a.new} and {a.old}")
    problems = []
    if new.labels != old.labels:
        problems.append(f"LABELS DIFFER: new {new.labels} vs old {old.labels}")
    if new.win != old.win:
        raise SystemExit(f"ERROR: window sizes differ ({new.win} vs {old.win}); cannot compare.")
    if new.cal_mode != old.cal_mode:
        problems.append(f"calibration modes differ: new {new.cal_mode}, old {old.cal_mode}; "
                        f"the NEW model's mode is used for the windows")
    labels = new.labels
    if new.labels != old.labels:
        # map old probabilities onto new label order where possible
        raise SystemExit("ERROR: label sets differ; this script compares models with equal labels.\n"
                         + "\n".join(problems))
    win = new.win
    step = max(1, int(round(win * (1.0 - a.overlap))))

    need_v3 = new.needs_templates or old.needs_templates
    for m in (new, old):
        if m.needs_templates and m.template_labels != labels:
            raise SystemExit(f"ERROR: {m.id} has template labels {m.template_labels}, not {labels}")
    W, y, persons, total, skipped, table, tmpl = build_windows(
        a.root, labels, win, step, new.cal_mode, a.max_windows, 0, log, need_templates=need_v3)
    k = len(labels)
    log(f"windows: {len(W)} used of {total} (win {win}, step {step}); skipped labels: {skipped or 'none'}")

    # 1 sanity / latency (the worker needs SOME wearer's templates to answer: the first person's)
    lat = {}
    for m in (new, old):
        if m.needs_templates:
            m.server.set_templates(labels, tmpl[0][0], tmpl[2])
        lat[m.id] = m.latency_ms(W)
    log("latency done")

    # 2 in-sample
    P = {m.id: m.proba(W, tmpl=tmpl) for m in (new, old)}
    log("in-sample inference done")
    people = sorted(set(persons))
    ins = {}
    for m in (new, old):
        pr = P[m.id]
        pred = pr.argmax(1)
        rp = robot_pred(pr, labels)
        d = {"acc": float(np.mean(pred == y)), "f1": macro_f1(y, pred, k),
             "acc_robot": float(np.mean(rp == y)),
             "rest_ft": rest_false_trigger(pr, y, labels),
             "per_person": {}, "per_gesture": {}}
        for p in people:
            mk = persons == p
            d["per_person"][p] = (float(np.mean(pred[mk] == y[mk])), macro_f1(y[mk], pred[mk], k), int(mk.sum()))
        for c, name in enumerate(labels):
            mk = y == c
            d["per_gesture"][name] = (float(np.mean(pred[mk] == c)) if mk.any() else float("nan"), int(mk.sum()))
        ins[m.id] = d
    agree = float(np.mean(P[new.id].argmax(1) == P[old.id].argmax(1)))
    mad = float(np.mean(np.abs(P[new.id] - P[old.id])))

    # 3 perturbations
    rngsel = np.random.default_rng(123)
    sel = np.arange(len(W)) if len(W) <= a.pert_windows else np.sort(
        rngsel.choice(len(W), a.pert_windows, replace=False))
    Ws, ys = W[sel], y[sel]
    tmpl_sel = (tmpl[0], tmpl[1][sel]) if tmpl else None
    pert = {m.id: {p: {"acc": [], "rest_ft": [], "acc_robot": []} for p in PERTS} for m in (new, old)}
    for pi, name in enumerate(PERTS):
        for rep in range(a.reps):
            rng = np.random.default_rng(1000 * (pi + 1) + rep)
            Xp = perturb(name, Ws, rng)
            for m in (new, old):
                pr = m.proba(Xp, tmpl=tmpl_sel)
                pert[m.id][name]["acc"].append(float(np.mean(pr.argmax(1) == ys)))
                pert[m.id][name]["acc_robot"].append(float(np.mean(robot_pred(pr, labels) == ys)))
                pert[m.id][name]["rest_ft"].append(rest_false_trigger(pr, ys, labels))
            del Xp
        log(f"perturbation {name} done")

    # 2b does a V3-input net really read the templates?
    abl = {}
    for m in (new, old):
        if not m.needs_templates:
            continue
        table_, idx_ = tmpl[0], tmpl[1]
        variants = {"own templates (as live)": (table_, idx_),
                    "gesture order rolled by one (wrong template for every gesture)": (np.roll(table_, 1, axis=1), idx_)}
        if len(table_) > 1:
            variants["another person's templates"] = (table_, (idx_ + 1) % len(table_))
        for name, tm_ in variants.items():
            pr = m.proba(W, tmpl=tm_)
            abl.setdefault(m.id, {})[name] = (float(np.mean(pr.argmax(1) == y)), macro_f1(y, pr.argmax(1), k))
        log(f"template ablation done for {m.id}")

    # ------------------------------------------------------------------ markdown
    L = []
    w = L.append
    w(f"# NN comparison: `{new.id}` (new) vs `{old.id}` (old)\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `tools/test_v5calibv3.py`, CPU, read-only. "
      f"Run time {time.time() - t_start:.0f} s.\n")
    if same:
        w("> NOTE: new and old are the SAME model (dry run of the script), all differences are zero by construction.\n")
    for pbl in problems:
        w(f"> WARNING: {pbl}\n")

    w("## 1. Sanity\n")
    w("| | new | old |\n|---|---|---|")
    w(f"| id | {new.id} | {old.id} |")
    w(f"| kind / hidden | {new.info['kind']} / {new.info['hidden']} | {old.info['kind']} / {old.info['hidden']} |")
    w(f"| labels equal | yes ({', '.join(labels)}) | |")
    w(f"| window (samples / s) | {win} / {new.info['window_s']} | {old.win} / {old.info['window_s']} |")
    w(f"| parameters | {new.params} | {old.params} |")
    w(f"| file size (model.pt) | {new.size} B | {old.size} B |")
    w(f"| calibration mode in checkpoint | {new.cal_mode} | {old.cal_mode} |")
    w(f"| created | {new.info.get('created_iso','')} | {old.info.get('created_iso','')} |")
    w(f"| trained on | {', '.join(new.trained_on) or '?'} | {', '.join(old.trained_on) or '?'} |")
    w(f"| CPU latency / window (median of {lat[new.id][1]}, {a.threads} threads) | "
      f"{lat[new.id][0]:.2f} ms | {lat[old.id][0]:.2f} ms |")
    w(f"| extra checkpoint keys | {', '.join(new.extra_keys) or 'none'} | {', '.join(old.extra_keys) or 'none'} |")
    w(f"| `calibration_v3` block present | {'yes' if new.cal_v3 else 'no'} | {'yes' if old.cal_v3 else 'no'} |")
    w(f"| net input | {new.input} | {old.input} |")
    if new.needs_templates or old.needs_templates:
        w("\nA model here reads V3 templates (`input: v3_templates`): it is fed exactly what the live worker "
          "feeds it, `emg_app.features.nn_v3_input` over the calibrated window and the templates of the "
          f"window's person (derived from that person's own recordings, k = 3 per gesture; people with "
          f"templates: {', '.join(tmpl[3])}). Those templates come from the same recordings that are scored "
          "below, so the V3-input net's in-sample numbers are even more optimistic than the plain net's; "
          "compare it with the plain net only through section 3 (perturbations) and 2b, and judge it "
          "live (TEST MODEL on a fresh V3 calibration).")
    elif new.cal_v3:
        w("\nThe new model carries a `calibration_v3` block. This test feeds the net the plain "
          "`affine` calibrated windows (the net contract `nn_input_block`), as the V3 design says "
          "the net takes plain calibrations; the block itself is not applied here.")
    w(f"\nWindows: {len(W)} used of {total} available ({win} samples at 60 Hz, step {step}); "
      f"recordings with labels unknown to the model were skipped: {skipped or 'none'}. "
      f"No dedup is applied (the trainers dedupe).\n")

    w("## 2. Agreement and IN-SAMPLE accuracy\n")
    w("**IMPORTANT: both models were trained on ALL these recordings, so every number in this section "
      "is IN-SAMPLE and optimistic. It is NOT a generalisation estimate.** "
      "People that are not in a model's training set (see 'trained on' above) are the only partly "
      "out-of-sample rows, and the calibration of those people is derived from their own recordings.\n")
    w(f"Agreement of argmax between new and old: {pct(agree)}; mean absolute probability difference: {mad:.4f}.\n")
    w("| metric | new | old | diff (new-old) |\n|---|---|---|---|")
    for key, nm in (("acc", "accuracy (argmax)"), ("f1", "macro-F1"),
                    ("acc_robot", f"accuracy, robot rule (conf<{MIN_CONF} -> REST)"),
                    ("rest_ft", "REST false-trigger rate")):
        w(f"| {nm} | {pct(ins[new.id][key])} | {pct(ins[old.id][key])} | "
          f"{100 * (ins[new.id][key] - ins[old.id][key]):+.2f} pt |")
    w("\nPer person (accuracy / macro-F1, windows):\n")
    w("| person | in training (new/old) | windows | new acc | old acc | new F1 | old F1 |\n|---|---|---|---|---|---|---|")
    for p in people:
        a1, f1n, nw = ins[new.id]["per_person"][p]
        a2, f2n, _ = ins[old.id]["per_person"][p]
        w(f"| {p} | {'yes' if p in new.trained_on else 'NO'}/{'yes' if p in old.trained_on else 'NO'} "
          f"| {nw} | {pct(a1)} | {pct(a2)} | {pct(f1n)} | {pct(f2n)} |")
    w("\nPer gesture recall:\n")
    w("| gesture | windows | new | old | diff |\n|---|---|---|---|---|")
    for g in labels:
        r1, n1 = ins[new.id]["per_gesture"][g]
        r2, _ = ins[old.id]["per_gesture"][g]
        w(f"| {g} | {n1} | {pct(r1)} | {pct(r2)} | {100 * (r1 - r2):+.2f} pt |")

    if abl:
        w("\n### 2b. Does the V3-input net really read the templates? (IN-SAMPLE)\n")
        w("The same windows, the same net, only the templates handed to it change. A net that ignores the "
          "templates would not move; a large drop for the wrong templates shows it relies on them (and "
          "therefore on the wearer's V3 calibration being right).\n")
        w("| model | templates given | accuracy | macro-F1 |\n|---|---|---|---|")
        for mid, d in abl.items():
            for name, (acc_, f1_) in d.items():
                w(f"| {mid} | {name} | {pct(acc_)} | {pct(f1_)} |")
    w("\n## 3. Noise robustness (SIMULATED, not real arm movement)\n")
    w(f"Perturbations are added to the calibrated windows (the calibrated scale is close to device counts, "
      f"target {new.member.payload.get('calibration', {}).get('target', '?')}), on a random subset of "
      f"{len(Ws)} windows; the same perturbed input is given to both models; {a.reps} repetitions with fixed "
      f"seeds, mean +- std. (a) arm swing: bursts at 0.5-2.5 Hz, 20-150 counts, 40-150 ms, per-channel gain "
      f"0.5-1; (b) gain x0.6 / x1.6; (c) one random dead channel per window; (d) additive Gaussian noise "
      f"sd 15 counts (floored at 0). REST false trigger = true-REST windows predicted as a gesture with "
      f"confidence >= {MIN_CONF}; below that counts as REST. These are in-sample windows, so the clean row "
      f"is optimistic too.\n")
    w("| perturbation | acc new | acc old | REST false-trig new | REST false-trig old | robot-rule acc new | robot-rule acc old |\n|---|---|---|---|---|---|---|")

    def ms(v):
        return f"{100 * np.mean(v):.1f} +- {100 * np.std(v):.1f}%"
    for name in PERTS:
        pn, po = pert[new.id][name], pert[old.id][name]
        w(f"| {name} | {ms(pn['acc'])} | {ms(po['acc'])} | {ms(pn['rest_ft'])} | {ms(po['rest_ft'])} "
          f"| {ms(pn['acc_robot'])} | {ms(po['acc_robot'])} |")

    # verdict
    w("\n## 4. Verdict (generated from the numbers above only)\n")
    w("Rule: 'equal' when |difference| is within the larger seed std of the two models (or 0.5 pt for "
      "in-sample metrics without seeds); otherwise better/worse by the direction of the metric.\n")
    w("| metric | verdict | diff (new-old) | seed spread (std) |\n|---|---|---|---|")
    for key, nm, hb in (("acc", "in-sample accuracy", True), ("f1", "in-sample macro-F1", True),
                        ("rest_ft", "in-sample REST false trigger", False)):
        v, d = verdict_word(ins[new.id][key], ins[old.id][key], 0.0, hb)
        w(f"| {nm} | {v} | {100 * d:+.2f} pt | n/a (single fit) |")
    for name in PERTS:
        for key, nm, hb in (("acc", "accuracy", True), ("rest_ft", "REST false trigger", False)):
            vn, vo = pert[new.id][name][key], pert[old.id][name][key]
            sp = max(np.std(vn), np.std(vo))
            v, d = verdict_word(float(np.mean(vn)), float(np.mean(vo)), float(sp), hb)
            w(f"| {name}: {nm} (SIMULATED) | {v} | {100 * d:+.2f} pt | {100 * sp:.2f} pt |")
    w("\n### What this test cannot show\n")
    for s in ("Real arm movement: the arm-swing bursts are a synthetic add-on, not real motion artefacts, "
              "electrode shift or sweat.",
              "The real robot: no latency of the control loop, no smoothing/stability logic "
              "(STABLE_PREDICTIONS, CONFIRM_S), no real-time behaviour; only the single-window MIN_CONFIDENCE rule.",
              "New people: all recordings were seen in training by both models (except people explicitly "
              "marked NO above), so nothing here measures generalisation to a new wearer or a new sitting.",
              "A real calibration sweep: calibrations are DERIVED from recordings (labels unused), not the "
              "live ones used on the robot, and no V3 templates are applied to the net.",
              "Differences in the clean in-sample rows reflect fit to the training data, not usefulness."):
        w(f"- {s}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    # plot
    png = os.path.splitext(a.out)[0] + ".png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        x = np.arange(len(PERTS))
        for j, (key, title) in enumerate((("acc", "accuracy (SIMULATED perturbations)"),
                                          ("rest_ft", "REST false-trigger rate (SIMULATED)"))):
            for off, m, col in ((-0.2, new, "#d95f02"), (0.2, old, "#1f77b4")):
                vals = [pert[m.id][p][key] for p in PERTS]
                ax[j].bar(x + off, [100 * np.mean(v) for v in vals], 0.4,
                          yerr=[100 * np.std(v) for v in vals], label=("new " if off < 0 else "old ") + m.id,
                          color=col, capsize=2)
            ax[j].set_xticks(x)
            ax[j].set_xticklabels(PERTS, rotation=30, ha="right", fontsize=8)
            ax[j].set_ylabel("%")
            ax[j].set_title(title, fontsize=10)
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(png, dpi=110)
        plt.close(fig)
        w(f"\n![robustness]({os.path.basename(png)})")
    except Exception as exc:                                  # noqa: BLE001
        w(f"\n(plot skipped: {exc})")
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
