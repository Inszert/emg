"""
ROB_CONTROL_V2 -- the models that drive the robot, trained on EVERYTHING.

    python training/train_rob_control.py            # 3 ML + the GRU
    python training/train_rob_control.py --ml-only
    python training/train_rob_control.py --nn-only

What is different from the zoo (`train_zoo.py`):

* NOT leave-one-person-out. Each model is fitted once, on all the windows of
  the people listed in PEOPLE (Dano, Betka, Bruno, Miso -- Barbora and anyone
  else is left out). There is therefore NO subject-independent score for these
  models and the zoo entries say so: `scores.window_acc` is empty, so they are
  never ranked or starred, and no number is quoted as a generalisation estimate.
* Eight classes: the six old gestures + UP + DOWN (renamed from POINT and FINGERS_IN_HLAFWAY on 2026-12-04, re-recorded)
  as recorded -- the folder on disk has that spelling). The two new gestures
  exist for Dano ONLY, so the models can learn "Dano's POINT" but nobody can
  say how they behave on another wearer. Balanced class weights stop Dano's
  larger number of recordings from tilting the answer; calibration and (for
  ML) per-person adaptation put every wearer on one scale.
* ML models also get a RECORDING-GROUPED 5-fold check, written as
  `scores.recording_grouped_cv` and labelled optimistic (same person, same
  sitting in train and test -- CLAUDE.md 8f). It only shows that the new
  classes are separable inside Dano's sitting.

Output: models/zoo/ROB_CONTROL_V2-<ml|nn>-<name>/ (meta.json + model file),
progress in models/rob_control_progress.json and results/rob_control_v1.log.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import emg_dataset_tool as T                                    # noqa: E402
import ml_cv                                                    # noqa: E402
import train_nn as NN                                           # noqa: E402
import train_zoo as Z                                           # noqa: E402
import zoo_roster as ZR                                         # noqa: E402
from emg_app import zoo                                         # noqa: E402

PREFIX = "ROB_CONTROL_V2"
PEOPLE = ("Dano", "Betka", "Bruno", "Miso")
ML_IDS = ("ml-rf-500-leaf3", "ml-rf-500", "ml-et-500-leaf3")
NN_KIND = "gru"
PROGRESS = os.path.join(ROOT, "models", "rob_control_progress.json")
LOG = os.path.join(ROOT, "results", "rob_control_v1.log")
PROTOCOL = ("NOT cross-validated across people: fitted once on all windows of "
            + ", ".join(PEOPLE) + ". POINT and FINGERS_IN_HLAFWAY exist for "
            "Dano only.")


SUFFIX = ""


def rob_id(base_id):
    return f"{PREFIX}{SUFFIX}-{base_id}"


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def fmt(s):
    s = int(max(0, s))
    return f"{s // 60}m{s % 60:02d}s"


class Progress:
    """Writes the table the user reads: per model state, elapsed, ETA."""

    def __init__(self, ids):
        self.t0 = time.time()
        self.rows = {i: {"state": "waiting", "started": None, "seconds": None,
                         "eta_s": None} for i in ids}
        self.prep_s = None

    def save(self):
        os.makedirs(os.path.dirname(PROGRESS), exist_ok=True)
        with open(PROGRESS, "w", encoding="utf-8") as fh:
            json.dump({"updated": time.time(), "started": self.t0,
                       "rows": self.rows, "prep_s": self.prep_s}, fh, indent=1)

    def start(self, i, eta=None):
        r = self.rows[i]
        r.update(state="training", started=time.time(), eta_s=eta)
        self.save()

    def done(self, i):
        r = self.rows[i]
        r.update(state="done", seconds=time.time() - r["started"], eta_s=0)
        self.save()


def people_to_exclude(root):
    out = []
    for name in sorted(os.listdir(root)):
        if (os.path.isdir(os.path.join(root, name)) and not name.startswith("_")
                and name not in PEOPLE):
            out.append(name)
    return out


def scores_block(cv=None):
    """The zoo `scores` of a model that has no subject-independent number."""
    return {"window_acc": None, "window_acc_std": None, "macro_f1": None,
            "vote_acc": None, "per_person": {}, "seeds": 1, "seed_std": None,
            "protocol": PROTOCOL, "n_people": len(PEOPLE),
            "cross_validated": False, "recording_grouped_cv": cv}


def grouped_cv(F, y, uid, spec, labels, seed=0):
    """Optimistic 5-fold check grouped by recording (reporting only)."""
    from sklearn.model_selection import StratifiedGroupKFold
    n = len(labels)
    pred = np.full(len(y), -1)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in folds.split(F, y, groups=uid):
        pipe = ml_cv.make_pipeline(spec, seed)
        _balance(pipe)
        pipe.fit(F[tr], y[tr])
        pred[te] = pipe.predict(F[te])
    cm = np.zeros((n, n), dtype=int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    recall = {labels[i]: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None)
              for i in range(n)}
    return {"window_acc": float((pred == y).mean()), "per_class_recall": recall,
            "confusion_matrix": cm.tolist(),
            "note": "recording-grouped 5-fold, same people in train and test: "
                    "OPTIMISTIC, not a generalisation estimate (CLAUDE.md 8f)"}


def _balance(pipe):
    clf = pipe.named_steps["clf"]
    if "class_weight" in clf.get_params():
        pipe.set_params(clf__class_weight="balanced")


# ------------------------------------------------------------------------------
# Training on MANY of the wearer's real sweeps
# ------------------------------------------------------------------------------
# A live sweep takes, per channel, the MAX over the gestures of their p95, so it
# swings with how hard each gesture was held: Dano's own sweeps of 2026-11-25 ..
# 2026-12-04 put CH3 anywhere from 174 to 1015 counts. A model fitted on ONE
# calibration scale fell to 49.6 % on the next sweep. So the wearer's windows are
# repeated under K of their real sweeps and the model learns what stays the same.

def sweep_calibrations(root, person, mode="affine"):
    """[(created_iso, resolved calibration)] of every usable sweep, oldest first."""
    path = os.path.join(root, person, "calibration_log.jsonl")
    seen, out = set(), []
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
    cur = T.load_calibration(root, person)
    records = [r.get("record") for r in rows if r.get("action") == "calibrated"]
    records.append(cur)
    for rec in records:
        if not rec or "sweep" not in str(rec.get("source")):
            continue
        iso = str(rec.get("created_iso"))
        if iso in seen:
            continue
        cal = T.resolve_calibration(rec, mode)
        if cal is not None:
            seen.add(iso)
            out.append((iso, cal))
    return sorted(out, key=lambda t: t[0])


def pick_sweeps(sweeps, k, holdout_last):
    """(train, held_out): the last `holdout_last` are never trained on."""
    held = sweeps[len(sweeps) - holdout_last:] if holdout_last else []
    pool = sweeps[:len(sweeps) - holdout_last] if holdout_last else list(sweeps)
    if len(pool) > k:
        idx = np.unique(np.linspace(0, len(pool) - 1, k).round().astype(int))
        pool = [pool[i] for i in idx]
    return pool, held


def add_variants_ml(D, person, cals):
    idx = np.flatnonzero(D["persons"] == person)
    Wd, yd, ud = D["W"][idx], D["y"][idx], D["uid"][idx]
    F, y, per, uid, W = [D["F"]], [D["y"]], [D["persons"]], [D["uid"]], [D["W"]]
    cl = list(D["cals"])
    for cal in cals:
        F.append(ml_cv.featurize(Wd, [cal] * len(idx)))
        y.append(yd)
        per.append(np.asarray([person] * len(idx), dtype=object))
        uid.append(ud)
        W.append(Wd)
        cl.extend([cal] * len(idx))
    D["F"] = np.concatenate(F)
    D["y"] = np.concatenate(y)
    D["persons"] = np.concatenate(per)
    D["uid"] = np.concatenate(uid)
    D["W"] = np.concatenate(W)
    D["cals"] = cl
    return D


def add_variants_nn(D, person, cals, root):
    import train_model as TM
    recs, _ = TM.load_recordings(root, persons=[person],
                                 exclude_codes=NN.EXCLUDE_SETS["no_errors"])
    X, y, uid, per = [D["X"]], [D["y"]], [D["uid"]], [D["persons"]]
    for cal in cals:
        Xk, yk, uk, pk, labs, _m = NN.build_sequences(
            recs, 0.7, 0.75, calibration={person: cal}, report={})
        assert list(labs) == list(D["labels"]), (labs, D["labels"])
        X.append(Xk); y.append(yk); uid.append(uk); per.append(pk)
    D["X"] = np.concatenate(X)
    D["y"] = np.concatenate(y)
    D["uid"] = np.concatenate(uid)
    D["persons"] = np.concatenate(per)
    return D


# ------------------------------------------------------------------------------
# V3: windows over stitched streams (transitions included)
# ------------------------------------------------------------------------------
class TransitionData(Z.Data):
    """Z.Data whose windows come from rob_streams (rest<->gesture transitions included)."""

    def __init__(self, root, epochs, exclude, args):
        super().__init__(root, epochs, exclude)
        self.args = args
        self._raw = None

    def _stream(self):
        if self._raw is None:
            import rob_streams as RS
            import train_model as TM
            recs, dropped = TM.load_recordings(
                self.root, persons=None, exclude_codes=NN.EXCLUDE_SETS["no_errors"],
                exclude_persons=self.exclude)
            people = sorted({r.person_id for r in recs})
            mode = T.CALIBRATION_MODE or "off"
            cal, filled, used = T.training_calibrations(self.root, mode, recs, people)
            window_s = float(self.args.window or ZR.ML_SETUP["window_s"])
            raw = RS.build(recs, people, cal, window_s, repeats=self.args.stream_repeats)
            labels = sorted(set(raw["y_names"].tolist()))
            raw.update(labels=labels, recs=recs, dropped=dropped, mode=mode, cal=cal,
                       filled=filled, used=used, window_s=window_s,
                       y=np.asarray([labels.index(v) for v in raw["y_names"]], dtype=np.int64))
            log(f"stream windows: {len(raw['y'])} "
                + str({l: int((raw['y'] == i).sum()) for i, l in enumerate(labels)}))
            self._raw = raw
        return self._raw

    def ml(self):
        if self._ml is None:
            r = self._stream()
            D = {"W": r["W"], "y": r["y"], "persons": r["persons"], "uid": r["uid"],
                 "cals": list(r["cals"]), "labels": r["labels"], "recs": r["recs"],
                 "dropped": r["dropped"],
                 "calibration": {"mode": r["mode"] if r["cal"] else "off",
                                 "subjects": sorted(r["cal"]), "filled": r["filled"],
                                 "records": r["used"]},
                 "window_samples": int(round(r["window_s"] * 60.0)), "step": 9}
            D["F"] = ml_cv.featurize(D["W"], D["cals"])
            self._ml = D
        return self._ml

    def nn(self):
        if self._nn is None:
            r = self._stream()
            X = np.asarray([T.nn_input_block(w, c) for w, c in zip(r["W"], r["cals"])],
                           dtype=np.float32)
            self._nn = {"X": X, "y": r["y"], "uid": r["uid"], "persons": r["persons"],
                        "labels": r["labels"], "meta": {},
                        "calibration": r["mode"] if r["cal"] else "off",
                        "n_recordings": len(r["recs"])}
        return self._nn

    def add_nn_variants(self, person, cals):
        r, D = self._stream(), self.nn()
        idx = np.flatnonzero(r["persons"] == person)
        Wd = r["W"][idx]
        X, y, uid, per = [D["X"]], [D["y"]], [D["uid"]], [D["persons"]]
        for cal in cals:
            X.append(np.asarray([T.nn_input_block(w, cal) for w in Wd], dtype=np.float32))
            y.append(r["y"][idx]); uid.append(r["uid"][idx]); per.append(r["persons"][idx])
        D["X"] = np.concatenate(X); D["y"] = np.concatenate(y)
        D["uid"] = np.concatenate(uid); D["persons"] = np.concatenate(per)


def holdout_report(eid, family, held, person, root, ml_data=None):
    """Accuracy of the SAVED model on the wearer's windows under sweeps it never saw."""
    import joblib
    out = []
    folder = os.path.join(zoo.zoo_root(), eid)
    if family == "ml":
        pl = joblib.load(os.path.join(folder, "model.joblib"))
        D = ml_data
        idx = np.flatnonzero(D["persons"] == person)
        n0 = len(D["cals"]) and None
        Wd = D["W"][idx]
        true = np.asarray([D["labels"][i] for i in D["y"][idx]])
        for iso, cal in held:
            F = ml_cv.featurize(Wd, [cal] * len(idx))
            pred = np.asarray([pl["labels"][i] for i in pl["model"].predict(F)])
            out.append((iso, pred, true))
    else:
        import torch
        import nn_arch
        import train_model as TM
        pl = torch.load(os.path.join(folder, "model.pt"), weights_only=False)
        labels = pl["labels"]
        mean = np.asarray(pl["scaler"]["mean"]).reshape(-1)
        std = np.asarray(pl["scaler"]["std"]).reshape(-1)
        net = nn_arch.build(pl["kind"], 8, len(labels), pl["win_samples"],
                            hidden=nn_arch.HIDDEN, dropout=nn_arch.DROPOUT, seed=0)
        net.load_state_dict(pl["state_dict"])
        net.eval()
        recs, _ = TM.load_recordings(root, persons=[person],
                                     exclude_codes=NN.EXCLUDE_SETS["no_errors"])
        for iso, cal in held:
            X, y, _u, _p, labs, _m = NN.build_sequences(
                recs, 0.7, 0.75, calibration={person: cal}, report={})
            Xs = ((np.log1p(np.abs(X)) - mean) / std).astype(np.float32)
            with torch.no_grad():
                p = net(torch.from_numpy(Xs)).argmax(1).numpy()
            out.append((iso, np.asarray([labels[i] for i in p]),
                        np.asarray([labs[i] for i in y])))
    for iso, pred, true in out:
        per_g = {g: round(100 * float((pred[true == g] == g).mean()))
                 for g in sorted(set(true))}
        log(f"  HELD-OUT sweep {iso[:19]}: {100 * float((pred == true).mean()):.1f} % "
            f"{per_g}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--ml-only", action="store_true")
    ap.add_argument("--nn-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--calib-source", choices=["derived", "saved"], default=None,
                    help="saved = a wearer's calibration.json (live sweep) is used "
                         "for training where it exists")
    ap.add_argument("--multi-calib", type=int, default=0,
                    help="repeat the wearer's windows under K of their real sweeps")
    ap.add_argument("--holdout-last", type=int, default=0,
                    help="never train on the newest N sweeps; report on them")
    ap.add_argument("--suffix", default="", help="added to the model ids (experiments)")
    ap.add_argument("--nn-augment", nargs="*", default=[],
                    help="augmentations for the net, e.g. gain noise")
    ap.add_argument("--nn-adapt", action="store_true",
                    help="per-person input standardisation for the net (absorbs a "
                         "different live calibration scale)")
    ap.add_argument("--root", default=NN.DATASET_ROOT)
    ap.add_argument("--no-cv", action="store_true",
                    help="skip the (optimistic) recording-grouped CV -- much faster on big data")
    ap.add_argument("--prefix", default=None, help="model id prefix (default: PREFIX)")
    ap.add_argument("--transitions", action="store_true",
                    help="train on stitched streams that include the rest<->gesture "
                         "transition windows (rob_streams.py) -- V3")
    ap.add_argument("--window", type=float, default=None,
                    help="ML window in seconds (default: the zoo's 1.0; V3 uses 0.7)")
    ap.add_argument("--stream-repeats", type=int, default=3,
                    help="random stitchings of each person's recordings (--transitions)")
    args = ap.parse_args(argv)
    if args.calib_source:
        T.TRAINING_CALIBRATION_SOURCE = args.calib_source
    do_ml, do_nn = not args.nn_only, not args.ml_only
    global SUFFIX, PREFIX
    SUFFIX = args.suffix
    if args.prefix:
        PREFIX = args.prefix
    if args.window:
        ZR.ML_SETUP = dict(ZR.ML_SETUP, window_s=float(args.window))
        ml_cv.ML_SETUP = ZR.ML_SETUP
    exclude = tuple(people_to_exclude(args.root))
    ids = ([rob_id(i) for i in ML_IDS] if do_ml else []) \
        + ([rob_id(ZR.nn_id(NN_KIND))] if do_nn else [])
    prog = Progress(ids)
    prog.save()
    log(f"{PREFIX}: people {', '.join(PEOPLE)}; left out: "
        f"{', '.join(exclude) or '-'}")
    import joblib
    zroot = zoo.zoo_root()
    mode = T.CALIBRATION_MODE or "off"
    t_prep = time.time()
    data = (TransitionData(args.root, args.epochs, exclude, args)
            if args.transitions else Z.Data(args.root, args.epochs, exclude))
    adapt_ml = True      # the measured ML default (TRAIN_ADAPT_ML)
    train_sw, held_sw = [], []
    if args.multi_calib:
        sweeps = sweep_calibrations(args.root, "Dano")
        train_sw, held_sw = pick_sweeps(sweeps, args.multi_calib, args.holdout_last)
        adapt_ml = False     # the variants teach the invariance instead
        log(f"{len(sweeps)} usable Dano sweeps; training on {len(train_sw)}: "
            + ", ".join(i[5:16] for i, _ in train_sw))
        log("held out (never trained on): "
            + (", ".join(i[5:16] for i, _ in held_sw) or "-"))
    adapt_nn = bool(args.nn_adapt)
    if do_ml:
        D = data.ml()
        if train_sw:
            add_variants_ml(D, "Dano", [c for _, c in train_sw])
        counts = {D["labels"][i]: int((D["y"] == i).sum())
                  for i in range(len(D["labels"]))}
        log(f"ML windows {len(D['y'])}, labels {counts}, "
            f"recordings {len(D['recs'])}, calibration {mode}")
        owners = {}
        for lab in D["labels"]:
            i = D["labels"].index(lab)
            owners[lab] = sorted(set(D["persons"][D["y"] == i].tolist()))
        log(f"who recorded what: {owners}")
    prog.prep_s = time.time() - t_prep
    prog.save()

    ns = argparse.Namespace(epochs=args.epochs)
    if do_ml:
        by_id = {ZR.ml_id(s[0]): s for s in ZR.ML_ROSTER}
        for base in ML_IDS:
            spec = by_id[base]
            eid = rob_id(base)
            prog.start(eid)
            t0 = time.time()
            log(f"[{eid}] fitting ...")
            D = data.ml()
            Fit, extras, _ = ml_cv.prepare_features(D, (), adapt_ml, 0)
            cv = (None if args.no_cv
                  else grouped_cv(Fit, D["y"], D["uid"], spec, D["labels"]))
            if cv:
                log(f"[{eid}] recording-grouped CV (optimistic): "
                    f"{cv['window_acc'] * 100:.1f} %; recall "
                    + ", ".join(f"{k} {v * 100:.0f}%" for k, v in
                                cv["per_class_recall"].items() if v is not None))
            sc = {"confusion_matrix": cv["confusion_matrix"] if cv else None}
            scores = scores_block(cv)
            folder = os.path.join(zroot, eid)
            os.makedirs(folder, exist_ok=True)
            orig = ml_cv.make_pipeline

            def balanced(entry, seed=0, n_jobs=-1, _o=orig):
                p = _o(entry, seed, n_jobs)
                _balance(p)
                return p
            ml_cv.make_pipeline = balanced
            try:
                meta = Z.fit_ml(eid, spec, D, sc, scores, folder, adapt_ml, 1,
                                joblib, ())
            finally:
                ml_cv.make_pipeline = orig
            finish(meta, eid, spec[0], "ml", folder)
            prog.done(eid)
            log(f"[{eid}] saved ({fmt(time.time() - t0)})")
            if held_sw:
                holdout_report(eid, "ml", held_sw, "Dano", args.root, D)

    if do_nn:
        eid = rob_id(ZR.nn_id(NN_KIND))
        prog.start(eid)
        t0 = time.time()
        log(f"[{eid}] fitting on the GPU, {args.epochs} epochs ...")
        D = data.nn()
        if train_sw and not getattr(data, "_nn_done", False):
            if args.transitions:
                data.add_nn_variants("Dano", [c for _, c in train_sw])
            else:
                add_variants_nn(D, "Dano", [c for _, c in train_sw], args.root)
            data._nn_done = True
        log(f"NN windows {len(D['y'])}, labels {D['labels']}")
        folder = os.path.join(zroot, eid)
        os.makedirs(folder, exist_ok=True)
        meta = Z.fit_nn(eid, NN_KIND, D, {"confusion_matrix": None},
                        scores_block(), folder, ns, tuple(args.nn_augment), adapt_nn)
        finish(meta, eid, ZR.NN_TITLES.get(NN_KIND, NN_KIND), "nn", folder)
        prog.done(eid)
        log(f"[{eid}] saved ({fmt(time.time() - t0)})")
        if held_sw:
            holdout_report(eid, "nn", held_sw, "Dano", args.root)
    log("done")


def finish(meta, eid, short, family, folder):
    meta["id"] = eid
    meta["name"] = f"{PREFIX} {short}"
    meta["rob_control"] = PREFIX.rsplit("_", 1)[-1]
    meta["trained_on_persons"] = list(PEOPLE)
    meta["description"] = (
        f"{PREFIX}: {meta.get('description', '')}  Fitted on ALL windows of "
        f"{', '.join(PEOPLE)} (not leave-one-person-out, so no "
        "subject-independent score); 8 gestures incl. UP and DOWN, "
        "which only Dano recorded.")
    meta["data_digest"] = Z.current_digest(NN.DATASET_ROOT)
    zoo.write_meta(folder, meta)


if __name__ == "__main__":
    main()
