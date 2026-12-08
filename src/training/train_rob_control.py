"""
ROB_CONTROL_V2 -- the models that drive the robot, trained on EVERYTHING.

    python training/train_rob_control.py            # 3 ML + the GRU
    python training/train_rob_control.py --ml-only
    python training/train_rob_control.py --nn-only

    # Calibration V3 (doc/ROBOT_CONTROL_CALIBRATION_V3_DESIGN.md), NOT run yet -- see --v3 below:
    python training/train_rob_control.py --v3 --dry-run                  # plan only, trains nothing
    python training/train_rob_control.py --v3 --nn-only --nn-kind gru circ_gru
    python training/train_rob_control.py --v3 --ml-only

    # A NET that really reads the V3 templates (ROB_CONTROL_V6V3IN), NOT trained yet:
    python training/train_rob_control.py --v3-input --dry-run            # plan, trains nothing
    python training/train_rob_control.py --v3-input                       # the real run (GPU, ~1 h)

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
V3_PREFIX = "ROB_CONTROL_V5CALIBV3"
V3_MODE = False                  # --v3: the calibration-V3 models (see main)
V3_ML_ID = "ml-v3-vote"          # the one ML entry of --v3: extra trees + random forest, soft vote
V3_ML_PARTS = ("ET-500-leaf3", "RF-500-leaf3")
V3IN_MODE = False                # --v3-input: the net whose INPUT carries the V3 templates
V3IN_ID = "ROB_CONTROL_V6V3IN"
V3IN_KIND = "gru_v3"


def rob_id(base_id):
    if V3IN_MODE:                # one model: the V3-input GRU
        return V3IN_ID
    if V3_MODE:                  # ROB_CONTROL_V5CALIBV3 (gru), ...-circ (circ_gru), ...-ml (the vote)
        return {"nn-gru": PREFIX, "nn-circ-gru": PREFIX + "-circ",
                V3_ML_ID: PREFIX + "-ml"}.get(base_id, f"{PREFIX}-{base_id}")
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
    if hasattr(pipe, "members"):                      # a FitVote: every member
        for m in pipe.members:
            _balance(m)
        return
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


def sweeps_with_templates(sweeps, recs, person, labels, k=3):
    """V3: each of the wearer's old sweeps (rest / reference) gets templates derived under ITS OWN
    numbers from `person`'s recordings (a sweep from before V3 has no template block). Labels of
    the held-out people are never read: only this person's recordings are."""
    from emg_app import calibration_v2 as V2
    mine = [r for r in recs if r.person_id == person]
    out = []
    for n, (iso, cal) in enumerate(sweeps):
        c = V2.with_derived_templates(cal, mine, labels, k=k, seed=n)
        if c is not None:
            out.append((iso, c))
    return out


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
        self.v3 = False                  # set by main() for a V3 ML run (templates per wearer)
        self.v3_input = False            # set by main() for --v3-input: the net also gets the templates

    def _stream(self):
        if self._raw is None:
            import rob_streams as RS
            import train_model as TM
            recs, dropped = TM.load_recordings(
                self.root, persons=None, exclude_codes=NN.EXCLUDE_SETS["no_errors"],
                exclude_persons=self.exclude)
            people = sorted({r.person_id for r in recs})
            mode = T.CALIBRATION_MODE or "off"
            if self.v3:
                from emg_app import calibration_v2 as V2
                import train_model as TM
                cal, filled, used, v3 = V2.training_calibrations_v3(self.root, mode, recs, people)
                TM.V3_INFO.update(labels=list(v3["labels"]), filled=v3["filled"],
                                  template_uids=v3["template_uids"],
                                  eps=next((c["eps"] for c in cal.values() if "eps" in c), None))
                log(f"V3 templates for {len(v3['template_uids'])} wearer(s), labels "
                    f"{', '.join(v3['labels'])}; filled: {v3['filled']}")
            else:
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
            if self.v3_input:
                import nn_v3
                table, idx, tl, eps = nn_v3.template_table(r["cals"])
                if list(tl) != list(r["labels"]):
                    raise SystemExit(f"template labels {tl} are not the class labels {r['labels']}")
                self._nn.update(tmpl_table=table, tmpl_idx=idx, eps=eps)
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
        if self.v3_input:               # every variant window uses ITS sweep's templates
            import nn_v3
            rows, idx = [D["tmpl_table"]], [D["tmpl_idx"]]
            base = len(D["tmpl_table"])
            for j, cal in enumerate(cals):
                one, _i, _l, _e = nn_v3.template_table([cal])
                rows.append(one)
                idx.append(np.full(len(Wd), base + j, dtype=np.int64))
            D["tmpl_table"], D["tmpl_idx"] = np.concatenate(rows), np.concatenate(idx)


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
    ap.add_argument("--nn-augment", nargs="*", default=None,
                    help="augmentations for the net, e.g. gain noise (--v3 default: gain artifact; "
                         "pass --nn-augment with no names for none)")
    ap.add_argument("--nn-kind", nargs="+", default=[NN_KIND],
                    help="net architecture(s), e.g. gru circ_gru (one model each)")
    ap.add_argument("--v3", action="store_true",
                    help="calibration V3 models ROB_CONTROL_V5CALIBV3 (gru), ...-circ (circ_gru) and "
                         "...-ml (extra trees + RF soft vote on the 'v3' feature family). The V4W2 "
                         "recipe (0.7 s windows, all data incl. WAVE_RIGHT, transitions, 12 sweeps, "
                         "2 stitchings), the net with gain + artifact augmentation. Saved NEXT TO the "
                         "other zoo models, nothing is overwritten (refused if the id exists)")
    ap.add_argument("--v3-input", action="store_true",
                    help="ROB_CONTROL_V6V3IN: ONE net (gru_v3) whose input carries the wearer's V3 templates "
                         "(per-step channel log-ratios + distances to the gesture templates), so it uses "
                         "calibration V3 the way the V3 ML model does. V4W2 recipe (0.7 s, all data, "
                         "transitions, 12 sweeps, 2 stitchings), augmentation gain + artifact. Needs V3 "
                         "calibration ON at live time. Refused if the id exists (--force)")
    ap.add_argument("--nn-device", choices=["cuda", "cpu"], default="cuda",
                    help="cuda for the real run; cpu only for a smoke test (--v3-input)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be trained (ids, recipe, data, V3 templates) and stop")
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing zoo id")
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
    ap.add_argument("--stream-repeats", type=int, default=None,
                    help="random stitchings of each person's recordings (--transitions)")
    args = ap.parse_args(argv)
    global V3_MODE, V3IN_MODE
    if args.v3 and args.v3_input:
        raise SystemExit("--v3 (the ML vote + V5CALIBV3 nets) and --v3-input (ROB_CONTROL_V6V3IN) are "
                         "separate runs; pick one")
    V3_MODE = bool(args.v3)
    V3IN_MODE = bool(args.v3_input)
    if args.v3_input:                                     # the V4W2 recipe, with the V3 input
        args.transitions = True
        args.window = args.window or 0.7
        args.multi_calib = args.multi_calib or 12
        args.stream_repeats = args.stream_repeats or 2
        args.nn_only, args.ml_only = True, False
        args.prefix = args.prefix or V3IN_ID
        args.nn_kind = [V3IN_KIND]
        if args.nn_augment is None:
            args.nn_augment = ["gain", "artifact"]
        if args.nn_adapt:
            raise SystemExit("--nn-adapt is not supported with --v3-input (the templates already put "
                             "every wearer on one scale)")
    if args.v3:                                           # the V4W2 recipe, then V3 on top
        args.transitions = True
        args.window = args.window or 0.7
        args.multi_calib = args.multi_calib or 12
        args.stream_repeats = args.stream_repeats or 2
        args.prefix = args.prefix or V3_PREFIX
        if args.nn_augment is None:
            args.nn_augment = ["gain", "artifact"]
    args.stream_repeats = args.stream_repeats or 3
    args.nn_augment = args.nn_augment or []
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
    ml_jobs = ([(V3_ML_ID, None)] if args.v3 else [(i, None) for i in ML_IDS]) if do_ml else []
    ids = [rob_id(i) for i, _ in ml_jobs] + (
        [rob_id(ZR.nn_id(k)) for k in args.nn_kind] if do_nn else [])
    zroot0 = zoo.zoo_root()
    taken = [i for i in ids if (args.v3 or args.v3_input) and os.path.exists(os.path.join(zroot0, i)) and not args.force]
    if taken:
        raise SystemExit(f"refusing to overwrite existing zoo model(s): {', '.join(taken)} "
                         "(--force, or --prefix / --suffix for another name)")
    if args.dry_run:
        return dry_run(args, ids, exclude, do_ml, do_nn)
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
    if args.v3_input:
        data.v3 = True               # every wearer gets derived templates (also in the stream's calibrations)
        data.v3_input = True
    if args.v3 and do_ml:
        #  the 'v3' feature family: every wearer gets derived templates (calibration_v2.
        #  training_calibrations_v3); the model setup says so, and the payload records the labels
        data.v3 = True
        ZR.ML_SETUP = dict(ZR.ML_SETUP, feature_set="v3")
        ml_cv.ML_SETUP = ZR.ML_SETUP
    adapt_ml = True      # the measured ML default (TRAIN_ADAPT_ML)
    train_sw, held_sw = [], []
    if args.multi_calib:
        sweeps = sweep_calibrations(args.root, "Dano")
        train_sw, held_sw = pick_sweeps(sweeps, args.multi_calib, args.holdout_last)
        adapt_ml = False     # the variants teach the invariance instead
        if args.v3 and do_ml:
            labs = data.ml()["labels"]
            recs_all = data.ml()["recs"]
            train_sw = sweeps_with_templates(train_sw, recs_all, "Dano", labs)
            held_sw = sweeps_with_templates(held_sw, recs_all, "Dano", labs)
        elif args.v3_input:          # the net needs each old sweep's templates (derived under ITS numbers)
            st = data._stream()
            train_sw = sweeps_with_templates(train_sw, st["recs"], "Dano", st["labels"])
            held_sw = []             # no held-out evaluation in this script (see tools/test_v5calibv3.py)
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
        for base, _x in ml_jobs:
            if args.v3:
                spec = ("V3-vote(" + " + ".join(V3_ML_PARTS) + ")", "vote_v3", "none", {})
            else:
                spec = by_id[base]
            eid = rob_id(base)
            prog.start(eid)
            t0 = time.time()
            log(f"[{eid}] fitting ...")
            D = data.ml()
            orig = ml_cv.make_pipeline
            if args.v3:
                def v3_vote(entry, seed=0, n_jobs=-1, _o=orig):
                    from emg_app.prediction import FitVote
                    return FitVote([_o(by_id[ZR.ml_id(n)], seed + k, n_jobs)
                                    for k, n in enumerate(V3_ML_PARTS)])
                ml_cv.make_pipeline = v3_vote
            Fit, extras, _ = ml_cv.prepare_features(D, (), adapt_ml, 0)
            ml_cv.make_pipeline = v3_vote if args.v3 else orig     # the CV builds the same vote
            try:
                cv = (None if args.no_cv
                      else grouped_cv(Fit, D["y"], D["uid"], spec, D["labels"]))
            finally:
                ml_cv.make_pipeline = orig
            if cv:
                log(f"[{eid}] recording-grouped CV (optimistic): "
                    f"{cv['window_acc'] * 100:.1f} %; recall "
                    + ", ".join(f"{k} {v * 100:.0f}%" for k, v in
                                cv["per_class_recall"].items() if v is not None))
            sc = {"confusion_matrix": cv["confusion_matrix"] if cv else None}
            scores = scores_block(cv)
            folder = os.path.join(zroot, eid)
            os.makedirs(folder, exist_ok=True)
            maker = v3_vote if args.v3 else orig

            def balanced(entry, seed=0, n_jobs=-1, _o=maker):
                p = _o(entry, seed, n_jobs)
                _balance(p)
                return p
            ml_cv.make_pipeline = balanced
            prep0 = ml_cv.prepare_features
            if args.v3:                  # design 3.6: gain + artifact, ONE augmented copy per window
                ml_cv.prepare_features = (lambda D_, a_, ad_, s_, copies=1, _p=prep0:
                                          _p(D_, a_, ad_, s_, copies))
            try:
                meta = Z.fit_ml(eid, spec, D, sc, scores, folder, adapt_ml, 1,
                                joblib, ("gain", "artifact") if args.v3 else ())
            finally:
                ml_cv.make_pipeline = orig
                ml_cv.prepare_features = prep0
            finish(meta, eid, spec[0], "ml", folder)
            prog.done(eid)
            log(f"[{eid}] saved ({fmt(time.time() - t0)})")
            if held_sw:
                holdout_report(eid, "ml", held_sw, "Dano", args.root, D)

    for NN_KIND_i in (args.nn_kind if do_nn else []):
        nn_kind = NN_KIND_i
        eid = rob_id(ZR.nn_id(nn_kind))
        prog.start(eid)
        t0 = time.time()
        log(f"[{eid}] fitting on the GPU, {args.epochs} epochs ...")
        D = data.nn()
        if train_sw and not getattr(data, "_nn_done", False):
            if args.v3 and do_ml and not args.v3_input:   # the plain net takes plain calibrations
                train_sw = [(i, {k: v for k, v in c.items() if k not in ("templates", "eps", "template_labels")})
                            for i, c in train_sw]
            if args.transitions:
                data.add_nn_variants("Dano", [c for _, c in train_sw])
            else:
                add_variants_nn(D, "Dano", [c for _, c in train_sw], args.root)
            data._nn_done = True
        log(f"NN windows {len(D['y'])}, labels {D['labels']}")
        folder = os.path.join(zroot, eid)
        os.makedirs(folder, exist_ok=True)
        if args.v3_input:
            import nn_v3
            log(f"V3 input: {D['tmpl_table'].shape[0]} template set(s) (one per wearer / sweep), "
                f"{D['tmpl_table'].shape[1]} gestures, eps {D['eps']}")
            meta = nn_v3.fit_nn_v3(eid, D, scores_block(), folder, args.epochs,
                                   tuple(args.nn_augment), args.nn_device, args.root)
            meta["name"] = "ROB_CONTROL_V6V3IN gru_v3"
        else:
            meta = Z.fit_nn(eid, nn_kind, D, {"confusion_matrix": None},
                            scores_block(), folder, ns, tuple(args.nn_augment), adapt_nn)
        finish(meta, eid, ZR.NN_TITLES.get(nn_kind, NN_KIND), "nn", folder)
        prog.done(eid)
        log(f"[{eid}] saved ({fmt(time.time() - t0)})")
        if held_sw:
            holdout_report(eid, "nn", held_sw, "Dano", args.root)
    log("done")


def dry_run(args, ids, exclude, do_ml, do_nn):
    """Print the plan and stop: nothing is trained, written or loaded onto a GPU."""
    import train_model as TM
    print("DRY RUN - nothing is trained or written")
    print(f"  prefix            {PREFIX}{'  (calibration V3)' if (args.v3 or args.v3_input) else ''}")
    print(f"  models            {', '.join(ids)}")
    print(f"  people            {', '.join(PEOPLE)}; left out: {', '.join(exclude) or '-'}")
    print(f"  window            {args.window or ZR.ML_SETUP['window_s']} s, transitions {args.transitions}, "
          f"stream repeats {args.stream_repeats}, multi-calib {args.multi_calib}")
    if do_ml:
        print("  ML                " + (" + ".join(V3_ML_PARTS) + " soft vote on feature_set 'v3', augment "
                                       "gain + artifact (1 copy)" if args.v3 else ", ".join(ML_IDS)))
    if args.v3_input:
        print("  NN input          window ++ per-step channel log-ratio ++ 3 numbers per gesture template "
              "(emg_app.features.nn_v3_input); the live worker gets the wearer's V3 templates and "
              "REFUSES without them")
    if do_nn:
        print(f"  NN                {', '.join(args.nn_kind)}, {args.epochs} epochs, augment "
              f"{args.nn_augment or 'none'}, adapt {args.nn_adapt}")
    recs, dropped = TM.load_recordings(args.root, persons=None, exclude_codes=NN.EXCLUDE_SETS["no_errors"],
                                       exclude_persons=exclude)
    people = sorted({r.person_id for r in recs})
    labels = sorted({r.label for r in recs})
    print(f"  data              {len(recs)} recordings ({len(dropped)} dropped), people {people}, labels {labels}")
    mode = T.CALIBRATION_MODE or "off"
    if (args.v3 and do_ml) or args.v3_input:
        from emg_app import calibration_v2 as V2
        cal, _f, _u, info = V2.training_calibrations_v3(args.root, mode, recs, people)
        print(f"  V3 templates      for {sorted(info['template_uids'])}; filled from others: "
              f"{ {p: f for p, f in info['filled'].items() if f} or 'none'}")
        if args.v3_input:
            import nn_arch
            print(f"  net input width   {nn_arch.v3_width(8, len(info['labels']))} columns "
                  f"(8 window + 8 per-step log-ratio + 3 x {len(info['labels'])} templates)")
        else:
            print(f"  feature width     {len(T.model_feature_names('v3', False, None, info['labels']))}")
    if args.v3_input:
        print("  exact command     python training/train_rob_control.py --v3-input"
              + (f" --epochs {args.epochs}" if args.epochs != 150 else "")
              + (f" --prefix {args.prefix}" if args.prefix != V3IN_ID else "") + "   (run from src/)")
    print("  it would write    models/zoo/<id>/ for each id above, models/rob_control_progress.json, "
          "results/rob_control_v1.log")
    print("  existing zoo models (V4, V4W, V4W2, ...) are never touched")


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
    if V3IN_MODE:
        meta["calibration_v3"] = {
            "feature_set": "nn input 'v3_templates' (window ++ per-step channel log-ratio ++ "
                           "cosine / CLR distance / log level ratio to each gesture template)",
            "template_labels": list(meta["compat"].get("template_labels") or []),
            "augment": ["gain", "artifact"],
            "needs_v3_record": True,
        }
        meta["description"] = (
            f"{PREFIX}: CALIBRATION V3 net. A GRU whose input also carries the wearer's V3 templates "
            "(relations between channels per time step, and the window's distances to the wearer's "
            "own gesture templates), fused after the recurrent part. It REFUSES to run for a wearer "
            "whose calibration.json has no V3 templates for all its gestures (CALIBRATE, version V3). "
            "Recipe of ROB_CONTROL_V4W2: 0.7 s windows, all data incl. WAVE_RIGHT, transitions, "
            "stitched streams, 12 real sweeps with their own derived templates, gain + arm-swing "
            "artefact augmentation. Trained on " + ", ".join(PEOPLE)
            + "; not cross-validated across people. Not yet tested live.")
    elif V3_MODE:
        import train_model as TM
        meta["calibration_v3"] = {
            "feature_set": "v3" if family == "ml" else "calibrated windows (nn_input_block, unchanged)",
            "template_labels": list(TM.V3_INFO["labels"]) if family == "ml" else None,
            "augment": ["gain", "artifact"],
            "needs_v3_record": family == "ml",
        }
        meta["description"] = (
            f"{PREFIX}: CALIBRATION V3 model. "
            + ("Soft vote of extra trees + random forest on the 'v3' feature family (relations between "
               "channels, trend, window against the wearer's own per-gesture templates); it REFUSES to "
               "run for a wearer whose calibration.json has no V3 templates for all its gestures "
               "(CALIBRATE, version V3). "
               if family == "ml" else
               "Net on the calibrated windows exactly as V4W2 (V3 changes the net only through its "
               "training: gain + arm-swing artefact augmentation, 12 of the wearer's real sweeps). ")
            + "Recipe of ROB_CONTROL_V4W2: 0.7 s windows, all data incl. WAVE_RIGHT, transitions, "
              "stitched streams. Trained on "
            + ", ".join(PEOPLE) + "; not cross-validated across people. Not yet tested live.")
    zoo.write_meta(folder, meta)


if __name__ == "__main__":
    main()
