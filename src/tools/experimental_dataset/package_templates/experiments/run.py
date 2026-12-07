"""Experiment runner.   python -m experiments.run --help

    python -m experiments.run --list                       phases and run counts
    python -m experiments.run --phase 1 --dry-run          what would run (done / todo)
    python -m experiments.run --phase 1 --subset 3000 --epochs 2 --out smoke_results      tiny smoke run
    python -m experiments.run --phase 1 2 3 --budget-minutes 240                          real run, stops cleanly, resumable
    python -m experiments.run --only cnn1d_raw --seeds 0

Rules enforced here: model selection (best epoch) on VALIDATION only; the test sets are evaluated ONCE, after training;
every record carries seed, preprocessing, all parameters, times, memory, metrics on the three honest test sets and the
DC-only control.  Finished run ids in <out>/results.jsonl are skipped on restart.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback

import numpy as np

os.environ.setdefault("PYTHONUTF8", "1")

from . import CLASSES, FS, advanced, calibration as calib_mod, data as D, env, metrics, plan as P, preprocessing as prep
from . import robustness as rob
from . import trainer as T
from .classic import CLASSIC
from .models import ModelUnavailable
from .representations import RepresentationUnavailable
from .store import Store

SKIP_EXC = (ModelUnavailable, RepresentationUnavailable, calib_mod.CalibrationUnavailable)


def log_to(path):
    f = open(path, "a", encoding="utf-8")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()
    return log, f


# ----------------------------------------------------------------------------------------------------- DC-only control
def dc_control_cached(bundle, spec, out_dir, log):
    key = D.data_key(spec) + "_" + P.spec_hash({"w": spec.get("window_ms"), "o": spec.get("overlap"), "s": spec.get("seed"),
                                                  "e": spec.get("eval_max_windows"), "f": spec.get("full_len"), "scheme": spec["scheme"]})
    path = os.path.join(out_dir, "dc_control", key + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    s = {**spec, "model": "dc_only", "kind": "classic", "class_weights": spec.get("class_weights", "balanced")}
    res, val = T.dc_only_control(bundle, s)
    out = {"tests": res, "val_macro_f1": val, "features": "8 channel means (dc)", "model": "ExtraTrees-100"}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    return out


# ------------------------------------------------------------------------------------------------------ ensemble run
def _best_groups(store, scheme, k):
    recs = [r for r in store.ok_records() if r.get("scheme") == scheme and r["spec"].get("kind") in ("nn", "classic")
            and (r.get("val") or {}).get("macro_f1") == (r.get("val") or {}).get("macro_f1")]
    by = {}
    for r in recs:
        by.setdefault(r["group"], []).append(r)
    rank = sorted(by.values(), key=lambda g: -np.mean([x["val"]["macro_f1"] for x in g]))
    return rank[:k]


def run_ensemble(spec, store, bundle_info_fn, log):
    mem = spec.get("members", "best:3")
    if isinstance(mem, str) and mem.startswith("best:"):
        groups = _best_groups(store, spec["scheme"], int(mem.split(":")[1]))
        if len(groups) < 2:
            raise ModelUnavailable("ensemble needs >= 2 finished runs with the same scheme; run phases 1-4 first")
        members = []
        for g in groups:
            pick = [r for r in g if r["seed"] == spec["seed"]] or g
            members.append(pick[0]["id"])
    else:
        members = list(mem)
    pd = store.probs_dir
    rec = {"members": members, "tests": {}}
    sets = [n for n in ("t1", "t2", "t3", "t3o", "tg1", "tg2") if all(os.path.exists(os.path.join(pd, f"{m}_{n}.npz")) for m in members)]
    if not sets:
        raise ModelUnavailable("members share no evaluated test set (different schemes or subsets)")
    for n in sets:
        ids, p, y = advanced.ensemble_probs([os.path.join(pd, f"{m}_{n}.npz") for m in members])
        m = metrics.score(y, p)
        m["rest"] = metrics.rest_false_trigger(y, p, 3)
        rec["tests"][n] = m
        advanced.save_probs(os.path.join(pd, f"{spec['id']}_{n}.npz"), ids, p, y)
    vs = []
    if all(os.path.exists(os.path.join(pd, f"{m}_val.npz")) for m in members):
        ids, p, y = advanced.ensemble_probs([os.path.join(pd, f"{m}_val.npz") for m in members])
        mv = metrics.score(y, p)
        rec["val"] = {"macro_f1": mv["macro_f1"], "accuracy": mv["accuracy"]}
    log(f"  ensemble of {len(members)} runs: " + ", ".join(f"{n}: {metrics.brief(rec['tests'][n])}" for n in sets))
    return rec


# --------------------------------------------------------------------------------------------------------- one run
def execute(spec, ctx, log):
    """Returns a record dict (status ok / skipped / failed).  Never raises."""
    t_start = time.time()
    store: Store = ctx["store"]
    rec = {"id": spec["id"], "name": spec["name"], "phase": spec["phase"], "label": spec["label"], "group": spec["group"],
           "twin": spec["twin"], "seed": spec["seed"], "scheme": spec["scheme"], "spec": spec, "device": ctx["device"],
           "started_iso": time.strftime("%Y-%m-%dT%H:%M:%S"), "also_in_phases": spec.get("also_in_phases")}
    try:
        env.reset_peak_vram()
        ram = env.RamPeak()
        steps, skipped = prep.plan_steps(spec.get("pre", ["raw"]))
        rec["pre"] = {"requested": spec.get("pre"), "effective": steps, "skipped": skipped}
        if skipped and not steps and any(prep.parse_step(s)[0] not in ("raw", "none", "") for s in spec.get("pre", [])):
            raise ModelUnavailable("; ".join(skipped.values()))
        if spec["kind"] == "ensemble":
            r = run_ensemble(spec, store, None, log)
            rec.update(r)
            rec.update(status="ok", seconds_total=time.time() - t_start)
            return rec
        run_dir = store.run_dir(spec["id"])
        bundle = D.prepare(spec, ctx["root"], ctx["cache_dir"], ctx["v3_module"])
        ram.tick()
        rec["data"] = {k: v for k, v in bundle.info.items() if k != "class_counts_train"}
        rec["data"]["class_counts_train"] = bundle.info["class_counts_train"]
        if spec["kind"] == "classic":
            res = T.train_classic(bundle, spec, log=log)
        else:
            if spec.get("teacher") == "auto":
                spec = dict(spec)
                spec["teacher_ckpt"] = _find_teacher(store, spec, bundle)
            deadline = ctx["deadline"]
            res = T.train_nn(bundle, spec, ctx["device"], run_dir, log=log, deadline=deadline)
        ram.tick()
        info = res["info"]
        # ---- evaluation: validation (already used for selection), then the test sets ONCE
        tests = T.evaluate_all(res["predict_fn"], bundle, spec, save_dir=store.probs_dir, run_id=spec["id"])
        vws, W = T.make_ws(bundle.val, spec, train=False)
        if len(vws):
            vp = res["predict_fn"](bundle.val, vws)
            vm, vprobs = T.evaluate_probs(bundle.val, vws, vp)
            advanced.save_probs(os.path.join(store.probs_dir, f"{spec['id']}_val.npz"), bundle.val.meta["sample_id"].values, vprobs, bundle.val.y)
            rec["val"] = {"macro_f1": vm["macro_f1"], "accuracy": vm["accuracy"], "n": vm["n"]}
        else:
            rec["val"] = {"macro_f1": float("nan"), "accuracy": float("nan"), "n": 0}
        rec["tests"] = tests
        # ---- model size
        mp = os.path.join(run_dir, "model.pt" if spec["kind"] == "nn" else "model.joblib")
        size = res["save"](mp) if spec["kind"] == "nn" else res["model"].size_bytes(mp)
        rec["model_bytes"] = int(size)
        if not ctx["save_models"]:
            os.remove(mp)
        # ---- DC-only control (same windows/data, 8 channel means), cached per data setup
        try:
            rec["dc_control"] = dc_control_cached(bundle, spec, ctx["out"], log)
        except Exception as e:
            rec["dc_control"] = {"error": f"{type(e).__name__}: {e}"}
        # ---- robustness (after the test evaluation; nothing is tuned on it)
        if spec.get("robust") or spec.get("calib_curve") or spec.get("invalid_probe"):
            rec["robust"] = _robustness(spec, res, bundle, ctx, log)
        info = dict(info)
        hist = info.pop("history", [])
        rec["info"] = info
        rec["history"] = hist
        rec["params"] = info.get("n_params")
        rec["train_seconds"] = info.get("train_seconds")
        rec["epochs_run"] = info.get("epochs_run")
        rec["peak_vram_mb"] = env.peak_vram_mb()
        rec["peak_ram_mb"] = ram.tick()
        rec["status"] = "ok"
        rec["seconds_total"] = time.time() - t_start
        log("  honest T1: " + metrics.brief(tests.get("t1")) + " | T2: " + metrics.brief(tests.get("t2")) +
            " | T3: " + metrics.brief(tests.get("t3")) + " | val F1 " + f"{rec['val']['macro_f1']:.3f}")
        del res
    except SKIP_EXC as e:
        rec.update(status="skipped", reason=str(e), seconds_total=time.time() - t_start)
        log(f"  SKIPPED: {e}")
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        rec.update(status="failed", reason=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:],
                   seconds_total=time.time() - t_start)
        log(f"  FAILED: {type(e).__name__}: {e}")
    finally:
        gc.collect()
        env.empty_cache()
    return rec


def _find_teacher(store, spec, bundle):
    key = D.data_key(spec)
    best = None
    for r in store.ok_records():
        s = r["spec"]
        if s.get("kind") != "nn" or r.get("scheme") != spec["scheme"] or r["id"] == spec["id"]:
            continue
        if s.get("window_ms") != spec.get("window_ms") or D.data_key(s) != key:
            continue
        ck = os.path.join(store.out, "runs", r["id"], "model.pt")
        if not os.path.exists(ck):
            continue
        v = (r.get("val") or {}).get("macro_f1", -1)
        if best is None or v > best[0]:
            best = (v, ck)
    if best is None:
        raise ModelUnavailable("distillation needs a finished teacher run with the same data setup and window "
                               "(run phases 1-4 first, with model saving on)")
    return best[1]


def _robustness(spec, res, bundle, ctx, log):
    dev = ctx["device"]

    def predict_samples(S):
        ws, _ = T.make_ws(S, spec, train=False)
        wp = res["predict_fn"](S, ws)
        from . import windows
        return windows.aggregate(ws.sidx, wp, len(S))

    out = {}
    names = [n for n in ("t1", "t2", "t3o", "t3", "tg1", "tg2") if n in bundle.tests]
    if spec.get("robust"):
        for n in names:
            out[n] = rob.suite(predict_samples, bundle.tests[n], int(spec.get("robust_max_samples", 4000)), log=log)
    if spec.get("calib_curve") and names:
        n = "t1" if "t1" in bundle.tests else names[0]
        out["calibration_curve"] = {"set": n, **rob.calibration_curve(bundle, predict_samples, n, log=log)}
    if spec.get("invalid_probe"):
        meta = bundle.ctx["meta"]
        pos = np.flatnonzero((meta["category"] == "invalid_samples").values)
        pos = D.stratified_cap(meta, pos, int(spec.get("robust_max_samples", 2000)), 0)
        if len(pos):
            raw = D.load_samples(bundle.ctx["root"], meta, pos, bundle.ctx["cache_dir"], "invalid")
            lv = None
            if bundle.ctx["calibration"] == "affine":
                lv = calib_mod.fit_person_levels(D._originals_by_person(bundle.ctx["root"], meta, bundle.ctx["cache_dir"]))
            S = D.process_set(raw, bundle.ctx["steps"], lv, bundle.ctx["person_norm"])
            out["invalid_probe"] = rob.invalid_probe(predict_samples, S)
        else:
            out["invalid_probe"] = {"skipped": "no invalid_samples in the metadata"}
    return out


# ------------------------------------------------------------------------------------------------------------- CLI
def build_parser():
    ap = argparse.ArgumentParser(prog="python -m experiments.run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", type=int, nargs="*", help="phase numbers 1..6 (default: all)")
    ap.add_argument("--only", nargs="*", help="run ids (prefix), names or labels to run")
    ap.add_argument("--list", action="store_true", help="list phases and the number of runs, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print the plan (done/todo) and exit; trains nothing")
    ap.add_argument("--budget-minutes", type=float, default=None, help="stop starting new runs after this many minutes (resumable)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--root", default=None, help="dataset package root (default: current dir or the folder above experiments/)")
    ap.add_argument("--out", default=None, help="results folder (default <root>/experiment_results)")
    ap.add_argument("--plan", default=None, help="another plan.yaml")
    ap.add_argument("--seeds", default=None, help="comma list, e.g. 0,1,2 (default from plan.yaml)")
    ap.add_argument("--schemes", default="both", choices=["both", "holdout", "default"],
                    help="both = train the person_holdout twin (T1,T2) and the default twin (T3); see README")
    ap.add_argument("--subset", type=int, default=None, help="at most N training samples (val N/4, test sets N): quick runs")
    ap.add_argument("--max-train", type=int, default=None, help="cap on training samples only")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs (smoke tests)")
    ap.add_argument("--max-windows-epoch", type=int, default=None)
    ap.add_argument("--eval-max-samples", type=int, default=None)
    ap.add_argument("--size", default=None, choices=["small", "medium", "large", "auto"])
    ap.add_argument("--cache", default=None, help="folder for cached sample sets (speeds up repeated loads)")
    ap.add_argument("--calibration-v3-module", default=None, help="python file with fit()/transform() for calibration=v3")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--no-save-models", action="store_true")
    ap.add_argument("--max-run-minutes", type=float, default=None, help="per-run wall-clock cap for neural training")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    plan = P.load_plan(args.plan)
    if args.list:
        for ph in sorted(plan["phases"]):
            runs = P.expand(plan, [ph], schemes=args.schemes)
            n_seed0 = len([r for r in runs if r["seed"] == runs[0]["seed"]]) if runs else 0
            print(f"phase {ph}: {plan['phases'][ph].get('title', '')}  -> {len(runs)} runs ({n_seed0} per seed, schemes={args.schemes})")
        return 0
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    overrides = {}
    if args.subset:
        overrides["subset"] = args.subset
    if args.max_train:
        overrides["max_train"] = args.max_train
    if args.epochs:
        overrides["epochs"] = args.epochs
    if args.max_windows_epoch:
        overrides["max_windows_epoch"] = args.max_windows_epoch
    if args.eval_max_samples:
        overrides["eval_max_samples"] = args.eval_max_samples
    if args.size:
        overrides["size"] = args.size
    schemes = {"holdout": "person_holdout"}.get(args.schemes, args.schemes)
    runs = P.select_runs(P.expand(plan, args.phase, seeds, schemes, overrides), args.only)
    try:
        root = D.find_root(args.root)
    except D.DatasetNotFound as e:
        if args.dry_run:
            root = os.getcwd()
        else:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
    out = args.out or os.path.join(root, "experiment_results")
    store = Store(out, create=not args.dry_run)
    done = store.finished_ids(args.retry_failed)
    todo = [r for r in runs if r["id"] not in done]
    if args.dry_run:
        print(f"Plan: {len(runs)} runs selected, {len(runs) - len(todo)} already finished, {len(todo)} to do. Results: {out}")
        for r in runs:
            st = "done" if r["id"] in done else "todo"
            print(f"  [{st}] {r['id']} phase {r['phase']} seed {r['seed']} {r['scheme']:<14} {r['name']:<22} {r['label']:<28} "
                  f"{r['kind']}:{r['model']}")
        return 0
    device = env.resolve_device(args.device)
    print(env.banner(device))
    print(f"dataset: {root}\nresults: {out}\n{len(runs)} runs selected, {len(runs) - len(todo)} already done, {len(todo)} to do")
    ctx = {"store": store, "device": device, "root": root, "out": out, "cache_dir": args.cache or os.path.join(out, "cache"),
           "v3_module": args.calibration_v3_module, "save_models": not args.no_save_models, "deadline": None}
    t0 = time.time()
    budget = args.budget_minutes * 60 if args.budget_minutes else None
    log, f = log_to(os.path.join(out, "run.log"))
    n_ok = n_skip = n_fail = 0
    for i, spec in enumerate(todo, 1):
        if budget and time.time() - t0 > budget:
            log(f"\nBUDGET reached ({args.budget_minutes:g} min): stopping with {len(todo) - i + 1} runs left. Re-run the same command to resume.")
            break
        if args.max_run_minutes:
            ctx["deadline"] = time.time() + args.max_run_minutes * 60
        elif budget:
            ctx["deadline"] = t0 + budget + 60
        log(f"\n[{i}/{len(todo)}] {spec['id']} phase {spec['phase']} {spec['name']} ({spec['label']}) seed {spec['seed']} scheme {spec['scheme']}")
        rec = execute(spec, ctx, log)
        store.append(rec)
        if rec["status"] == "ok":
            n_ok += 1
        elif rec["status"] == "skipped":
            n_skip += 1
        else:
            n_fail += 1
    log(f"\nfinished: {n_ok} ok, {n_skip} skipped (reason in results), {n_fail} failed, {time.time() - t0:.0f}s.  Report: python -m experiments.report --out {out}")
    f.close()
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
