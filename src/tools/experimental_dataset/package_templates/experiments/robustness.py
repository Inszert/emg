"""Robustness evaluations of a TRAINED model (no training here, no tuning on these results):

  noise       additive Gaussian noise relative to each sample's mean level
  chdrop      k pods dead (set to the sample's own minimum)
  gain        global amplitude change (electrode contact / effort)
  roll        band placement: the 8 pods rotated by r positions (the ring is circular)
  rest false-trigger rate  (share of true REST that comes out as a gesture), reported with every perturbation
  calibration-data curve   how many of a NEW person's original clips are needed to fit the affine calibration
  invalid probe            intentionally corrupted samples: must not crash, should not be confident
  subject-/session-independence are split schemes (data.py: person_holdout, group_holdout) chosen per run

`predict_samples(S) -> probs (n, 8)` is supplied by run.py (window prediction + aggregation of the trained model).
Perturbations act on the stored (calibrated, pre-processed) signal in the count domain, before the model's normalisation.
"""
from __future__ import annotations

import numpy as np

from . import REST_INDEX, metrics
from .data import SampleSet, stratified_cap

NOISE = [0.0, 0.1, 0.25, 0.5, 1.0]
CHDROP = [0, 1, 2, 3]
GAIN = [0.5, 0.7, 1.0, 1.4, 2.0]
ROLL = [-2, -1, 0, 1, 2]


def _frame_idx(S):
    return np.repeat(np.arange(len(S)), S.lengths)


def _unit(S, fi):
    a = np.abs(S.data.astype(np.float32)).mean(1)
    return np.bincount(fi, a, minlength=len(S)) / np.maximum(S.lengths, 1) + 1e-3


def _copy(S, data):
    return SampleSet(data, S.offsets, S.y_soft, S.active, S.meta, S.name, dict(S.info))


def perturb(S: SampleSet, kind: str, level, seed: int = 0) -> SampleSet:
    rng = np.random.default_rng(seed)
    x = S.data.astype(np.float32)
    nonneg = bool(x[:200000].min() >= 0)
    if kind == "noise":
        fi = _frame_idx(S)
        u = _unit(S, fi)[fi][:, None]
        x = x + rng.standard_normal(x.shape).astype(np.float32) * level * u
    elif kind == "gain":
        x = x * level
    elif kind == "roll":
        x = np.roll(x, int(level), axis=1)
    elif kind == "chdrop":
        k = int(level)
        if k > 0:
            fi = _frame_idx(S)
            mins = np.minimum.reduceat(x, S.offsets[:-1], axis=0)             # (n, 8) per-sample minimum
            drop = np.zeros((len(S), 8), bool)
            for i in range(len(S)):
                drop[i, rng.choice(8, min(k, 8), replace=False)] = True
            m = drop[fi]
            x = np.where(m, mins[fi], x)
    else:
        raise ValueError(kind)
    if nonneg:
        x = np.maximum(x, 0)
    return _copy(S, x.astype(np.float16))


def _summ(S, probs):
    y = S.y
    m = metrics.score(y, probs)
    r = metrics.rest_false_trigger(y, probs, REST_INDEX)
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "rest_false_trigger": r["rest_false_trigger"], "n": m["n"]}


def suite(predict_samples, S: SampleSet, max_samples: int = 4000, seed: int = 0, kinds=("noise", "chdrop", "gain", "roll"),
          levels: dict | None = None, log=print) -> dict:
    """Run the perturbation curves on (a stratified cap of) one test set."""
    levels = levels or {}
    idx = stratified_cap(S.meta.assign(primary_label=S.meta["primary_label"]), np.arange(len(S)), max_samples, seed)
    sub = S.take(idx) if len(idx) < len(S) else S
    out = {"n_samples": len(sub), "clean": _summ(sub, predict_samples(sub))}
    grid = {"noise": NOISE, "chdrop": CHDROP, "gain": GAIN, "roll": ROLL}
    for k in kinds:
        out[k] = {}
        for lv in levels.get(k, grid[k]):
            try:
                out[k][str(lv)] = _summ(sub, predict_samples(perturb(sub, k, lv, seed)))
            except Exception as e:  # robustness must never kill a run
                out[k][str(lv)] = {"error": f"{type(e).__name__}: {e}"}
        log(f"  robustness {k}: " + ", ".join(f"{lv}: {v.get('accuracy', float('nan')) * 100:.1f}%" for lv, v in out[k].items()
                                               if 'accuracy' in v))
    return out


def invalid_probe(predict_samples, S_invalid: SampleSet, log=print) -> dict:
    """Corrupted samples: report that prediction worked, the mean top probability (confidence) and the REST share."""
    try:
        p = predict_samples(S_invalid)
    except Exception as e:
        return {"crashed": True, "error": f"{type(e).__name__}: {e}"}
    top = p.max(1)
    return {"crashed": False, "n": len(S_invalid), "mean_confidence": float(top.mean()), "share_confident_gt_0.9": float((top > 0.9).mean()),
            "predicted_rest_share": float((p.argmax(1) == REST_INDEX).mean())}


def calibration_curve(bundle, predict_samples, test_name: str, ks=(0, 1, 2, 5, 10, 20, None), draws: int = 3, log=print) -> dict:
    """How many original clips of the NEW person are needed to fit the affine calibration.  The model was trained on affine
    calibrated training people; the test set is re-processed with levels fitted from k random original clips of each test
    person (k=0: not calibrated at all; None: all clips).  Labels are never used for the calibration."""
    from . import calibration as calib
    from . import data as D
    if bundle.ctx.get("calibration") != "affine":
        return {"skipped": "calibration curve needs calibration=affine in the run spec"}
    ctx = bundle.ctx
    orig = D._originals_by_person(ctx["root"], ctx["meta"], ctx["cache_dir"])
    raw = ctx["raw_tests"][test_name]
    out = {}
    for k in ks:
        res = []
        for d in range(draws if k not in (None, 0) else 1):
            lv = None if k == 0 else calib.fit_person_levels(orig, k, seed=d)
            S = D.process_set(raw, ctx["steps"], lv, ctx["person_norm"], None)
            res.append(_summ(S, predict_samples(S)))
        key = "all" if k is None else str(k)
        out[key] = {"accuracy": float(np.mean([r["accuracy"] for r in res])), "accuracy_std": float(np.std([r["accuracy"] for r in res])),
                    "macro_f1": float(np.mean([r["macro_f1"] for r in res])), "draws": len(res)}
        log(f"  calibration clips {key}: acc {out[key]['accuracy'] * 100:.1f}%")
    return out
