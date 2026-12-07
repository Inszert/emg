"""Metrics: accuracy, macro-F1 (over classes present in the truth), per-class P/R/F1, confusion matrix, soft CE."""
from __future__ import annotations

import numpy as np

from . import CLASSES, N_CLASSES


def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int = N_CLASSES) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return cm


def from_confusion(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    sup = cm.sum(1).astype(float)
    pred = cm.sum(0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred > 0, tp / pred, 0.0)
        rec = np.where(sup > 0, tp / sup, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    present = sup > 0
    n = cm.sum()
    return {
        "n": int(n),
        "accuracy": float(tp.sum() / n) if n else float("nan"),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion": cm.tolist(),
    }


def score(y_true, probs, soft_labels=None) -> dict:
    """y_true: class indices (n,), probs: (n, K).  Adds soft cross-entropy when soft labels are given."""
    y_true = np.asarray(y_true, int)
    probs = np.asarray(probs, np.float64)
    out = from_confusion(confusion(y_true, probs.argmax(1)))
    if soft_labels is not None and len(y_true):
        w = np.asarray(soft_labels, np.float64)
        out["soft_ce"] = float(-(w * np.log(np.clip(probs, 1e-7, 1))).sum(1).mean())
    return out


def rest_false_trigger(y_true, probs, rest_index: int) -> dict:
    """Share of true-REST samples that come out as another gesture (the costly error for a robot) and the reverse miss rate."""
    y_true = np.asarray(y_true, int)
    pred = np.asarray(probs).argmax(1)
    r = y_true == rest_index
    out = {"n_rest": int(r.sum())}
    out["rest_false_trigger"] = float((pred[r] != rest_index).mean()) if r.any() else float("nan")
    g = ~r
    out["gesture_called_rest"] = float((pred[g] == rest_index).mean()) if g.any() else float("nan")
    return out


def brief(m: dict) -> str:
    if not m or "accuracy" not in m:
        return "n/a"
    return f"acc {m['accuracy'] * 100:5.1f}%  F1 {m['macro_f1'] * 100:5.1f}%  (n={m['n']})"
