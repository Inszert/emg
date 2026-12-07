"""Per-person calibration as an experiment FACTOR: OFF / affine / v3 (hook).

affine: per person, 600 * (x - rest) / (ref - rest), floored at 0, with rest = 10th percentile and ref = 95th percentile of
that person's ORIGINAL clips pooled over frames, per channel (labels unused).  Generated samples are calibrated with the
person of their source.  NOTE: the held-out person's own unlabelled clips set their calibration (as in the project), so a
calibrated score answers "a new wearer who calibrates first", not zero-shot.

v3 ("patterns, not levels") lives in the project repository and is not finished.  Hook: pass `--calibration-v3-module
path/to/module.py` (or env EMG_V3_MODULE).  The module must define

    fit(originals: dict[str, list[np.ndarray(T, 8)]]) -> object      # person -> list of original clips (labels not given)
    obj.transform(x: np.ndarray(T, 8), person: str) -> np.ndarray(T', 8)

Without it, runs with calibration=v3 are SKIPPED with a clear message.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np

TARGET = 600.0


class CalibrationUnavailable(Exception):
    pass


def fit_person_levels(originals: dict, n_clips: int | None = None, seed: int = 0, ref_pct: float = 95.0, rest_pct: float = 10.0):
    """originals: person -> list of (T, 8) arrays.  n_clips limits how many clips per person are used (calibration-data
    curve; clips drawn with a fixed seed).  Returns person -> {'rest': (8,), 'ref': (8,), 'n_clips': k}."""
    out = {}
    for p, clips in originals.items():
        clips = list(clips)
        if n_clips is not None and n_clips < len(clips):
            idx = np.random.default_rng(seed).permutation(len(clips))[: max(0, n_clips)]
            clips = [clips[i] for i in sorted(idx)]
        if not clips:
            continue
        a = np.concatenate([np.asarray(c, np.float32) for c in clips], 0)
        a = a[~np.isnan(a).any(1)]
        out[p] = {"rest": np.percentile(a, rest_pct, axis=0), "ref": np.percentile(a, ref_pct, axis=0), "n_clips": len(clips)}
    return out


def apply_affine(x: np.ndarray, lv: dict) -> np.ndarray:
    span = np.maximum(lv["ref"] - lv["rest"], 1.0)
    return np.maximum(TARGET * (x - lv["rest"]) / span, 0.0).astype(np.float32)


def load_v3(path: str | None):
    path = path or os.environ.get("EMG_V3_MODULE")
    if not path:
        raise CalibrationUnavailable(
            "calibration=v3 SKIPPED: the V3 code lives in the project repository and is not part of this package. "
            "Provide it with --calibration-v3-module <file.py> (fit(originals)->obj, obj.transform(x, person)) "
            "or set EMG_V3_MODULE. OFF and affine runs are unaffected.")
    if not os.path.exists(path):
        raise CalibrationUnavailable(f"calibration=v3 SKIPPED: module file not found: {path}")
    spec = importlib.util.spec_from_file_location("emg_v3_user_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "fit"):
        raise CalibrationUnavailable(f"calibration=v3 SKIPPED: {path} has no fit(originals) function")
    return mod
