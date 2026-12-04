"""
Is the armband worn the way the models were trained? (Qt-free, torch-free.)

The eight pods form a ring, so putting the band on the other way round -- on the
other arm, upside down, turned half a circle -- does not change the signal, it
PERMUTES the channels. A model cannot know: WAVE_RIGHT then lights the pods that
WAVE_LEFT lit while recording, and the answer is a confident, systematic wrong
gesture. Calibration cannot fix it (it rescales channels, it does not move them).
That is exactly what happened on 2026-12-04: three sweeps in a row matched the
training recordings at 0.54-0.59 as worn, and at 0.93-0.95 once the channel order
was reversed and rolled by 7.

So a calibration sweep checks it. Each gesture of the sweep gives one per-channel
level vector (`levels`); the training recordings give the same thing per gesture
(`reference_profiles`). `check_orientation` compares them as worn and under every
rotation and mirror of the ring (16 candidates, identity included) and says which
fits. It is advice -- it never changes a signal and never blocks a save.

Profiles are the p95 per channel of the labelled span, in device counts (the same
percentile a sweep uses), from the wearer's OWN recordings, or from everybody's
when the wearer has too few; cached in `<root>/<person>/band_profile.json` and
rebuilt when the dataset changes.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np

from emg_app import config as cfg

#  As worn, the sweep must match the training profile at least this well to be
#  called fine, and a rotated/mirrored fit must beat it by MARGIN to be believed.
OK_SCORE = 0.80
MARGIN = 0.15
MIN_GESTURES = 3
CACHE_NAME = "band_profile.json"


def _cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / n) if n > 0 else 0.0


def transform(levels, reverse: bool, shift: int) -> np.ndarray:
    """The channel order a band worn differently would report: mirror, then roll."""
    v = np.asarray(levels, dtype=np.float64).ravel()
    return np.roll(v[::-1] if reverse else v, int(shift))


def describe_transform(reverse: bool, shift: int) -> str:
    if reverse:
        return ("MIRRORED (like worn on the other arm, or turned the other way "
                "round on the same one)")
    return f"ROTATED by {shift} pod(s) around the arm" if shift else "as trained"


# ------------------------------------------------------------------------------
#  reference profiles
# ------------------------------------------------------------------------------

def _profile_from_recordings(recs, percentile: float) -> Dict[str, list]:
    out: Dict[str, list] = {}
    labels = sorted({r.label for r in recs if r.label != "REST"})
    for g in labels:
        spans = []
        for r in recs:
            if r.label != g:
                continue
            a, b = int(r.label_start_index), int(r.label_end_index)
            if b - a >= 8:
                spans.append(np.asarray(r.emg[a:b], dtype=np.float64))
        if spans:
            out[g] = np.percentile(np.concatenate(spans), percentile,
                                   axis=0).tolist()
    return out


def reference_profiles(root: str, person: str = None,
                       refresh: bool = False) -> Dict[str, list]:
    """{gesture: [p95 per channel]} the sweep is compared with. {} if no data."""
    from emg_app.dataset import dataset_fingerprint, load_dataset
    percentile = float(getattr(cfg, "CALIBRATION_EFFORT_PERCENTILE", 95.0))
    try:
        digest = str(dataset_fingerprint(root).get("uid_digest") or "")
    except Exception:
        digest = ""
    cache = os.path.join(root, person, CACHE_NAME) if person else None
    if cache and not refresh and digest and os.path.exists(cache):
        try:
            with open(cache, encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("digest") == digest and data.get("profiles"):
                return data["profiles"]
        except (OSError, ValueError):
            pass
    prof: Dict[str, list] = {}
    try:
        if person:
            own = load_dataset(root, persons=[person], stage="prefer_trimmed")
            prof = _profile_from_recordings(own, percentile)
        # gestures the wearer has not recorded fall back to everybody's
        if len(prof) < MIN_GESTURES:
            allrecs = load_dataset(root, stage="prefer_trimmed")
            for g, v in _profile_from_recordings(allrecs, percentile).items():
                prof.setdefault(g, v)
    except Exception:
        return {}
    if cache and prof and digest and os.path.isdir(os.path.dirname(cache)):
        try:
            tmp = cache + ".partial"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"digest": digest, "profiles": prof}, fh)
            os.replace(tmp, cache)
        except OSError:
            pass
    return prof


# ------------------------------------------------------------------------------
#  the check
# ------------------------------------------------------------------------------

def check_orientation(levels_by_gesture: Dict[str, object],
                      profiles: Dict[str, list]) -> dict:
    """
    Compare a sweep with the training profiles.

    Returns {"status": "ok" | "wrong" | "unclear" | "unknown", "score": as worn,
    "best": (score, reverse, shift), "message": str}. "unknown" = too few
    gestures to say, which is not an alarm.
    """
    use = [g for g, v in levels_by_gesture.items()
           if g != "REST" and v is not None and g in profiles
           and len(np.ravel(v)) == len(profiles[g])]
    if len(use) < MIN_GESTURES:
        return {"status": "unknown", "score": None, "best": None, "gestures": use,
                "message": f"band check needs {MIN_GESTURES} gestures "
                           f"(have {len(use)})"}
    cands = []
    for reverse in (False, True):
        for shift in range(len(np.ravel(profiles[use[0]]))):
            s = float(np.mean([_cos(transform(levels_by_gesture[g], reverse, shift),
                                    profiles[g]) for g in use]))
            cands.append((s, reverse, shift))
    worn = next(c[0] for c in cands if not c[1] and c[2] == 0)
    best = max(c for c in cands if c[1] or c[2])
    out = {"score": worn, "best": best, "gestures": use}
    if worn >= OK_SCORE:
        out.update(status="ok", message=f"band orientation matches the training "
                                        f"data ({worn:.2f})")
    elif best[0] >= OK_SCORE and best[0] - worn >= MARGIN:
        out.update(status="wrong", message=(
            f"BAND WORN DIFFERENTLY THAN WHEN THE DATA WAS RECORDED: the signal "
            f"matches the training gestures at only {worn:.2f} as worn, but "
            f"{best[0]:.2f} when read as {describe_transform(best[1], best[2])}. "
            f"Take the band off and put it on the same arm, the same way round "
            f"as for the recordings, then calibrate again -- otherwise left/right "
            f"(and others) will be swapped."))
    else:
        out.update(status="unclear", message=(
            f"the sweep matches the training gestures only {worn:.2f} (want "
            f">= {OK_SCORE:.2f}) and no rotation explains it -- check the band's "
            f"position on the arm, or that every gesture was held as when "
            f"recording"))
    return out
