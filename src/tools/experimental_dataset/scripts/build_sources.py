"""Phase 1 + source preparation: inspect the existing project dataset and turn it into the
standard source pool.  The project dataset is only READ, never modified.

    python build_sources.py --project-src "C:\\path\\to\\EMG\\src"

Writes (inside the experimental_dataset folder):
    reports/source_inventory.json     what the original data is and what is possible with it
    dataset/original/shard_00000.npz  the de-duplicated clips on the uniform 50 Hz grid (standard format)
    metadata/sources_metadata.parquet one row per source clip (person, group, split, label window ...)
    configs/classes.json, configs/person_levels.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from shardio import write_shard  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-src", required=True, help="the project's src folder (contains datasets/)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "augmentation_config.yaml"), encoding="utf-8"))
    fs = float(cfg["fs_hz"])
    legacy = set(cfg["sources"]["legacy_labels"])
    excl = set(cfg["sources"].get("exclude_labels") or [])
    dsroot = os.path.join(args.project_src, "datasets")

    files = []
    for f in sorted(glob.glob(os.path.join(dsroot, "*", "*", "*", "*_raw.npz"))):
        gesture_dir = os.path.basename(os.path.dirname(f))
        if gesture_dir.startswith("_"):
            continue
        files.append(f)
    takes = glob.glob(os.path.join(dsroot, "*", "*", "_takes", "*_take.npz"))

    rows, xs, seen, dups, bad = [], [], {}, [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        meta = json.loads(str(z["metadata_json"]))
        label = str(z["label"])
        if label in excl:
            continue
        emg = np.asarray(z["emg"], dtype=np.float64)
        t = np.asarray(z["t_rel"], dtype=np.float64)
        if emg.ndim != 2 or emg.shape[1] != 8 or len(t) < 8 or not np.all(np.isfinite(emg)) \
                or not np.all(np.diff(t) > 0):
            bad.append(os.path.relpath(f, dsroot))
            continue
        h = hashlib.md5(emg.astype(np.int32).tobytes()).hexdigest()
        if h in seen:
            dups.append({"file": os.path.relpath(f, dsroot), "duplicate_of": seen[h]})
            continue
        seen[h] = os.path.relpath(f, dsroot)
        n = int(np.floor((t[-1] - t[0]) * fs)) + 1
        grid = t[0] + np.arange(n) / fs
        x = np.stack([np.interp(grid, t, emg[:, c]) for c in range(8)], axis=1).astype(np.float32)
        ls = int(meta.get("label_start_index", 0) or 0)
        le = int(meta.get("label_end_index", len(t)) or len(t))
        a = int(round((t[min(ls, len(t) - 1)] - t[0]) * fs))
        b = int(round((t[min(max(le, 1), len(t)) - 1] - t[0]) * fs)) + 1
        a, b = max(0, min(a, n - 2)), max(a + 2, min(b, n))
        m2 = meta.get("meta") or {}
        person, sess = str(z["person_id"]), str(z["session_id"])
        parent = str(m2.get("parent_take_uid") or "")
        uid = str(meta.get("uid") or os.path.basename(f))
        group = f"{person}/{sess}/{parent or uid}"
        rows.append(dict(source_id=f"src_{len(rows):05d}", uid=uid, file=os.path.relpath(f, dsroot).replace("\\", "/"),
                         person=person, session=sess, label=label, legacy_label=label in legacy,
                         group=group, parent_take_uid=parent, n_frames=n, duration_s=n / fs,
                         active_start=a, active_end=b, fs_measured=float(meta.get("sample_rate_measured") or 0),
                         created_iso=str(meta.get("created_iso") or "")))
        xs.append(x)

    df = pd.DataFrame(rows)
    classes = sorted(df.label.unique())
    cidx = {c: i for i, c in enumerate(classes)}
    lsoft = np.zeros((len(df), len(classes)), dtype=np.float32)
    for i, l in enumerate(df.label):
        lsoft[i, cidx[l]] = 1.0

    # ---- splits, decided on the SOURCE level: every sample derived from a source stays in its split ----
    sp = cfg["splits"]
    rng = np.random.default_rng(sp["seed"])
    fr = sp["fractions"]
    names = ["train", "validation", "test"]
    groups = df.groupby("group")
    glist = []
    for g, d in groups:
        glist.append((g, Counter(d.label), len(d)))
    order = rng.permutation(len(glist))
    glist = [glist[i] for i in order]
    glist.sort(key=lambda t: -t[2])                       # big groups first, ties stay random
    tot = Counter(df.label)
    target = {s: {l: tot[l] * fr[s] for l in tot} for s in names}
    cur = {s: Counter() for s in names}
    gsplit = {}
    for g, cnt, n in glist:
        best, bs = None, None
        for s in names:
            cost = 0.0
            for l, c in cnt.items():
                new = cur[s][l] + c
                cost += ((new - target[s][l]) ** 2 - (cur[s][l] - target[s][l]) ** 2) / max(target[s][l], 1.0)
            if bs is None or cost < bs:
                best, bs = s, cost
        gsplit[g] = best
        for l, c in cnt.items():
            cur[best][l] += c
    df["split"] = df.group.map(gsplit)
    ph = sp["person_holdout"]
    df["split_person_holdout"] = np.where(df.person.isin(ph["test_persons"]), "test",
                                          np.where(df.person.isin(ph["validation_persons"]), "validation", "train"))

    # ---- per-person levels (rest / reference), only for convenience when someone wants to calibrate ----
    lev = {}
    for p, d in df.groupby("person"):
        allx = np.concatenate([xs[i] for i in d.index], axis=0)
        lev[p] = {"rest_p10": np.percentile(allx, 10, axis=0).round(2).tolist(),
                  "reference_p95": np.percentile(allx, 95, axis=0).round(2).tolist()}

    # ---- write ----
    os.makedirs(os.path.join(ROOT, "dataset", "original"), exist_ok=True)
    ids = df.source_id.tolist()
    write_shard(os.path.join(ROOT, "dataset", "original", "shard_00000.npz"), ids, xs, lsoft,
                df[["active_start", "active_end"]].values)
    df.to_parquet(os.path.join(ROOT, "metadata", "sources_metadata.parquet"), index=False)
    json.dump({"classes": classes, "class_index": cidx,
               "legacy": [c for c in classes if c in legacy],
               "note": "FINGERS_IN_HLAFWAY and POINT are the first names of what was later re-recorded as DOWN and UP "
                       "(Dano only); they are kept, flagged legacy, and may be excluded in the config."},
              open(os.path.join(ROOT, "configs", "classes.json"), "w", encoding="utf-8"), indent=1)
    json.dump(lev, open(os.path.join(ROOT, "configs", "person_levels.json"), "w", encoding="utf-8"), indent=1)

    lens = df.n_frames.values
    inv = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "data_kind": "8-channel Thalmic Myo EMG, on-device filtered/rectified envelope, ~50 Hz, labelled gesture clips",
        "representation": "time series (T, 8) integer counts per clip; no images, landmarks, joints, skeletons, hands "
                          "or trajectories; one armband on one forearm",
        "source_clips_found": len(files), "source_clips_used": len(df), "exact_duplicates_dropped": len(dups),
        "unreadable_or_invalid": bad, "free_takes_found": len(takes),
        "free_takes_used": 0,
        "free_takes_note": "long continuous takes are never training data in this project (safety rule 9); only the "
                           "clips cut from them are used, and clips are grouped by their parent take for the splits",
        "classes": {c: int((df.label == c).sum()) for c in classes},
        "persons": {p: int((df.person == p).sum()) for p in sorted(df.person.unique())},
        "person_x_label": {p: {l: int(c) for l, c in Counter(d.label).items()} for p, d in df.groupby("person")},
        "frames_per_clip": {"min": int(lens.min()), "median": float(np.median(lens)), "max": int(lens.max()),
                            "total": int(lens.sum())},
        "native_rate_hz": {"min": float(df.fs_measured.min()), "median": float(df.fs_measured.median()),
                           "max": float(df.fs_measured.max())},
        "resampled_to_hz": fs,
        "value_range_counts": [float(min(x.min() for x in xs)), float(max(x.max() for x in xs))],
        "missing_values": 0, "temporal_information": True, "variable_length": True,
        "label_window_present": int(((df.active_start > 0) | (df.active_end < df.n_frames)).sum()),
        "groups": int(df.group.nunique()),
        "split_sizes_sources": {s: int((df.split == s).sum()) for s in names},
        "split_person_holdout_sources": {s: int((df.split_person_holdout == s).sum()) for s in names},
        "duplicates": dups,
        "possible": [
            "channel-wise gain / spatial roll / smooth spatial warp / cross-talk (analogues of scaling, rotation, shear, "
            "non-uniform scaling, local perturbation: the 8 pods form a ring around the forearm)",
            "noise: gaussian, uniform, speckle, multi-scale, common-mode, high/low frequency, drift, spikes, mains, quantisation, motion artefacts",
            "temporal: stretch, warp, jitter, speed profiles, frame drop/duplicate, crop, pauses, smoothing, delay, reversal",
            "mixing, splicing, morphing, style transfer between gestures of the same person; counterfactuals; hard negatives",
            "occlusion analogues: missing frames, dead or missing channels, tracking-style gaps",
            "trajectory analogue: the path of the 8-vector through time (spline deformation, bumps, smoothness)"],
        "not_possible": [
            "joint / finger / landmark / skeleton perturbation: not represented in the data",
            "perspective transformation, image flips: not images",
            "left / right hand flip: one band on one arm; the mirror of the channel order is NOT known to be a valid "
            "left-hand gesture, so it is generated only into the 'ambiguous' category",
            "asynchronous multi-hand composition: a single source of signal"],
    }
    json.dump(inv, open(os.path.join(ROOT, "reports", "source_inventory.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: inv[k] for k in ("source_clips_found", "source_clips_used", "exact_duplicates_dropped",
                                          "classes", "persons", "split_sizes_sources",
                                          "split_person_holdout_sources", "groups")}, indent=1))


if __name__ == "__main__":
    main()
