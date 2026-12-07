"""A tiny synthetic dataset package in the real format (for tests and for `--root` smoke runs; NOT real data).

    python -m experiments.tests.fakedata  <target_dir>

Structure mirrors the real package: 5 persons (P1..P3 train, P4 validation, P5 test under person_holdout), 8 classes (UP/DOWN
only from P1), groups = recording takes, categories original / conservative / noise_heavy / hard_negatives / hybrid_gestures
(soft labels) / invalid_samples (excluded), default split by group, 50 Hz envelope-like signals in counts.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

CLASSES = ["DOWN", "FIST", "OPEN", "REST", "THUMB_UP", "UP", "WAVE_LEFT", "WAVE_RIGHT"]
PERSONS = ["P1", "P2", "P3", "P4", "P5"]


def _clip(rng, label, gain, profile, n):
    t = np.arange(n)
    a0, a1 = 10, n - 10
    env = np.zeros(n)
    env[a0:a1] = np.sin(np.linspace(0, np.pi, a1 - a0)) ** 0.5
    base = 20 + rng.normal(0, 2, (n, 8))
    amp = 0 if label == "REST" else 1
    x = base + amp * gain * 400 * env[:, None] * profile[None, :] * (1 + 0.1 * rng.standard_normal((n, 8)))
    return np.clip(x, 0, 2047).astype(np.float32), (a0, a1)


def make_fake_package(root, clips_per_group=2, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, "metadata"), exist_ok=True)
    os.makedirs(os.path.join(root, "configs"), exist_ok=True)
    json.dump({"classes": CLASSES, "class_index": {c: i for i, c in enumerate(CLASSES)}}, open(os.path.join(root, "metadata", "classes.json"), "w"))
    profiles = {c: rng.uniform(0.1, 1.0, 8) for c in CLASSES}
    gains = {p: rng.uniform(0.7, 1.4) for p in PERSONS}
    rows, clips = [], []
    sid = 0
    for p in PERSONS:
        for ci, c in enumerate(CLASSES):
            if c in ("UP", "DOWN") and p != "P1":
                continue
            for g in range(4):
                grp = f"{p}/session_01/{c[:3].lower()}{g}"
                for k in range(clips_per_group):
                    n = int(rng.integers(60, 160))
                    x, act = _clip(rng, c, gains[p], profiles[c], n)
                    split = ["train", "train", "validation", "test"][g]
                    ph = "validation" if p == "P4" else "test" if p == "P5" else "train"
                    y = np.zeros(8, np.float32)
                    y[ci] = 1
                    clips.append(dict(sid=f"src_{sid:05d}", x=x, y=y, act=act, person=p, label=c, group=grp, split=split, ph=ph))
                    sid += 1
    cats = {"original": []}
    for cl in clips:
        cats["original"].append(dict(x=cl["x"], y=cl["y"], act=cl["act"], person=cl["person"], label=cl["label"], groups=[cl["group"]],
                                     split=cl["split"], ph=cl["ph"], validity="valid", sup=True, cat="original"))
    # generated variants inherit person, group and split of their source
    for cl in clips:
        for v in range(2):
            x = cl["x"] * rng.uniform(0.8, 1.25) + rng.normal(0, 3, cl["x"].shape)
            cats.setdefault("conservative", []).append(dict(x=np.clip(x, 0, 2047).astype(np.float32), y=cl["y"], act=cl["act"], person=cl["person"],
                                                            label=cl["label"], groups=[cl["group"]], split=cl["split"], ph=cl["ph"], validity="valid",
                                                            sup=True, cat="conservative"))
        x = cl["x"] + np.abs(rng.normal(0, 25, cl["x"].shape)) + 30 * np.sin(np.linspace(0, 6, len(cl["x"])))[:, None]
        cats.setdefault("noise_heavy", []).append(dict(x=np.clip(x, 0, 2047).astype(np.float32), y=cl["y"], act=cl["act"], person=cl["person"],
                                                      label=cl["label"], groups=[cl["group"]], split=cl["split"], ph=cl["ph"], validity="valid",
                                                      sup=True, cat="noise_heavy"))
    by = {}
    for cl in clips:
        by.setdefault((cl["person"], cl["split"], cl["ph"]), []).append(cl)
    for (p, sp, ph), lst in by.items():
        for i in range(0, len(lst) - 1, 3):
            a, b = lst[i], lst[i + 1]
            n = min(len(a["x"]), len(b["x"]))
            h = n // 2
            x = np.concatenate([a["x"][:h], b["x"][:n - h]], 0)
            y = (a["y"] + b["y"]) / 2
            cats.setdefault("hybrid_gestures", []).append(dict(x=x, y=y, act=(5, len(x) - 5), person=p, label=CLASSES[int(y.argmax())],
                                                              groups=sorted({a["group"], b["group"]}), split=sp, ph=ph, validity="valid", sup=True,
                                                              cat="hybrid_gestures"))
    for cl in clips[::5]:
        y = np.zeros(8, np.float32)
        y[3] = 0.7
        y[int(cl["y"].argmax())] += 0.3
        cats.setdefault("hard_negatives", []).append(dict(x=cl["x"] * 0.3 + 15, y=y, act=cl["act"], person=cl["person"], label="REST",
                                                         groups=[cl["group"]], split=cl["split"], ph=cl["ph"], validity="valid", sup=True,
                                                         cat="hard_negatives"))
    for cl in clips[::9]:
        x = cl["x"].copy()
        x[:, rng.integers(0, 8)] = 0
        x[10:14] = 2047
        cats.setdefault("invalid_samples", []).append(dict(x=x, y=cl["y"], act=cl["act"], person=cl["person"], label=cl["label"],
                                                          groups=[cl["group"]], split="excluded", ph="excluded", validity="invalid", sup=False,
                                                          cat="invalid_samples"))
    meta_rows = []
    n_total = 0
    for cat, lst in cats.items():
        d = os.path.join(root, "dataset", cat)
        os.makedirs(d, exist_ok=True)
        lens = np.array([len(e["x"]) for e in lst], np.int32)
        data = np.concatenate([e["x"] for e in lst], 0).astype(np.float16)
        if cat == "invalid_samples":
            pass
        shard_rel = f"dataset/{cat}/shard_00000.npz"
        np.savez(os.path.join(root, shard_rel), ids=np.array([f"{cat[:3]}_{i}" for i in range(len(lst))]), lengths=lens, data=data,
                 label_soft=np.stack([e["y"] for e in lst]).astype(np.float16), active=np.array([e["act"] for e in lst], np.int32))
        for i, e in enumerate(lst):
            meta_rows.append(dict(sample_id=f"{cat[:3]}_{i}", category=cat, split=e["split"], split_person_holdout=e["ph"], person=e["person"],
                                  source_groups=json.dumps(e["groups"]), primary_label=CLASSES[int(e["y"].argmax())], validity=e["validity"],
                                  use_for_supervised=e["sup"], shard=shard_rel, row=i, active_start=int(e["act"][0]), active_end=int(e["act"][1]),
                                  length=int(lens[i])))
        n_total += len(lst)
    pd.DataFrame(meta_rows).to_parquet(os.path.join(root, "metadata", "samples_metadata.parquet"))
    return root


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "fake_package"
    make_fake_package(target)
    print("fake package written to", os.path.abspath(target))
