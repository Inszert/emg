"""Turn a split of the package into plain NumPy arrays for whatever trainer you use on the new computer.
This script does NOT train anything.

    python scripts/prepare_training.py --split train --out train_arrays.npz [--scheme default|person_holdout]
        [--categories original conservative noise_heavy] [--max-len 150] [--limit 200000] [--labels hard|soft]
        [--validity valid ambiguous] [--include-unsupervised]

Writes X (N, max_len, 8) float32 (zero padded / cropped), mask (N, max_len), lengths (N,), y (N,) or (N, n_classes),
sample_ids, classes.  Missing values are filled with 0 and recorded in the mask-independent `had_missing` array.
"""
from __future__ import annotations

import argparse
import os
import sys
from importlib import util

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = util.spec_from_file_location("dataset_loader", os.path.join(ROOT, "loader", "dataset_loader.py"))
loader = util.module_from_spec(spec)
spec.loader.exec_module(loader)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--split", default="train", choices=["train", "validation", "test", "all"])
    ap.add_argument("--scheme", default="default", choices=["default", "person_holdout"])
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--validity", nargs="*", default=["valid"])
    ap.add_argument("--include-unsupervised", action="store_true")
    ap.add_argument("--max-len", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--labels", default="hard", choices=["hard", "soft"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = loader.EMGDataset(a.root, split=a.split, scheme=a.scheme, categories=a.categories,
                           validity=a.validity or None, supervised_only=not a.include_unsupervised,
                           label_mode=a.labels, fill_missing=None)
    n = len(ds)
    idx = np.arange(n)
    if a.limit and a.limit < n:
        idx = np.sort(np.random.default_rng(a.seed).choice(n, a.limit, replace=False))
    X = np.zeros((len(idx), a.max_len, 8), np.float32)
    M = np.zeros((len(idx), a.max_len), np.uint8)
    Ls = np.zeros(len(idx), np.int32)
    had = np.zeros(len(idx), bool)
    ys, ids = [], []
    for j, i in enumerate(idx):
        x, y, m = ds[int(i)]
        had[j] = bool(np.isnan(x).any())
        x = np.nan_to_num(x, nan=0.0)
        k = min(len(x), a.max_len)
        X[j, :k] = x[:k]
        M[j, :k] = 1
        Ls[j] = k
        ys.append(y)
        ids.append(m["sample_id"])
        if j % 50000 == 0:
            print(j, "/", len(idx), flush=True)
    np.savez_compressed(a.out, X=X, mask=M, lengths=Ls, y=np.array(ys), sample_ids=np.array(ids),
                        had_missing=had, classes=np.array(ds.classes))
    print("wrote", a.out, X.shape)


if __name__ == "__main__":
    main()
