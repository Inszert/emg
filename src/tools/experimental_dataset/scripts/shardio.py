"""Shard file format shared by the generator and the portable loader.

One shard = one .npz with
    ids         (n,)        str      sample ids
    lengths     (n,)        int32    frames per sample (samples have different lengths)
    data        (sum(lengths), 8) float16   the samples one after another (NaN = missing value)
    label_soft  (n, n_classes) float16     label weights (one-hot for ordinary samples)
    active      (n, 2)      int32    [start, end) frames of the gesture inside the sample
and a metadata table (parquet) with the same row order.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np


def write_shard(path, ids, xs, lsoft, active, dtype="float16"):
    lengths = np.array([len(x) for x in xs], dtype=np.int32)
    data = np.concatenate(xs, axis=0).astype(dtype) if len(xs) else np.zeros((0, 8), dtype)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, ids=np.array(ids), lengths=lengths, data=data,
                        label_soft=np.asarray(lsoft, dtype="float16"),
                        active=np.asarray(active, dtype=np.int32).reshape(-1, 2))
    os.replace(tmp, path)


def read_shard(path):
    z = np.load(path, allow_pickle=False)
    lengths = z["lengths"]
    off = np.concatenate([[0], np.cumsum(lengths)])
    return dict(ids=z["ids"], lengths=lengths, offsets=off, data=z["data"],
                label_soft=z["label_soft"], active=z["active"])


def sample_of(shard, i):
    a, b = shard["offsets"][i], shard["offsets"][i + 1]
    return shard["data"][a:b]


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()
