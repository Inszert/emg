"""Measure how diverse the generated data really is (so quantity is not mistaken for variety).

    python scripts/analyze_diversity.py [--workdir <dir>] [--n 20000]

For a random subset of valid generated samples: nearest-neighbour distance in a shape signature space (12 frames x 8
channels in log counts) to every OTHER generated sample, compared with the same statistic among the original clips;
the distance of single-source variants to their source; and how many variants each source ended up with.
Writes reports/diversity.json and visualizations/diversity.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from shardio import read_shard, sample_of  # noqa: E402
import augment_lib as AL  # noqa: E402


def sig(x):
    y = AL.tn(np.nan_to_num(x.astype(np.float32)), 12)
    return np.log1p(np.clip(y, 0, 5000)).ravel()


def nn_dist(A, B=None, chunk=500):
    """distance of every row of A to its nearest OTHER row (of B, or of A itself)"""
    same = B is None
    B = A if same else B
    bn = (B ** 2).sum(1)
    out = np.empty(len(A), np.float32)
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]
        d = (a ** 2).sum(1)[:, None] + bn[None, :] - 2 * a @ B.T
        if same:
            d[np.arange(len(a)), np.arange(s, s + len(a))] = np.inf
        out[s:s + chunk] = np.sqrt(np.maximum(d.min(1), 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=ROOT)
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    W = a.workdir
    rng = np.random.default_rng(11)
    files = sorted(glob.glob(os.path.join(W, "metadata", "shards", "*.parquet")))
    metas = []
    for f in files:
        m = pd.read_parquet(f, columns=["sample_id", "category", "validity", "label_type", "source_ids", "row", "shard",
                                        "dist_to_source", "primary_label"])
        metas.append(m)
    meta = pd.concat(metas, ignore_index=True)
    valid = meta[meta.validity == "valid"]
    sel = valid.iloc[np.sort(rng.choice(len(valid), min(a.n, len(valid)), replace=False))]
    cache, S = {}, []
    for r in sel.itertuples():
        if r.shard not in cache:
            cache = {r.shard: read_shard(os.path.join(W, r.shard))}
        S.append(sig(sample_of(cache[r.shard], r.row)))
    S = np.array(S, np.float32)
    src = read_shard(os.path.join(ROOT, "dataset", "original", "shard_00000.npz"))
    O = np.array([sig(sample_of(src, i)) for i in range(len(src["lengths"]))], np.float32)
    d_gen = nn_dist(S)
    d_orig = nn_dist(O)
    d_gen_to_orig = nn_dist(S, O)
    res = {
        "n_subset": int(len(S)),
        "nn_distance_generated_to_other_generated": {k: round(float(v), 3) for k, v in zip(
            ["p1", "p5", "p25", "median", "p75"], np.percentile(d_gen, [1, 5, 25, 50, 75]))},
        "nn_distance_original_to_other_original": {k: round(float(v), 3) for k, v in zip(
            ["p1", "p5", "p25", "median", "p75"], np.percentile(d_orig, [1, 5, 25, 50, 75]))},
        "nn_distance_generated_to_nearest_original": {k: round(float(v), 3) for k, v in zip(
            ["p1", "p5", "p25", "median", "p75"], np.percentile(d_gen_to_orig, [1, 5, 25, 50, 75]))},
        "fraction_generated_with_other_generated_within": {str(t): round(float((d_gen < t).mean()), 4) for t in (0.3, 0.6, 1.0)},
    }
    ds = valid[valid.dist_to_source >= 0].groupby("category").dist_to_source.describe(percentiles=[.05, .5, .95])
    res["relative_distance_to_source_by_category"] = {c: {k: round(float(r[k]), 3) for k in ("5%", "50%", "95%")} for c, r in ds.iterrows()}
    # variants per source
    cnt = {}
    for s in meta.source_ids.values:
        ids = json.loads(s)
        if len(ids) == 1:
            cnt[ids[0]] = cnt.get(ids[0], 0) + 1
    v = np.array(list(cnt.values()))
    res["single_source_variants_per_source"] = {"sources": int(len(v)), "min": int(v.min()), "median": float(np.median(v)), "max": int(v.max())}
    res["source_usage_all_samples"] = None
    json.dump(res, open(os.path.join(W, "reports", "diversity.json"), "w", encoding="utf-8"), indent=1)
    os.makedirs(os.path.join(W, "visualizations"), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    bins = np.linspace(0, max(np.percentile(d_gen, 99), np.percentile(d_orig, 99)), 50)
    ax[0].hist(d_orig, bins, alpha=.6, density=True, label="original -> other original")
    ax[0].hist(d_gen, bins, alpha=.6, density=True, label="generated -> other generated")
    ax[0].hist(d_gen_to_orig, bins, alpha=.5, density=True, label="generated -> nearest original")
    ax[0].set_title("nearest-neighbour distance (shape signature)", fontsize=9)
    ax[0].legend(fontsize=7)
    ds2 = valid[valid.dist_to_source >= 0]
    ds2.boxplot(column="dist_to_source", by="category", ax=ax[1], rot=90, fontsize=6)
    ax[1].set_title("relative distance of a variant to its source", fontsize=9)
    plt.suptitle("")
    fig.tight_layout()
    fig.savefig(os.path.join(W, "visualizations", "diversity.png"), dpi=110)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
