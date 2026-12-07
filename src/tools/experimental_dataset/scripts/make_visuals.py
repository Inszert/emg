"""Figures: original vs augmented examples per category (heatmaps channel x time) and dataset overview plots.

    python scripts/make_visuals.py [--workdir <dir>] [--per-cat 2]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=ROOT)
    ap.add_argument("--per-cat", type=int, default=2)
    a = ap.parse_args()
    W = a.workdir
    out = os.path.join(W, "visualizations")
    os.makedirs(out, exist_ok=True)
    src = read_shard(os.path.join(ROOT, "dataset", "original", "shard_00000.npz"))
    smeta = pd.read_parquet(os.path.join(ROOT, "metadata", "sources_metadata.parquet"))
    sid = {s: i for i, s in enumerate(smeta.source_id)}
    cats = sorted(os.listdir(os.path.join(W, "dataset")))
    cats = [c for c in cats if c != "original" and glob.glob(os.path.join(W, "dataset", c, "shard_*.npz"))]
    rng = np.random.default_rng(3)
    ncol = 1 + 2
    fig, axs = plt.subplots(len(cats) * a.per_cat, ncol, figsize=(13, 1.9 * len(cats) * a.per_cat),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.4]))
    r = 0
    for cat in cats:
        shf = sorted(glob.glob(os.path.join(W, "dataset", cat, "shard_*.npz")))[0]
        sh = read_shard(shf)
        meta = pd.read_parquet(os.path.join(W, "metadata", "shards", os.path.basename(shf).replace("shard_", cat + "_").replace(".npz", ".parquet")))
        for k in rng.choice(len(meta), size=min(a.per_cat, len(meta)), replace=False):
            row = meta.iloc[int(k)]
            x = sample_of(sh, int(row.row)).astype(float)
            srcs = json.loads(row.source_ids)
            xs = sample_of(src, sid[srcs[0]]).astype(float)
            ops = [t["op"] for t in json.loads(row.transforms)]
            vmax = max(np.nanpercentile(xs, 99), np.nanpercentile(np.nan_to_num(x), 99), 50)
            for j, (d, ttl) in enumerate([(xs, f"source {srcs[0]} [{smeta.label[sid[srcs[0]]]}]"),
                                          (x, f"{row.sample_id} -> {row.primary_label} ({row.label_type})")]):
                ax = axs[r, j]
                ax.imshow(np.nan_to_num(d, nan=-vmax / 4).T, aspect="auto", cmap="magma", vmin=-vmax / 4, vmax=vmax,
                          interpolation="nearest")
                ax.set_title(ttl, fontsize=6.5, pad=2)
                ax.set_yticks([])
                ax.tick_params(labelsize=5)
            axs[r, 2].axis("off")
            axs[r, 2].text(0, 0.9, f"{cat}\n" + " + ".join(ops)[:120] + f"\nweights {row.label_weights}\nvalidity {row.validity}, realism {row.realism}",
                           fontsize=6.5, va="top")
            r += 1
    fig.suptitle("source clip (left) vs generated sample (middle): heatmap = 8 channels x time (50 Hz)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(os.path.join(out, "examples_by_category.png"), dpi=110)
    plt.close(fig)

    # overview
    meta = pd.concat([pd.read_parquet(f) for f in glob.glob(os.path.join(W, "metadata", "shards", "*.parquet"))])
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    meta.category.value_counts().sort_values().plot.barh(ax=ax[0, 0], title="samples per category", fontsize=7)
    meta.primary_label.value_counts().plot.bar(ax=ax[0, 1], title="primary label", fontsize=7)
    meta.length.plot.hist(ax=ax[1, 0], bins=60, title="length (frames @ 50 Hz)")
    meta.n_transforms.value_counts().sort_index().plot.bar(ax=ax[1, 1], title="transformations per sample")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "overview.png"), dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
