"""Print the statistics of the package and optionally save example plots.

    python scripts/inspect_dataset.py [--root <dir>] [--plot out.png]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--plot", default="")
    a = ap.parse_args()
    R = os.path.abspath(a.root)
    st = json.load(open(os.path.join(R, "metadata", "dataset_statistics.json"), encoding="utf-8"))
    print("samples:", st["total_samples"], "| classes:", st["classes"])
    for k in ("per_category", "per_split", "per_split_person_holdout", "per_primary_label", "per_validity", "per_realism",
              "per_label_type"):
        print(f"{k}:", st[k])
    print("frames per sample (min / median / max):", st["length_frames"])
    print("sampling rate:", st["fs_hz"], "Hz,", st["n_channels"], "channels")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from importlib import util
        spec = util.spec_from_file_location("dataset_loader", os.path.join(R, "loader", "dataset_loader.py"))
        mod = util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ds = mod.EMGDataset(R, split="train", validity=("valid",))
        fig, ax = plt.subplots(2, 4, figsize=(14, 5))
        rng = np.random.default_rng(0)
        for k, i in enumerate(rng.choice(len(ds), 8, replace=False)):
            x, y, m = ds[int(i)]
            ax.flat[k].imshow(x.T, aspect="auto", cmap="magma")
            ax.flat[k].set_title(f"{m['category']} {m['primary_label']}", fontsize=8)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=100)
        print("saved", a.plot)


if __name__ == "__main__":
    main()
