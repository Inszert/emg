"""Re-validate every sample of the package (slower than verify_integrity.py, which checks files and splits).

    python scripts/validate_dataset.py [--root <dir>] [--limit-shards N]

Per sample: finite values (NaN only where the metadata says has_missing), value range, length bounds, gesture span inside
the sample, label weights sum to 1.  Invalid / partial samples are counted separately because they are intentionally
corrupted.  Prints a table and writes validation_report.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--limit-shards", type=int, default=0)
    a = ap.parse_args()
    R = os.path.abspath(a.root)
    meta = pd.read_parquet(os.path.join(R, "metadata", "samples_metadata.parquet"),
                           columns=["sample_id", "category", "validity", "has_missing", "shard", "row", "length",
                                    "active_start", "active_end"])
    problems, counts = Counter(), Counter()
    shards = sorted(meta["shard"].unique())
    if a.limit_shards:
        shards = shards[:a.limit_shards]
    for s in shards:
        z = np.load(os.path.join(R, s), allow_pickle=False)
        L, d, ls = z["lengths"], z["data"], z["label_soft"].astype(np.float32)
        off = np.concatenate([[0], np.cumsum(L)])
        sub = meta[meta["shard"] == s]
        for r in sub.itertuples():
            x = d[off[r.row]:off[r.row + 1]].astype(np.float32)
            counts[r.category] += 1
            intended_bad = r.validity == "invalid"
            if np.isinf(x).any() and not intended_bad:
                problems["infinite_in_" + r.category] += 1
            if np.isnan(x).any() != bool(r.has_missing):
                problems["has_missing_flag_wrong"] += 1
            if np.isnan(x).any() and r.category not in ("partial_gestures", "invalid_samples") and r.has_missing is False:
                problems["unexpected_nan"] += 1
            fin = x[np.isfinite(x)]
            if not intended_bad and len(fin) and (fin.min() < -1e-3 or fin.max() > 2047.5):
                problems["out_of_range_" + r.category] += 1
            if not (20 <= len(x) <= 600):
                problems["length_out_of_bounds"] += 1
            if not (0 <= r.active_start < r.active_end <= len(x)):
                problems["bad_gesture_span"] += 1
            if abs(float(ls[r.row].sum()) - 1.0) > 3e-3:
                problems["label_weights_not_1"] += 1
    ok = not problems
    print(f"validated {sum(counts.values())} samples in {len(shards)} shards")
    print("by category:", dict(counts))
    print("problems:", dict(problems) if problems else "none")
    print("RESULT:", "PASS" if ok else "FAIL")
    json.dump({"ok": ok, "problems": dict(problems), "samples": int(sum(counts.values()))},
              open(os.path.join(R, "validation_report.json"), "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
