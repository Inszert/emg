"""Verify the portable dataset package.  Prints a PASS/FAIL report, writes verification_report.json, exit code 0/1.

    python scripts/verify_integrity.py [--root <package dir>] [--skip-hash] [--parts]

Checks: every file in SHA256SUMS.txt exists and matches; every shard referenced by the metadata exists and opens;
metadata has all required fields and valid labels / class mapping; sample dimensions agree with the metadata;
split files agree with the metadata; no sample is in two splits; NO SOURCE LEAKAGE: no source clip / recording group
appears in two splits and every hybrid sample's sources are all in its own split.  With --parts the archive parts are
verified against archives/PARTS.json.  No model is involved anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

REQUIRED = ["sample_id", "category", "split", "split_person_holdout", "person", "source_ids", "source_labels",
            "source_groups", "primary_label", "label_weights", "label_type", "validity", "realism",
            "use_for_supervised", "n_transforms", "length", "active_start", "active_end", "shard", "row", "seed",
            "generated_iso"]


def sha256(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(block), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--skip-hash", action="store_true")
    ap.add_argument("--parts", action="store_true", help="also verify archives/PARTS.json")
    a = ap.parse_args()
    R = os.path.abspath(a.root)
    res, t0 = [], time.time()

    def check(name, ok, detail=""):
        res.append({"check": name, "ok": bool(ok), "detail": str(detail)[:400]})
        print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail and not ok else ""))

    # 1. checksums
    sums = os.path.join(R, "SHA256SUMS.txt")
    check("SHA256SUMS.txt present", os.path.exists(sums))
    if os.path.exists(sums) and not a.skip_hash:
        bad, n = [], 0
        for line in open(sums, encoding="utf-8"):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            h, rel = line.split("  ", 1)
            p = os.path.join(R, rel)
            n += 1
            if not os.path.exists(p):
                bad.append("missing " + rel)
            elif sha256(p) != h:
                bad.append("checksum " + rel)
        check(f"checksums of {n} files", not bad, bad[:5])
    # 2. metadata
    pq = os.path.join(R, "metadata", "samples_metadata.parquet")
    meta = pd.read_parquet(pq)
    check("metadata readable", True, len(meta))
    miss = [c for c in REQUIRED if c not in meta.columns]
    check("metadata has all required fields", not miss, miss)
    check("sample ids unique", meta.sample_id.is_unique)
    classes = json.load(open(os.path.join(R, "metadata", "classes.json"), encoding="utf-8"))["classes"]
    cmap = json.load(open(os.path.join(R, "configs", "class_mapping.json"), encoding="utf-8"))
    check("class mapping consistent", [cmap["index_to_class"][str(i)] for i in range(len(classes))] == classes)
    check("primary labels are known classes", meta.primary_label.isin(classes).all())
    bad_w = 0
    for s in meta.label_weights.iloc[:: max(1, len(meta) // 20000)]:
        w = json.loads(s)
        if abs(sum(w.values()) - 1.0) > 5e-3 or any(k not in classes for k in w):
            bad_w += 1
    check("label weights sum to 1 and use known classes (sampled)", bad_w == 0, bad_w)
    # 3. shards
    shards = sorted(meta["shard"].unique())
    miss_sh = [s for s in shards if not os.path.exists(os.path.join(R, s))]
    check(f"all {len(shards)} referenced shards exist", not miss_sh, miss_sh[:3])
    bad_dim, bad_open, rows = [], [], 0
    for s in shards:
        if s in miss_sh:
            continue
        try:
            z = np.load(os.path.join(R, s), allow_pickle=False)
            L, d = z["lengths"], z["data"]
            sub = meta[meta["shard"] == s]
            if d.ndim != 2 or d.shape[1] != 8 or int(L.sum()) != len(d) or len(z["ids"]) != len(L) \
                    or z["label_soft"].shape != (len(L), len(classes)):
                bad_dim.append(s)
                continue
            if (sub.sort_values("row").sample_id.values != z["ids"][sub.sort_values("row").row.values]).any():
                bad_dim.append(s + " ids")
            if (sub.length.values != L[sub.row.values]).any():
                bad_dim.append(s + " lengths")
            rows += len(L)
        except Exception as e:                                         # corrupted file
            bad_open.append(f"{s}: {e!r}"[:100])
    check("shards open and are not corrupted", not bad_open, bad_open[:3])
    check("sample dimensions / ids / lengths agree with the metadata", not bad_dim, bad_dim[:3])
    check("number of stored samples equals metadata rows", rows == len(meta), f"{rows} vs {len(meta)}")
    # 4. splits
    for scheme, col in (("splits", "split"), ("splits_person_holdout", "split_person_holdout")):
        d = os.path.join(R, scheme)
        sets = {}
        ok_files = True
        for nme in ("train", "validation", "test", "excluded"):
            p = os.path.join(d, nme + ".csv")
            if not os.path.exists(p):
                ok_files = False
                continue
            sets[nme] = pd.read_csv(p, usecols=["sample_id"]).sample_id
        check(f"{scheme}: files present", ok_files)
        if not ok_files:
            continue
        allids = pd.concat(sets.values())
        check(f"{scheme}: no sample in two splits", allids.is_unique)
        check(f"{scheme}: split files agree with the metadata",
              all(set(sets[n]) == set(meta.sample_id[meta[col] == n]) for n in sets))
    # 5. leakage
    leak_msgs = []
    for col in ("split", "split_person_holdout"):
        keep = meta[meta[col].isin(["train", "validation", "test"])]
        grp_split = {}
        for sp, gs in zip(keep[col].values, keep.source_groups.values):
            for g in json.loads(gs):
                if grp_split.setdefault(g, sp) != sp:
                    leak_msgs.append(f"{col}: group {g} in {grp_split[g]} and {sp}")
                    if len(leak_msgs) > 5:
                        break
        src_split = {}
        for sp, ids in zip(keep[col].values, keep.source_ids.values):
            for i in json.loads(ids):
                if src_split.setdefault(i, sp) != sp:
                    leak_msgs.append(f"{col}: source {i} in {src_split[i]} and {sp}")
                    if len(leak_msgs) > 5:
                        break
    check("NO SOURCE LEAKAGE between train / validation / test (both schemes)", not leak_msgs, leak_msgs[:4])
    check("excluded samples are never in a train/validation/test split",
          not ((meta.split == "excluded") & meta.use_for_supervised).any())
    # 6. archive parts
    if a.parts:
        pj = os.path.join(R, "archives", "PARTS.json")
        ok = os.path.exists(pj)
        bad = []
        if ok:
            for p in json.load(open(pj, encoding="utf-8"))["parts"]:
                f = os.path.join(R, "archives", p["file"])
                if not os.path.exists(f) or sha256(f) != p["sha256"]:
                    bad.append(p["file"])
        check("archive parts match PARTS.json", ok and not bad, bad[:3])
    # 7. no machine specific paths
    leaked = []
    for f in ("configs/dataset_config.yaml", "configs/augmentation_config.yaml", "metadata/dataset_manifest.json"):
        p = os.path.join(R, f)
        if os.path.exists(p):
            txt = open(p, encoding="utf-8").read()
            if ":\\Users" in txt or ":/Users" in txt or "OneDrive" in txt:
                leaked.append(f)
    check("no absolute paths of the original machine in configs / manifest", not leaked, leaked)

    ok = all(r["ok"] for r in res)
    print("\n" + ("RESULT: PASS" if ok else "RESULT: FAIL") + f"  ({sum(r['ok'] for r in res)}/{len(res)} checks, {time.time() - t0:.0f} s)")
    json.dump({"ok": ok, "checks": res, "root": "(package root)", "samples": int(len(meta))},
              open(os.path.join(R, "verification_report.json"), "w", encoding="utf-8"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
