"""Assemble portable_training_dataset/ from the finished generation (streaming, low memory).

    python scripts/make_package.py [--out <dir>] [--part-mb 500]

Steps: check that every shard of the config is done -> copy the shards -> merge the metadata (parquet + CSV) -> write the
splits -> statistics / history / manifest -> loader, scripts, configs, documentation -> SHA256SUMS -> archive parts.
Nothing here trains or evaluates a model.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from shardio import sha256_file  # noqa: E402

LIGHT_DROP = ["transforms", "segments"]          # kept only in the parquet metadata (they make the CSV huge)
SPLIT_COLS = ["sample_id", "shard", "row", "category", "person", "primary_label", "label_type", "validity",
              "use_for_supervised"]

TECHNIQUES = [
    # (spec technique, status, implemented as / reason)
    ("A random scaling", "implemented", "gain_global, gain_channel (non-uniform), local_gain_time"),
    ("A rotation / translation / position & orientation", "implemented", "ch_roll_int, ch_roll_frac: the 8 pods form a ring around the forearm, so a band rotation is a circular shift of the channels; time translation = delay"),
    ("A shearing", "implemented", "ch_leak (cross-talk between neighbouring pods)"),
    ("A spatial deformation / warping / local perturbation", "implemented", "spatial_warp, local_gain_time, traj_spline_deform"),
    ("A flipping", "implemented with a caveat", "ch_mirror only inside 'ambiguous' (validity unverified): a reversed channel order is NOT known to be a valid left-hand gesture"),
    ("A perspective transformation", "skipped", "the data are not images"),
    ("B gaussian / uniform / random / speckle noise", "implemented", "noise_gauss, noise_uniform, noise_speckle"),
    ("B multi-scale, correlated, high- and low-frequency noise", "implemented", "noise_multiscale, noise_common_mode, noise_hf, noise_lf (arm-swing swings), noise_mains"),
    ("B sensor drift, measurement errors, missing values, feature dropout", "implemented", "noise_drift, noise_spikes, noise_quant, noise_artifact_bursts, occl_*"),
    ("B coordinate / temporal / feature-level noise", "implemented", "per-channel and per-frame noise above; time_jitter"),
    ("C time stretch / compression / dynamic warping / jitter / speed profiles", "implemented", "time_stretch, dtw_warp, time_jitter, speed_var"),
    ("C frame dropping / duplication / interpolation / pauses / delays", "implemented", "frame_drop (remove or interpolate), frame_dup, pause, delay, resample_lowrate"),
    ("C reversal / cropping / partial extraction / smoothing / variable length", "implemented", "time_reverse (ambiguous only), crop, smooth; lengths 20-600 frames"),
    ("D combining two or three gestures, splicing, transitions, overlaps, hybrids, interpolation, ratios", "implemented", "splice2, splice3, transition, overlap_blend, mixup, spatial_temporal"),
    ("E morphing: linear / non-linear curves / partial / multi-gesture / continuous", "implemented", "morph_linear, morph_curve (5 curves), morph_partial, morph_multi, morph_continuous"),
    ("F motion style transfer", "implemented", "style_speed, style_amplitude, style_smooth, style_interrupted, style_noisy, style_accel (donor of the same class)"),
    ("G joint / finger / landmark / skeleton augmentation", "skipped", "the data are 8 EMG channels; no joints, fingers, landmarks or skeletons exist. Analogue: per-channel changes (cf_one_channel, dead channels)"),
    ("H trajectory manipulation", "implemented as an analogue", "the path of the 8-vector through time: traj_spline_deform, traj_smoothness, traj_ctrl_bumps, traj_combine. There is no spatial movement path in the data, and a changed movement direction exists only as time reversal (ambiguous)"),
    ("I counterfactuals (one characteristic changes)", "implemented", "cf_speed, cf_amplitude, cf_timing, cf_partial, cf_spatial_position, cf_one_channel, cf_trajectory; the changed factor is recorded"),
    ("J hard negatives", "implemented", "hn_partial, hn_incomplete, hn_weak, hn_morph_confusable (pairs that look alike on this band), hn_noisy_distorted, REST with motion artefacts"),
    ("K occlusion / missing information", "implemented", "occl_frame_gaps, occl_channel_nan, occl_feature_dropout, occl_tracking_failure, occl_sensor_interrupt (fingers / landmarks do not exist: channels instead)"),
    ("L multi-source composition", "implemented", "multi-source mixes of 2-3 clips, also across people (excluded from the splits); asynchronous multi-hand composition skipped: one band, one signal"),
]


def jl(s):
    return json.loads(s) if s else []


def build_original_rows(cfg, classes):
    meta = pd.read_parquet(os.path.join(ROOT, "metadata", "sources_metadata.parquet"))
    rows = []
    for i, r in meta.iterrows():
        rows.append(dict(
            sample_id=r.source_id, category="original", split=r.split, split_person_holdout=r.split_person_holdout,
            person=r.person, source_ids=json.dumps([r.source_id]), source_labels=json.dumps([r.label]),
            source_groups=json.dumps([r.group]), primary_label=r.label, label_weights=json.dumps({r.label: 1.0}),
            label_type="single", validity="valid", realism="original", use_for_supervised=True, n_transforms=0,
            transforms="[]", segments="", intensity=0.0, dist_to_source=-1.0, length=int(r.n_frames),
            active_start=int(r.active_start), active_end=int(r.active_end), has_missing=False, is_hybrid=False,
            is_counterfactual=False, is_hard_negative=False, changed_factor="", weights_heuristic=False,
            cross_person=False, qc_status="pass", qc_flags="", seed="", generated_iso=str(r.created_iso),
            code_version="", shard="dataset/original/shard_00000.npz", row=int(i), fs_hz=cfg["fs_hz"]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(ROOT), "portable_training_dataset"))
    ap.add_argument("--part-mb", type=int, default=500)
    a = ap.parse_args()
    PKG = os.path.abspath(a.out)
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "augmentation_config.yaml"), encoding="utf-8"))
    classes = json.load(open(os.path.join(ROOT, "configs", "classes.json"), encoding="utf-8"))
    shard_dir = os.path.join(ROOT, "metadata", "shards")

    # ---- 1. all shards of the config must be done (never report a partial run as complete)
    missing, done = [], []
    for cat, cc in cfg["categories"].items():
        if cc.get("share", 0) <= 0:
            continue
        n_cat = int(round(cfg["total_target"] * cc["share"]))
        for sh in range(int(np.ceil(n_cat / cfg["shard_size"]))):
            f = os.path.join(shard_dir, f"{cat}_{sh:05d}.done.json")
            (done if os.path.exists(f) else missing).append(f)
    if missing:
        print(f"ABORT: {len(missing)} shards are not finished (e.g. {os.path.basename(missing[0])}); run generate.py again (it resumes)")
        sys.exit(2)
    doneinfo = [json.load(open(f, encoding="utf-8")) for f in done]

    if os.path.exists(PKG):
        shutil.rmtree(PKG)
    for d in ("dataset", "metadata", "splits", "splits_person_holdout", "configs", "scripts", "loader", "documentation",
              "generator", "visualizations", "archives"):
        os.makedirs(os.path.join(PKG, d))

    # ---- 2. copy the shards
    for d in sorted(os.listdir(os.path.join(ROOT, "dataset"))):
        shutil.copytree(os.path.join(ROOT, "dataset", d), os.path.join(PKG, "dataset", d))
    print("shards copied")

    # ---- 3. metadata, splits, statistics (streaming)
    paths = [os.path.join(shard_dir, f) for f in sorted(os.listdir(shard_dir)) if f.endswith(".parquet")]
    orig = build_original_rows(cfg, classes["classes"])
    first = pd.read_parquet(paths[0])
    for c in first.columns:                                     # align dtypes of the originals with the generated rows
        if c in orig.columns:
            try:
                orig[c] = orig[c].astype(first[c].dtype)
            except Exception:
                pass
    orig = orig[first.columns]
    schema = pa.Table.from_pandas(first, preserve_index=False).schema
    writer = pq.ParquetWriter(os.path.join(PKG, "metadata", "samples_metadata.parquet"), schema, compression="zstd")
    csv_path = os.path.join(PKG, "metadata", "samples_metadata.csv")
    splits = {}
    for scheme, col, folder in (("default", "split", "splits"), ("person_holdout", "split_person_holdout", "splits_person_holdout")):
        for s in ("train", "validation", "test", "excluded"):
            fh = open(os.path.join(PKG, folder, s + ".csv"), "w", encoding="utf-8", newline="")
            fh.write(",".join(SPLIT_COLS) + "\n")
            splits[(col, s)] = fh
    st = defaultdict(Counter)
    ops_count, ops_by_cat = Counter(), defaultdict(Counter)
    combos, label_combos = set(), set()
    lengths, intens, dists, cats_arr = [], [], [], []
    first_csv = True
    total = 0

    def handle(df):
        nonlocal first_csv, total
        t = pa.Table.from_pandas(df[first.columns], preserve_index=False, schema=schema)
        writer.write_table(t)
        df.drop(columns=LIGHT_DROP).to_csv(csv_path, mode="w" if first_csv else "a", header=first_csv, index=False)
        first_csv = False
        for col in ("split", "split_person_holdout"):
            for s, g in df.groupby(col):
                g[SPLIT_COLS].to_csv(splits[(col, s)], header=False, index=False)
        total += len(df)
        for k, col in (("per_category", "category"), ("per_split", "split"), ("per_split_person_holdout", "split_person_holdout"),
                       ("per_primary_label", "primary_label"), ("per_validity", "validity"), ("per_realism", "realism"),
                       ("per_label_type", "label_type"), ("per_n_transforms", "n_transforms"), ("per_person", "person")):
            st[k].update(df[col].astype(str).tolist())
        st["flags"].update({"hybrid": int(df.is_hybrid.sum()), "counterfactual": int(df.is_counterfactual.sum()),
                            "hard_negative": int(df.is_hard_negative.sum()), "has_missing": int(df.has_missing.sum()),
                            "cross_person": int(df.cross_person.sum()), "use_for_supervised": int(df.use_for_supervised.sum())})
        for cat, ts, sl, lt in zip(df.category.values, df.transforms.values, df.source_labels.values, df.label_type.values):
            ops = [t["op"] for t in jl(ts)]
            ops_count.update(ops)
            ops_by_cat[cat].update(ops)
            if ops:
                combos.add(tuple(sorted(set(ops))))
            if lt in ("hybrid", "multi", "ambiguous"):
                label_combos.add(tuple(sorted(json.loads(sl))))
        lengths.append(df.length.values.astype(np.int16))
        intens.append(df.intensity.values.astype(np.float32))
        dists.append(df.dist_to_source.values.astype(np.float32))
        cats_arr.append(df.category.values)

    handle(orig)
    for p in paths:
        handle(pd.read_parquet(p))
    writer.close()
    for fh in splits.values():
        fh.close()
    print("metadata merged:", total, "rows")
    L = np.concatenate(lengths)
    I = np.concatenate(intens)
    D = np.concatenate(dists)
    C = np.concatenate(cats_arr)

    # ---- 4. statistics, history, manifest, configs
    rej = defaultdict(Counter)
    secs = 0.0
    for d in doneinfo:
        rej[d["category"]].update(d["rejected"])
        secs += d["seconds"]
    draws = sum(d["draws"] for d in doneinfo)
    produced = sum(d["produced"] for d in doneinfo)
    stats = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "total_samples": int(total), "generated_samples": int(produced), "original_samples": int(len(orig)),
        "classes": classes["classes"], "n_channels": 8, "fs_hz": cfg["fs_hz"],
        "length_frames": {"min": int(L.min()), "median": float(np.median(L)), "max": int(L.max())},
        "length_histogram": {"bins": np.histogram(L, bins=[0, 50, 100, 150, 200, 300, 400, 600])[1].tolist(),
                             "counts": np.histogram(L, bins=[0, 50, 100, 150, 200, 300, 400, 600])[0].tolist()},
        **{k: dict(v) for k, v in st.items() if k.startswith("per_")}, "flags": dict(st["flags"]),
        "intensity_by_category": {c: {"mean": round(float(I[C == c].mean()), 3), "min": round(float(I[C == c].min()), 3),
                                       "max": round(float(I[C == c].max()), 3)} for c in sorted(set(C)) if c != "original"},
        "relative_distance_to_source_by_category": {
            c: {"p5": round(float(np.percentile(D[(C == c) & (D >= 0)], 5)), 3), "median": round(float(np.median(D[(C == c) & (D >= 0)])), 3)}
            for c in sorted(set(C)) if ((C == c) & (D >= 0)).any()},
        "unique_transformation_combinations": len(combos), "unique_multi_gesture_label_combinations": len(label_combos),
        "transformation_ops_used": len(ops_count), "draws": int(draws), "rejected_total": int(draws - produced),
        "rejected_by_reason": dict(sum((Counter(v) for v in rej.values()), Counter())),
        "rejected_by_category": {c: dict(v) for c, v in rej.items()},
        "generation_seconds": round(secs, 1), "samples_per_second": round(produced / max(secs, 1e-9), 1),
    }
    json.dump(stats, open(os.path.join(PKG, "metadata", "dataset_statistics.json"), "w", encoding="utf-8"), indent=1)
    hist = {"ops_total": dict(ops_count.most_common()), "ops_by_category": {c: dict(v.most_common()) for c, v in ops_by_cat.items()},
            "categories": cfg["categories"], "techniques": [{"technique": t, "status": s, "detail": d} for t, s, d in TECHNIQUES],
            "seed": cfg["seed"], "code_version": doneinfo[0]["code_version"],
            "reproduce": "python generator/generate.py --workdir <empty dir>  (needs dataset/original + metadata/sources_metadata.parquet)"}
    json.dump(hist, open(os.path.join(PKG, "metadata", "augmentation_history.json"), "w", encoding="utf-8"), indent=1)
    manifest = {"name": "synthetic_emg_gesture_dataset", "version": 1, "created": stats["created"],
                "total_samples": int(total), "categories": {c: int(v) for c, v in st["per_category"].items()},
                "shards": [{"path": f"dataset/{d['category']}/shard_{d['shard']:05d}.npz", "samples": d["produced"],
                            "sha256": d["sha256"], "bytes": d["bytes"]} for d in doneinfo]
                + [{"path": "dataset/original/shard_00000.npz", "samples": int(len(orig)),
                    "sha256": sha256_file(os.path.join(PKG, "dataset", "original", "shard_00000.npz")),
                    "bytes": os.path.getsize(os.path.join(PKG, "dataset", "original", "shard_00000.npz"))}],
                "metadata_files": ["metadata/samples_metadata.parquet", "metadata/samples_metadata.csv"],
                "splits": ["splits", "splits_person_holdout"], "code_version": doneinfo[0]["code_version"]}
    json.dump(manifest, open(os.path.join(PKG, "metadata", "dataset_manifest.json"), "w", encoding="utf-8"), indent=1)
    shutil.copy(os.path.join(ROOT, "configs", "classes.json"), os.path.join(PKG, "metadata", "classes.json"))
    shutil.copy(os.path.join(ROOT, "metadata", "sources_metadata.parquet"), os.path.join(PKG, "metadata", "sources_metadata.parquet"))
    shutil.copy(os.path.join(ROOT, "configs", "person_levels.json"), os.path.join(PKG, "configs", "person_levels.json"))
    shutil.copy(os.path.join(ROOT, "configs", "augmentation_config.yaml"), os.path.join(PKG, "configs", "augmentation_config.yaml"))
    cmap = {"class_to_index": {c: i for i, c in enumerate(classes["classes"])},
            "index_to_class": {str(i): c for i, c in enumerate(classes["classes"])},
            "rest_class": "REST", "legacy_classes": classes["legacy"], "note": classes["note"]}
    json.dump(cmap, open(os.path.join(PKG, "configs", "class_mapping.json"), "w", encoding="utf-8"), indent=1)
    dcfg = {
        "name": "synthetic_emg_gesture_dataset", "version": 1, "created": stats["created"],
        "data": {"kind": "8-channel EMG envelope time series", "channels": 8, "channel_names": ["ch1", "ch2", "ch3", "ch4", "ch5", "ch6", "ch7", "ch8"],
                 "channel_order": "pods around the forearm, circular (ch8 is next to ch1)", "sampling_rate_hz": cfg["fs_hz"],
                 "unit": "device counts of the on-device filtered envelope (0-2047, typically 15-1400); NOT calibrated per person",
                 "layout": "variable length: shard 'data' is (sum(lengths), 8) float16, samples back to back, 'lengths' int32",
                 "missing_values": "NaN in float16 (only in samples flagged has_missing)",
                 "gesture_span": "active_start / active_end (frames) in the metadata and shard 'active'"},
        "labels": {"classes": classes["classes"], "label_encoding": "label_soft weights per class (sum 1); primary_label = argmax",
                   "rest_class": "REST"},
        "storage": {"format": "npz shards (zlib) + parquet / csv metadata", "dtype": cfg["output"]["dtype"], "shard_size": cfg["shard_size"],
                    "paths": "all relative to the package root", "metadata": "metadata/samples_metadata.parquet",
                    "splits": {"default": "splits/{train,validation,test,excluded}.csv",
                               "person_holdout": "splits_person_holdout/{train,validation,test,excluded}.csv"}},
        "person_holdout": cfg["splits"]["person_holdout"], "split_fractions_default": cfg["splits"]["fractions"],
    }
    yaml.safe_dump(dcfg, open(os.path.join(PKG, "configs", "dataset_config.yaml"), "w", encoding="utf-8"), sort_keys=False)

    # ---- 5. code, docs, visuals
    for f in ("verify_integrity.py", "validate_dataset.py", "inspect_dataset.py", "prepare_training.py"):
        shutil.copy(os.path.join(ROOT, "package_templates", "scripts", f), os.path.join(PKG, "scripts", f))
    shutil.copy(os.path.join(ROOT, "package_templates", "loader", "dataset_loader.py"), os.path.join(PKG, "loader", "dataset_loader.py"))
    for f in ("generate.py", "augment_lib.py", "shardio.py", "make_visuals.py", "analyze_diversity.py"):
        shutil.copy(os.path.join(HERE, f), os.path.join(PKG, "generator", f))
    for f in glob_files(os.path.join(ROOT, "visualizations")):
        shutil.copy(f, os.path.join(PKG, "visualizations", os.path.basename(f)))
    for f in ("diversity.json", "source_inventory.json"):
        p = os.path.join(ROOT, "reports", f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(PKG, "metadata", f))
    open(os.path.join(PKG, "requirements.txt"), "w").write(
        "# loading / verifying the dataset (CPU only, no GPU packages)\nnumpy>=1.24\npandas>=2.0\npyarrow>=14.0\npyyaml>=6.0\n"
        "# optional: plots in inspect_dataset.py / generator/make_visuals.py\nmatplotlib>=3.7\n# generator/ only:\nscipy>=1.10\n")
    write_docs(PKG, stats, hist, cfg)
    print("docs written")

    # ---- 6. checksums, 7. archive parts
    sums = []
    for dp, dn, fn in os.walk(PKG):
        if os.path.basename(dp) == "archives" or dp.endswith("__pycache__"):
            continue
        for f in fn:
            if f in ("SHA256SUMS.txt", "verification_report.json", "validation_report.json"):
                continue
            full = os.path.join(dp, f)
            sums.append((sha256_file(full), os.path.relpath(full, PKG).replace("\\", "/")))
    sums.sort(key=lambda t: t[1])
    open(os.path.join(PKG, "SHA256SUMS.txt"), "w", encoding="utf-8", newline="\n").write("".join(f"{h}  {r}\n" for h, r in sums))
    print("checksums:", len(sums), "files")
    make_archives(PKG, a.part_mb * 1024 * 1024)
    tot = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fn in os.walk(PKG) for f in fn)
    print(f"package ready: {PKG}  ({tot / 1e9:.2f} GB incl. archives)")


def glob_files(d):
    return [os.path.join(d, f) for f in os.listdir(d)] if os.path.isdir(d) else []


def make_archives(PKG, limit):
    files = []
    for dp, dn, fn in os.walk(PKG):
        if os.path.basename(dp) == "archives":
            continue
        for f in fn:
            if f in ("verification_report.json",):
                continue
            full = os.path.join(dp, f)
            files.append((os.path.relpath(full, PKG).replace("\\", "/"), os.path.getsize(full)))
    files.sort()
    groups, cur, size, cur_key = [], [], 0, None
    for rel, sz in files:
        key = rel.split("/")[0] + ("/" + rel.split("/")[1] if rel.startswith("dataset/") else "")
        if cur and (size + sz > limit or (rel.startswith("dataset/") and key != cur_key and size > limit * 0.25)):
            groups.append(cur)
            cur, size = [], 0
        cur.append((rel, sz))
        size += sz
        cur_key = key
    if cur:
        groups.append(cur)
    parts = []
    for i, g in enumerate(groups, 1):
        name = f"part_{i:03d}_{g[0][0].split('/')[0]}{('_' + g[0][0].split('/')[1]) if g[0][0].startswith('dataset/') else ''}.zip"
        with zipfile.ZipFile(os.path.join(PKG, "archives", name), "w") as z:
            for rel, sz in g:
                comp = zipfile.ZIP_STORED if rel.endswith(".npz") else zipfile.ZIP_DEFLATED
                z.write(os.path.join(PKG, rel), rel, compress_type=comp)
        full = os.path.join(PKG, "archives", name)
        parts.append({"file": name, "sha256": sha256_file(full), "bytes": os.path.getsize(full),
                      "contents": [r for r, _ in g] if len(g) < 40 else [g[0][0] + " ... " + g[-1][0], f"{len(g)} files"]})
    json.dump({"note": "extract ALL parts into one empty folder (any order); every part is verified on its own by sha256",
               "parts": parts}, open(os.path.join(PKG, "archives", "PARTS.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(PKG, "archives", "SHA256SUMS_ARCHIVES.txt"), "w", newline="\n").write(
        "".join(f"{p['sha256']}  {p['file']}\n" for p in parts))
    print(len(parts), "archive parts")


def write_docs(PKG, st, hist, cfg):
    d = os.path.join(PKG, "documentation")
    n = st["total_samples"]
    tbl = "\n".join(f"| {c} | {v:,} |" for c, v in sorted(st["per_category"].items(), key=lambda kv: -kv[1]))
    ttab = "\n".join(f"| {t['technique']} | {t['status']} | {t['detail']} |" for t in hist["techniques"])
    open(os.path.join(d, "README.md"), "w", encoding="utf-8").write(f"""# Synthetic EMG gesture dataset (portable package)

{n:,} samples ({st['original_samples']} original clips + {st['generated_samples']:,} generated) of 8-channel EMG
envelope recordings of hand gestures: {', '.join(st['classes'])}. Built from the recordings of 5 people (Myo armband,
50 Hz); **no model was trained**, this is data only.

Start here:

0. `documentation/TRAINING_PLAN.md`: how to use the data (honesty rules, experiment grid, calibration V3 ON/OFF).
1. `documentation/TRANSFER_GUIDE.md`: copy, extract, install, verify, load.
2. `documentation/DATASET_FORMAT.md`: files, columns, label semantics, how the splits work.
3. `documentation/DATASET_REPORT.md`: what was generated, quality control, diversity, what to be careful about.

```
python scripts/verify_integrity.py            # PASS / FAIL
python scripts/inspect_dataset.py             # statistics
python -c "import sys; sys.path.insert(0,'loader'); from dataset_loader import EMGDataset; ds=EMGDataset('.', 'train'); print(len(ds), ds[0][0].shape)"
```

Read this before training: most generated samples are **variants of {st['original_samples']} real clips from 5 people**, and
`UP` / `DOWN` come from ONE person. Scores on generated test data are not evidence of generalisation to a new
person; use the `person_holdout` split, or the `original` category of the test split, for honest checks.
""")
    open(os.path.join(d, "DATASET_FORMAT.md"), "w", encoding="utf-8").write(f"""# Dataset format

## Signal
Each sample is a time series `(T, 8)`: 8 EMG pods around the forearm (circular, ch8 neighbours ch1), the on-device
filtered/rectified envelope in device counts (typical 15-1400, hard range 0-2047), uniformly resampled to **50 Hz**.
T varies between {st['length_frames']['min']} and {st['length_frames']['max']} frames (median {st['length_frames']['median']:.0f}).
Values are **not** calibrated per person (per-person levels are in `configs/person_levels.json` if you want to).
`active_start` / `active_end` mark the gesture inside the sample (clips are cut with some rest around them).

## Files
* `dataset/<category>/shard_XXXXX.npz`: `ids`, `lengths` (int32), `data` (sum(lengths), 8) float16, `label_soft`
  (n, {len(st['classes'])}) float16, `active` (n, 2) int32. NaN marks a missing value (samples with `has_missing`).
  `dataset/original/` holds the real clips in the same format.
* `metadata/samples_metadata.parquet`: one row per sample (all fields). `samples_metadata.csv` is the same table without
  the two long columns `transforms` and `segments`.
* `metadata/classes.json`, `configs/class_mapping.json`: class order = column order of `label_soft`.
* `splits/` and `splits_person_holdout/`: `train.csv validation.csv test.csv excluded.csv` (sample_id, shard, row, ...).
* `metadata/dataset_statistics.json`, `augmentation_history.json`, `dataset_manifest.json`, `sources_metadata.parquet`.
* `generator/`: the code that produced the data (reproducible from `dataset/original` + the config).

## Metadata columns (samples_metadata)
`sample_id`, `category`, `split` (default scheme), `split_person_holdout`, `person`, `source_ids` / `source_labels` /
`source_groups` (JSON lists: every clip the sample was made from), `primary_label`, `label_weights` (JSON, the soft
label), `label_type` (single | multi | hybrid | ambiguous), `validity` (valid | ambiguous | unverified | invalid),
`realism` (original | realistic | aggressive | hybrid | ambiguous | invalid), `use_for_supervised`, `n_transforms`,
`transforms` (JSON: every operation with its intensity and exact parameters), `segments` (which source covers which
frames of a hybrid), `intensity`, `dist_to_source` (relative L2 distance to its single source, -1 if several),
`length`, `active_start`, `active_end`, `has_missing`, `is_hybrid`, `is_counterfactual`, `is_hard_negative`,
`changed_factor` (the one thing a counterfactual changed), `weights_heuristic`, `cross_person`, `qc_status`, `seed`,
`generated_iso`, `code_version`, `shard`, `row`, `fs_hz`.

## Labels
Ordinary variants keep the source label (one-hot). Mixtures, hybrids and morphs carry **soft labels** that are the
mixing weights; they are never forced to one class. Partial / weak / incomplete gestures and hard negatives carry
**heuristic** soft labels (`weights_heuristic = true`: the share of the gesture that is left, the rest going to REST).
`ambiguous` and `unverified` samples (time reversal, mirrored channels, extreme gain) have no established label
validity; `invalid` samples are intentionally corrupted (saturation, dead channels, huge spikes, constant segments).
Default loading keeps only `use_for_supervised` samples with `validity = valid`.

## Splits (leakage prevention)
Splits are decided on the SOURCE level before anything is generated. All clips cut from one recording take form a
group (`source_groups`) and a group lives in exactly one split. A generated sample combines only sources of the same
person and the same split, so it inherits one split. Mixes across people (`multi_source`, `cross_person`) and invalid
samples are `excluded` and are in no train/validation/test file. `verify_integrity.py` checks this.

* `default`: 70 / 15 / 15 by source groups (stratified by label); every person appears in every split (a
  within-person estimate).
* `person_holdout`: validation = {', '.join(cfg['splits']['person_holdout']['validation_persons'])}, test = {', '.join(cfg['splits']['person_holdout']['test_persons'])}, everyone else
  train. `UP` / `DOWN` exist for one person only, so they are absent from that scheme's validation and test.

## Categories
| category | samples |
|---|---|
{tbl}
""")
    open(os.path.join(d, "TRANSFER_GUIDE.md"), "w", encoding="utf-8").write("""# Transfer guide

Works on Windows, Linux and macOS, CPU only. Python 3.10+.

## 1. Copy
Copy the whole `portable_training_dataset/` folder (or only `archives/`, which holds the same content in parts of about
500 MB) to the other computer: USB disk, network share, `robocopy`/`rsync`. Do not copy through a cloud-sync folder
that rewrites files.

## 2. Extract (only if you copied `archives/`)
Create an empty folder and extract **every** `part_*.zip` into it (any order; each part has its own path inside):

    # Windows PowerShell
    Get-ChildItem archives\\part_*.zip | ForEach-Object { Expand-Archive $_ -DestinationPath C:\\data\\portable_training_dataset -Force }
    # Linux / macOS
    for f in archives/part_*.zip; do unzip -q "$f" -d ~/portable_training_dataset; done

Verify a part before extracting it: compare `sha256` of the file with `archives/PARTS.json` (or `SHA256SUMS_ARCHIVES.txt`),
for example `python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" archives/part_001_*.zip`.
A part may be re-copied alone if it fails; partial extraction works too: for example only `part_*_dataset_original.zip`
plus the `metadata`, `splits` and `loader` parts.

## 3. Install the dependencies

    python -m venv .venv
    .venv/bin/activate            # Windows: .venv\\Scripts\\Activate.ps1
    python -m pip install -r requirements.txt

Only numpy, pandas, pyarrow, pyyaml (and matplotlib for plots). No GPU package is needed for the dataset. For training
install whatever your framework needs for your hardware (CPU or CUDA); the dataset does not care.

## 4. Verify the integrity

    python scripts/verify_integrity.py            # checksums, schema, splits, NO SOURCE LEAKAGE: must print RESULT: PASS
    python scripts/validate_dataset.py            # every sample re-checked (a few minutes)

## 5. Inspect

    python scripts/inspect_dataset.py             # counts per category / split / label
    python scripts/inspect_dataset.py --plot examples.png

## 6. Load a sample

    import sys; sys.path.insert(0, "loader")
    from dataset_loader import EMGDataset
    ds = EMGDataset(".", split="train")                      # paths are relative to the package root
    x, y, meta = ds[0]                                       # x (T, 8) float32, y soft label, meta dict
    print(x.shape, y.argmax(), meta["category"], meta["primary_label"], meta["source_ids"])
    for batch in ds.batches(64, shuffle=True):               # zero padded, with batch["mask"] and batch["lengths"]
        break

Options: `categories=["original", "conservative"]`, `scheme="person_holdout"`, `validity=("valid", "ambiguous")`,
`label_mode="hard"`, `fill_missing=None`, `persons=[...]`, `labels=[...]`.

## 7. Labels and metadata
`meta` has `source_ids`, `label_type`, `validity`, ...; the full table is
`pd.read_parquet("metadata/samples_metadata.parquet")`. Class order: `metadata/classes.json`.

## 8. Paths on the new computer
Nothing is configured: everything is relative to the package root, and the loader takes that root as its first argument.

## 9. Plain arrays for a trainer
    python scripts/prepare_training.py --split train --out train.npz --max-len 150 --limit 200000
    python scripts/prepare_training.py --split validation --out val.npz --max-len 150

(No training happens in this script.)

## 10. Is it ready?
`verify_integrity.py` says `RESULT: PASS`, `ds = EMGDataset(".", "train")` has `len(ds) > 0`, and
`documentation/DATASET_REPORT.md` has been read, in particular the section on what the data can and cannot tell you.
""")
    for f in ("DATASET_REPORT.md", "TRAINING_PLAN.md"):
        shutil.copy(os.path.join(ROOT, "package_templates", f), os.path.join(d, f))
    shutil.copy(os.path.join(ROOT, "package_templates", "CLAUDE.md"), os.path.join(PKG, "CLAUDE.md"))
    exp_src = os.path.join(ROOT, "package_templates", "experiments")
    if os.path.isdir(exp_src):
        shutil.copytree(exp_src, os.path.join(PKG, "experiments"),
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_smoke*"))


if __name__ == "__main__":
    main()
