"""Dataset access: metadata, splits, shard reading, calibration + preprocessing of whole sets, leakage checks.

Only reads the portable dataset package (metadata/*.parquet, dataset/*/shard_*.npz, classes.json).  Samples are held in
RAM as one concatenated float16 array + offsets (about 2.4 kB per sample at the median length of 151 frames).

Splits (the point of this module):
  person_holdout : whole people held out (validation Betka, test Miso).  Honest test sets T1 (original clips) and T2 (all
                   valid categories) are only valid for models TRAINED ON THIS SCHEME.
  default        : source-group split, every person in every split.  T3 (and T3o = originals only) are only valid for
                   models TRAINED ON THIS SCHEME (a person_holdout-trained model has seen those groups in training).
  group_holdout  : own scheme made here, K folds over `source_groups` (the recording takes): session-independent.
Every run therefore has a `scheme`; the runner trains both twins by default and the report joins them.
"""
from __future__ import annotations

import hashlib
import json
import os
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import CLASSES, N_CLASSES, N_CHANNELS, FS
from . import calibration as calib
from . import preprocessing as prep

META_COLS = ["sample_id", "category", "split", "split_person_holdout", "person", "primary_label", "validity",
             "use_for_supervised", "shard", "row", "active_start", "active_end", "length"]
DICT_COLS = ["category", "split", "split_person_holdout", "person", "primary_label", "validity", "shard"]

CAT_ALIASES = {"orig": "original", "cons": "conservative", "temp": "temporal", "noise": "noise_heavy",
               "hard": "hard_negatives", "hyb": "hybrid_gestures", "morph": "gesture_morphing", "aggr": "aggressive",
               "cf": "counterfactual", "partial": "partial_gestures", "style": "style_transfer",
               "exp": "experimental_combinations", "traj": "trajectory_experiments", "multi": "multi_source"}


class DatasetNotFound(Exception):
    pass


def find_root(path: str | None = None) -> str:
    cands = [path] if path else [os.getcwd(), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "metadata", "classes.json")):
            return os.path.abspath(c)
    raise DatasetNotFound(
        "Dataset package not found (need metadata/classes.json). Run from the package root or pass --root <path>. "
        f"Looked in: {[os.path.abspath(c) for c in cands if c]}")


# ------------------------------------------------------------------------------------------------------- metadata
_META = {}
_GROUPS = {}


def read_meta(root: str) -> pd.DataFrame:
    if root in _META:
        return _META[root]
    pq = os.path.join(root, "metadata", "samples_metadata.parquet")
    if os.path.exists(pq):
        import pyarrow.parquet as papq
        t = papq.read_table(pq, columns=META_COLS, read_dictionary=DICT_COLS)
        df = t.to_pandas()
    else:
        df = pd.read_csv(os.path.join(root, "metadata", "samples_metadata.csv"), usecols=META_COLS)
        for c in DICT_COLS:
            df[c] = df[c].astype("category")
    df["row"] = df["row"].astype(np.int32)
    df["use_for_supervised"] = df["use_for_supervised"].astype(bool)
    _META[root] = df
    return df


def read_groups(root: str, positions) -> list:
    """source_groups (JSON list per sample) for the given row positions of read_meta()."""
    if root not in _GROUPS:
        pq = os.path.join(root, "metadata", "samples_metadata.parquet")
        if os.path.exists(pq):
            import pyarrow.parquet as papq
            _GROUPS[root] = papq.read_table(pq, columns=["source_groups"]).column(0)
        else:
            _GROUPS[root] = pd.read_csv(os.path.join(root, "metadata", "samples_metadata.csv"), usecols=["source_groups"])["source_groups"].values
    col = _GROUPS[root]
    positions = np.asarray(positions, np.int64)
    if hasattr(col, "take"):
        vals = col.take(positions).to_pylist()
    else:
        vals = list(col[positions])
    return [json.loads(v) for v in vals]


def clear_caches():
    _META.clear()
    _GROUPS.clear()
    _RAW.clear()


def resolve_categories(c):
    """None / 'all' -> None (no filter).  'orig+cons' or a list -> list of category names."""
    if c is None or (isinstance(c, str) and c.lower() == "all"):
        return None
    if isinstance(c, str):
        c = c.split("+")
    return [CAT_ALIASES.get(x.strip(), x.strip()) for x in c]


def select(meta: pd.DataFrame, scheme: str, split: str, categories=None, validity=("valid",), supervised=True):
    if scheme == "default":
        col = "split"
    elif scheme == "person_holdout":
        col = "split_person_holdout"
    else:
        raise ValueError(scheme)
    m = (meta[col] == split).values
    if categories is not None:
        m &= meta["category"].isin(categories).values
    if validity is not None:
        m &= meta["validity"].isin(list(validity)).values
    if supervised:
        m &= meta["use_for_supervised"].values
    return np.flatnonzero(m)


def group_hash(g: str, k: int) -> int:
    return zlib.crc32(g.encode("utf-8")) % k


def group_holdout_indices(root: str, meta: pd.DataFrame, categories, fold: int, k: int = 5, validity=("valid",)):
    """K-fold over source_groups.  test = every group of the sample is in fold `fold`; val = fold+1; train = none of them.
    Samples mixing groups are excluded, so a group is in exactly one split by construction."""
    m = np.ones(len(meta), bool)
    if categories is not None:
        m &= meta["category"].isin(categories).values
    if validity is not None:
        m &= meta["validity"].isin(list(validity)).values
    m &= meta["use_for_supervised"].values
    m &= (meta["split"] != "excluded").values
    pos = np.flatnonzero(m)
    groups = read_groups(root, pos)
    out = {"train": [], "val": [], "test": []}
    vf = (fold + 1) % k
    for p, gs in zip(pos, groups):
        hs = {group_hash(g, k) for g in gs}
        if hs == {fold}:
            out["test"].append(p)
        elif hs == {vf}:
            out["val"].append(p)
        elif fold not in hs and vf not in hs:
            out["train"].append(p)
    return {n: np.array(v, np.int64) for n, v in out.items()}


def stratified_cap(meta: pd.DataFrame, idx: np.ndarray, n: int | None, seed: int = 0, min_per_label: int = 5):
    """Random subset of at most n positions, keeping at least a few samples of every label."""
    idx = np.asarray(idx, np.int64)
    if n is None or n <= 0 or len(idx) <= n:
        return np.sort(idx)
    rng = np.random.default_rng(seed)
    labels = meta["primary_label"].values[idx].astype(str)
    keep = []
    for lab in np.unique(labels):
        li = idx[labels == lab]
        take = min(len(li), max(min_per_label, int(round(n * len(li) / len(idx)))))
        keep.append(rng.choice(li, take, replace=False))
    keep = np.concatenate(keep)
    if len(keep) > n:
        keep = rng.choice(keep, n, replace=False)
    return np.sort(keep)


# ------------------------------------------------------------------------------------------------------ SampleSet
@dataclass
class SampleSet:
    data: np.ndarray            # (F, 8) float16, NaN filled with 0
    offsets: np.ndarray         # (n+1,) int64
    y_soft: np.ndarray          # (n, 8) float32
    active: np.ndarray          # (n, 2) int32
    meta: pd.DataFrame          # sample_id, category, person, primary_label, groups (joined string)
    name: str = ""
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.offsets) - 1

    @property
    def lengths(self):
        return np.diff(self.offsets)

    @property
    def y(self):
        return self.y_soft.argmax(1)

    def sample(self, i):
        return self.data[self.offsets[i]:self.offsets[i + 1]]

    def take(self, idx):
        idx = np.asarray(idx, np.int64)
        lens = self.lengths[idx]
        off = np.concatenate([[0], np.cumsum(lens)])
        flat = np.repeat(self.offsets[idx] - off[:-1], lens) + np.arange(off[-1])
        return SampleSet(self.data[flat], off, self.y_soft[idx], self.active[idx], self.meta.iloc[idx].reset_index(drop=True),
                         self.name, dict(self.info))


def _gather_rows(arr, offs, rows):
    lens = offs[rows + 1] - offs[rows]
    off = np.concatenate([[0], np.cumsum(lens)])
    flat = np.repeat(offs[rows] - off[:-1], lens) + np.arange(off[-1])
    return arr[flat], lens


_RAW = {}


def load_samples(root: str, meta: pd.DataFrame, positions, cache_dir: str | None = None, name: str = "") -> SampleSet:
    positions = np.asarray(positions, np.int64)
    sid = meta["sample_id"].values[positions].astype(str)
    key = hashlib.md5(("|".join(sid)).encode()).hexdigest()[:16]
    if key in _RAW:
        return _RAW[key]
    cpath = os.path.join(cache_dir, f"set_{key}.npz") if cache_dir else None
    if cpath and os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=False)
        ms = pd.read_parquet(cpath[:-4] + "_meta.parquet")
        S = SampleSet(z["data"], z["offsets"], z["y_soft"], z["active"], ms, name)
        _RAW[key] = S
        _trim_cache()
        return S
    sub = meta.iloc[positions]
    shards = sub["shard"].astype(str).values
    rows = sub["row"].values.astype(np.int64)
    n = len(positions)
    parts_data, parts_len = {}, np.zeros(n, np.int64)
    ysoft = np.zeros((n, N_CLASSES), np.float32)
    active = np.zeros((n, 2), np.int32)
    for sh in np.unique(shards):
        sel = np.flatnonzero(shards == sh)
        path = os.path.join(root, sh)
        if not os.path.exists(path):
            raise FileNotFoundError(f"shard missing: {path} (extract every part_*.zip into one folder)")
        z = np.load(path, allow_pickle=False)
        lengths = z["lengths"].astype(np.int64)
        offs = np.concatenate([[0], np.cumsum(lengths)])
        r = rows[sel]
        d, ln = _gather_rows(z["data"], offs, r)
        parts_data[sh] = (sel, d, ln)
        ysoft[sel] = z["label_soft"][r].astype(np.float32)
        active[sel] = z["active"][r]
        parts_len[sel] = ln
        del z
    offsets = np.concatenate([[0], np.cumsum(parts_len)])
    data = np.zeros((offsets[-1], N_CHANNELS), np.float16)
    for sh, (sel, d, ln) in parts_data.items():
        o2 = np.concatenate([[0], np.cumsum(ln)])
        dst = np.repeat(offsets[sel] - o2[:-1], ln) + np.arange(o2[-1])
        data[dst] = d
    np.nan_to_num(data, copy=False, nan=0.0)
    groups = ["|".join(g) for g in read_groups(root, positions)]
    ms = pd.DataFrame({"sample_id": sid, "category": sub["category"].astype(str).values, "person": sub["person"].astype(str).values,
                       "primary_label": sub["primary_label"].astype(str).values, "groups": groups})
    S = SampleSet(data, offsets, ysoft, active, ms, name)
    if cpath:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(cpath, data=data, offsets=offsets, y_soft=ysoft, active=active)
        ms.to_parquet(cpath[:-4] + "_meta.parquet")
    _RAW[key] = S
    _trim_cache()
    return S


def _trim_cache(maxn: int = 8):
    while len(_RAW) > maxn:
        _RAW.pop(next(iter(_RAW)))


# ---------------------------------------------------------------------------------------------------- processing
def _originals_by_person(root, meta, cache_dir):
    pos = np.flatnonzero((meta["category"] == "original").values)
    S = load_samples(root, meta, pos, cache_dir, "originals")
    out = {}
    for i, p in enumerate(S.meta["person"].values):
        out.setdefault(p, []).append(S.sample(i).astype(np.float32))
    return out


def process_set(S: SampleSet, steps, levels=None, person_norm=False, v3=None, fs: float = FS) -> SampleSet:
    """calibrate (affine or v3) -> preprocessing steps -> optional per-person z-score.  Returns a NEW float16 SampleSet."""
    n = len(S)
    outs, acts = [], S.active.copy()
    sums, sq, cnt = {}, {}, {}
    persons = S.meta["person"].values
    failed = 0
    for i in range(n):
        x = S.sample(i).astype(np.float32)
        p = persons[i]
        if v3 is not None:
            y = np.asarray(v3.transform(x, p), np.float32)
            if len(y) != len(x):
                acts[i] = np.round(acts[i] * len(y) / max(len(x), 1)).astype(np.int32)
            x = y
        elif levels is not None:
            if p not in levels:
                raise KeyError(f"no calibration levels for person {p!r}")
            x = calib.apply_affine(x, levels[p])
        if steps:
            try:
                x = prep.apply_steps(x, steps, fs).astype(np.float32)
            except Exception:
                failed += 1
        x = np.nan_to_num(x, nan=0.0)
        if person_norm:
            sums[p] = sums.get(p, 0) + x.sum(0, dtype=np.float64)
            sq[p] = sq.get(p, 0) + (x.astype(np.float64) ** 2).sum(0)
            cnt[p] = cnt.get(p, 0) + len(x)
        outs.append(x)
    stats = {}
    if person_norm:
        for p in cnt:
            m = sums[p] / cnt[p]
            stats[p] = (m, np.sqrt(np.maximum(sq[p] / cnt[p] - m * m, 0)) + 1e-3)
    lens = np.array([len(x) for x in outs], np.int64)
    off = np.concatenate([[0], np.cumsum(lens)])
    data = np.zeros((off[-1], N_CHANNELS), np.float16)
    for i, x in enumerate(outs):
        if person_norm:
            m, s = stats[persons[i]]
            x = (x - m) / s
        data[off[i]:off[i + 1]] = x
    acts = np.clip(acts, 0, lens[:, None]).astype(np.int32)
    info = dict(S.info)
    info["pre_failed_samples"] = failed
    if person_norm:
        info["person_norm_stats"] = {p: {"mean": m.tolist(), "std": s.tolist()} for p, (m, s) in stats.items()}
    return SampleSet(data, off, S.y_soft, acts, S.meta, S.name, info)


@dataclass
class Bundle:
    spec: dict
    train: SampleSet
    val: SampleSet
    tests: dict
    norm: prep.Normalizer
    class_weights: np.ndarray
    info: dict
    ctx: dict = field(default_factory=dict)   # raw test sets, original clips, steps: for the calibration-data curve


def class_weights_from(S: SampleSet, mode: str = "balanced") -> np.ndarray:
    if mode in (None, "none", False):
        return np.ones(N_CLASSES, np.float32)
    mass = S.y_soft.sum(0).astype(np.float64)
    present = mass > 0
    w = np.zeros(N_CLASSES)
    w[present] = mass.sum() / (present.sum() * mass[present])
    w[~present] = 1.0
    return np.clip(w, 0.1, 10.0).astype(np.float32)


def data_key(spec: dict) -> str:
    keys = ["scheme", "fold", "train_categories", "calibration", "calib_clips", "pre", "norm", "subset", "max_train",
            "eval_max_samples", "data_seed", "class_weights"]
    return hashlib.md5(json.dumps({k: spec.get(k) for k in keys}, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _shared_groups(a: SampleSet, b: SampleSet) -> int:
    ga = {g for s in a.meta["groups"].values for g in s.split("|")}
    gb = {g for s in b.meta["groups"].values for g in s.split("|")}
    return len(ga & gb)


def leak_report(bundle_train: SampleSet, others: dict, scheme: str) -> dict:
    rep = {"shared_groups": {}, "shared_persons": {}}
    pt = set(bundle_train.meta["person"].values)
    for n, S in others.items():
        rep["shared_groups"][n] = _shared_groups(bundle_train, S)
        rep["shared_persons"][n] = sorted(pt & set(S.meta["person"].values))
    return rep


_BUNDLE = {}


def prepare(spec: dict, root: str, cache_dir: str | None = None, v3_module: str | None = None, verbose=True) -> Bundle:
    """Build everything a run needs for `spec`: selected sets, calibration, preprocessing, train-only normaliser."""
    key = data_key(spec) + "|" + root
    if key in _BUNDLE:
        return _BUNDLE[key]
    meta = read_meta(root)
    scheme = spec.get("scheme", "person_holdout")
    cats = resolve_categories(spec.get("train_categories", "orig+cons"))
    seed = int(spec.get("data_seed", 0))
    sub = spec.get("subset")
    ntr = spec.get("max_train")
    ntr = min([v for v in (sub, ntr) if v]) if (sub or ntr) else None
    nval = max(200, ntr // 4) if ntr else 20000
    ncap = int(spec.get("eval_max_samples") or 50000)
    nte = min(ncap, sub) if sub else ncap
    val_ok = ("valid",)
    sel, test_sel = {}, {}
    if scheme == "person_holdout":
        sel["train"] = select(meta, scheme, "train", cats, val_ok)
        sel["val"] = select(meta, scheme, "validation", cats, val_ok)
        test_sel["t1"] = select(meta, scheme, "test", ["original"], val_ok)
        test_sel["t2"] = select(meta, scheme, "test", None, val_ok)
    elif scheme == "default":
        sel["train"] = select(meta, scheme, "train", cats, val_ok)
        sel["val"] = select(meta, scheme, "validation", cats, val_ok)
        test_sel["t3o"] = select(meta, scheme, "test", ["original"], val_ok)
        test_sel["t3"] = select(meta, scheme, "test", None, val_ok)
    elif scheme == "group_holdout":
        k = int(spec.get("folds", 5))
        gh = group_holdout_indices(root, meta, cats, int(spec.get("fold", 0)), k)
        sel["train"], sel["val"] = gh["train"], gh["val"]
        gt = group_holdout_indices(root, meta, None, int(spec.get("fold", 0)), k)["test"]
        test_sel["tg2"] = gt
        test_sel["tg1"] = gt[(meta["category"].values[gt] == "original")]
    else:
        raise ValueError(f"unknown scheme {scheme!r}")
    sel["train"] = stratified_cap(meta, sel["train"], ntr, seed)
    sel["val"] = stratified_cap(meta, sel["val"], nval, seed)
    for k_ in test_sel:
        test_sel[k_] = stratified_cap(meta, test_sel[k_], nte, 0)
    if len(sel["train"]) == 0:
        raise ValueError(f"empty training set for scheme={scheme}, train_categories={cats}")

    raw = {"train": load_samples(root, meta, sel["train"], cache_dir, "train"),
           "val": load_samples(root, meta, sel["val"], cache_dir, "val")}
    for k_, idx in test_sel.items():
        raw[k_] = load_samples(root, meta, idx, cache_dir, k_)

    # calibration -----------------------------------------------------------------------------------------------
    cal = spec.get("calibration", "off")
    levels_full = levels_test = v3 = None
    cal_info = {"mode": cal}
    if cal == "affine":
        orig = _originals_by_person(root, meta, cache_dir)
        levels_full = calib.fit_person_levels(orig)
        levels_test = calib.fit_person_levels(orig, spec["calib_clips"], seed) if spec.get("calib_clips") else levels_full
        cal_info["calib_clips"] = spec.get("calib_clips")
        cal_info["persons"] = {p: v["n_clips"] for p, v in levels_test.items()}
    elif cal == "v3":
        mod = calib.load_v3(v3_module)
        v3 = mod.fit(_originals_by_person(root, meta, cache_dir))
    elif cal not in ("off", None):
        raise ValueError(f"calibration must be off|affine|v3 (got {cal!r})")

    steps, skipped = prep.plan_steps(spec.get("pre", ["raw"]))
    pn = spec.get("norm", "none") == "person"
    proc = {}
    for k_, S in raw.items():
        is_test = k_ not in ("train", "val")
        proc[k_] = process_set(S, steps, levels_test if is_test else levels_full, pn, v3)
        proc[k_].name = k_
    norm = prep.Normalizer(spec.get("norm", "none"))
    tr = proc["train"]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tr), min(len(tr), 3000), replace=False)
    frames = np.concatenate([tr.sample(i).astype(np.float32) for i in pick], 0)
    norm.fit(frames, "train")
    tests = {k_: v for k_, v in proc.items() if k_ not in ("train", "val")}
    info = {"scheme": scheme, "n_train": len(tr), "n_val": len(proc["val"]), "n_tests": {k_: len(v) for k_, v in tests.items()},
            "calibration": cal_info, "pre_effective": steps, "pre_skipped": skipped,
            "class_counts_train": {c: int((tr.y == i).sum()) for i, c in enumerate(CLASSES)},
            "leak": leak_report(tr, {"val": proc["val"], **tests}, scheme)}
    # hard guard: no group may sit on both sides of a split (windows are cut inside samples, so this is sufficient)
    for n_, c_ in info["leak"]["shared_groups"].items():
        if c_ and scheme in ("person_holdout", "default", "group_holdout"):
            raise AssertionError(f"LEAKAGE: {c_} source groups are shared between train and {n_} (scheme {scheme})")
    if scheme == "person_holdout":
        for n_, ps in info["leak"]["shared_persons"].items():
            if ps and n_ in ("t1", "t2", "val"):
                raise AssertionError(f"LEAKAGE: persons {ps} are in train and {n_} under person_holdout")
    b = Bundle(spec, tr, proc["val"], tests, norm, class_weights_from(tr, spec.get("class_weights", "balanced")), info,
               {"raw_tests": {k_: raw[k_] for k_ in tests}, "steps": steps, "person_norm": pn, "root": root, "meta": meta,
                "cache_dir": cache_dir, "calibration": cal})
    _BUNDLE.clear()
    _BUNDLE[key] = b
    return b
