"""Generate the synthetic EMG dataset, driven by configs/augmentation_config.yaml.

    python scripts/generate.py                        # everything in the config
    python scripts/generate.py --pilot 3000           # small run into _pilot/, to measure speed and size
    python scripts/generate.py --only noise_heavy     # one category
    python scripts/generate.py --resume               # (default) finished shards are skipped, nothing is redone

Sources never leave their split: a sample derived from several sources only combines sources of the SAME person and
the SAME split, so every sample inherits one split from its sources.  Mixes across people (multi_source category,
cross_person_fraction) are generated but marked split = "excluded".
No model is trained here.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import augment_lib as AL  # noqa: E402
from shardio import read_shard, sha256_file, write_shard  # noqa: E402

CODE_VERSION = hashlib.sha256(open(os.path.join(HERE, "augment_lib.py"), "rb").read()).hexdigest()[:12]


# ----------------------------------------------------------------------------- sources
class Pool:
    def __init__(self, cfg):
        sh = read_shard(os.path.join(ROOT, "dataset", "original", "shard_00000.npz"))
        meta = pd.read_parquet(os.path.join(ROOT, "metadata", "sources_metadata.parquet"))
        self.classes = json.load(open(os.path.join(ROOT, "configs", "classes.json"), encoding="utf-8"))["classes"]
        self.cidx = {c: i for i, c in enumerate(self.classes)}
        self.rest = self.cidx["REST"]
        self.src = []
        for i, r in meta.iterrows():
            a, b = int(sh["active"][i, 0]), int(sh["active"][i, 1])
            x = np.array(sh["data"][sh["offsets"][i]:sh["offsets"][i + 1]], dtype=np.float32)
            self.src.append(dict(id=r.source_id, x=x, a=a, b=b, lsoft=sh["label_soft"][i].astype(np.float32),
                                 label=r.label, person=r.person, split=r.split, split2=r.split_person_holdout,
                                 group=r.group))
        ex = set(cfg["sources"].get("exclude_labels") or [])
        self.src = [s for s in self.src if s["label"] not in ex]
        self.by_pool = defaultdict(list)       # (person, split) -> indices
        for i, s in enumerate(self.src):
            self.by_pool[(s["person"], s["split"])].append(i)
        self.persons = sorted({s["person"] for s in self.src})

    def weights(self, idxs, label_w):
        w = np.array([label_w.get(self.src[i]["label"], 1.0) for i in idxs], float)
        return w / w.sum()


# ----------------------------------------------------------------------------- one sample
def pick_pool_key(rng, pool, label_w):
    keys = list(pool.by_pool)
    cnt = np.array([sum(label_w.get(pool.src[i]["label"], 1.0) for i in pool.by_pool[k]) for k in keys], float)
    return keys[int(rng.choice(len(keys), p=cnt / cnt.sum()))]


def draw(rng, pool, idxs, label_w, k, replace=False, label=None, differing=False):
    cand = [i for i in idxs if label is None or pool.src[i]["label"] == label]
    if len(cand) < (1 if replace else k):
        return None
    w = pool.weights(cand, label_w)
    return list(rng.choice(cand, size=k, replace=replace, p=w))


def apply_unary(rng, x, a, b, names, p, applied):
    ret = 1.0
    for nm in names:
        pj = float(np.clip(p * rng.uniform(0.7, 1.15), 0, 1))
        x, a, b, prm = AL.UNARY[nm](rng, x, a, b, pj)
        ret *= float(prm.get("active_retained", 1.0))
        applied.append({"op": nm, "intensity": round(pj, 3), "params": prm})
    return x, a, b, ret


def make_sample(rng, pool, cfg, cat, ccfg, label_w, conf_pairs):
    """returns a candidate dict or None when the draw cannot be made"""
    kind = ccfg["pipeline"]
    plo, phi = ccfg["intensity"]
    p = float(rng.uniform(plo, phi))
    applied, segments = [], None
    label_type, flags = "single", {}
    cross = False
    key = pick_pool_key(rng, pool, label_w)
    idxs = pool.by_pool[key]
    srcs_idx = []
    L = None

    def S(i):
        return pool.src[i]

    # ---- the base (multi-source) step
    multi_name = None
    if kind == "multi" or (kind == "mixed" and rng.random() < ccfg.get("multi_probability", 0.5)) or kind == "style":
        multi_name = str(rng.choice(ccfg["multi"]))
    if kind == "unary" and ccfg.get("multi_optional") and rng.random() < 0.25:
        multi_name = str(rng.choice(ccfg["multi_optional"]))

    if kind == "counterfactual":
        op = str(rng.choice(ccfg["ops"]))
        i = draw(rng, pool, idxs, label_w, 1)
        if i is None:
            return None
        s = S(i[0])
        x, a, b = s["x"].copy(), s["a"], s["b"]
        srcs_idx = [i[0]]
        ret = 1.0
        if op == "cf_speed":
            x, a, b, prm = AL.time_stretch(rng, x, a, b, p)
            changed = {"speed": prm["rate"]}
        elif op == "cf_amplitude":
            x, a, b, prm = AL.gain_global(rng, x, a, b, p)
            changed = {"amplitude": prm["scale"]}
        elif op == "cf_timing":
            x, a, b, prm = AL.delay(rng, x, a, b, p)
            changed = {"timing_shift_frames": prm["frames"]}
        elif op == "cf_partial":
            x, a, b, prm = AL.crop(rng, x, a, b, p)
            changed = {"extent": prm["keep_fraction"]}
            ret = float(prm.get("active_retained", 1.0))
        elif op == "cf_spatial_position":
            x, a, b, prm = AL.ch_roll_frac(rng, x, a, b, p)
            changed = {"spatial_position_pods": prm["shift_pods"]}
        elif op == "cf_one_channel":
            c = int(rng.integers(0, 8))
            g = float(np.clip(np.exp(rng.normal(0, 0.15 + 0.6 * p)), 0.3, 3.0))
            x[:, c] *= g
            prm = {"channel": c, "scale": round(g, 4)}
            changed = {"one_channel_gain": prm}
        else:
            x, a, b, prm = AL.traj_spline_deform(rng, x, a, b, p)
            changed = {"trajectory_log_sigma": prm["log_sigma"]}
        applied.append({"op": op, "intensity": round(p, 3), "params": prm})
        flags["is_counterfactual"] = True
        flags["changed_factor"] = json.dumps(changed)
        lsoft = s["lsoft"].copy()
        return finish(pool, x, a, b, lsoft, srcs_idx, applied, "single", flags, ret, cat, p, False, None)

    if kind == "hard_negative":
        op = str(rng.choice(ccfg["ops"]))
        flags["is_hard_negative"] = True
        if op == "hn_morph_confusable":
            pr = conf_pairs[int(rng.integers(0, len(conf_pairs)))]
            if rng.random() < 0.5:
                pr = pr[::-1]
            ia = draw(rng, pool, idxs, label_w, 1, label=pr[0])
            ib = draw(rng, pool, idxs, label_w, 1, label=pr[1])
            if ia is None or ib is None:
                return None
            srcs = [S(ia[0]), S(ib[0])]
            lam = float(rng.uniform(0.35, 0.65))
            r = AL.morph_linear(rng, srcs, p, curve=str(rng.choice(["linear", "smoothstep"])), lam=lam)
            applied.append({"op": op, "intensity": round(p, 3), "params": r["params"]})
            flags["weights_heuristic"] = False
            return finish(pool, r["x"], r["a"], r["b"], r["lsoft"], [ia[0], ib[0]], applied, "ambiguous", flags, 1.0,
                          cat, p, False, r["segments"])
        i = draw(rng, pool, idxs, label_w, 1)
        if i is None:
            return None
        s = S(i[0])
        x, a, b = s["x"].copy(), s["a"], s["b"]
        ra = x[:3].mean(0)
        lsoft = s["lsoft"].copy()
        if s["label"] == "REST":                      # a hard negative of REST: rest with a motion artefact
            x, a, b, prm = AL.noise_artifact_bursts(rng, x, a, b, min(1.0, p + 0.3))
            applied.append({"op": op + "_rest_artifact", "intensity": round(p, 3), "params": prm})
            return finish(pool, x, a, b, lsoft, [i[0]], applied, "single", flags, 1.0, cat, p, False, None)
        la = max(b - a, 4)
        if op == "hn_partial":
            f = float(rng.uniform(0.15, 0.6))
            x2 = x[: max(8, int(a + f * la))]
            w = f
            prm = {"onset_fraction": round(f, 3)}
            a2, b2 = a, min(len(x2), int(a + f * la))
        elif op == "hn_incomplete":
            f = float(rng.uniform(0.15, 0.6))
            st = int(a + (1 - f) * la)
            x2 = x[max(0, st - 4):]
            w = f
            prm = {"tail_fraction": round(f, 3)}
            a2, b2 = 4, len(x2)
        elif op == "hn_weak":
            f = float(rng.uniform(0.1, 0.5))
            x2 = ra + (x - ra) * f
            w = f
            prm = {"strength": round(f, 3)}
            a2, b2 = a, b
        else:                                          # hn_noisy_distorted
            x2, a2, b2, p1 = AL.noise_gauss(rng, x, a, b, min(1.0, p + 0.3))
            x2, a2, b2, p2 = AL.noise_multiscale(rng, x2, a2, b2, p)
            x2, a2, b2, p3 = AL.dtw_warp(rng, x2, a2, b2, p)
            w = 1.0
            prm = {"noise": p1, "multiscale": p2, "warp": p3}
            sig = p1["sigma_counts"] + p2["sigma_counts"]
            snr = (AL.amp_of(x, a, b) - float(ra.mean())) / max(sig, 1e-3)
            prm["snr"] = round(snr, 2)
            if snr < 3:
                w = 0.6
        lsoft = w * s["lsoft"] + (1 - w) * np.eye(len(s["lsoft"]), dtype=np.float32)[pool.rest]
        applied.append({"op": op, "intensity": round(p, 3), "params": prm})
        flags["weights_heuristic"] = bool(w < 1.0)
        return finish(pool, x2, a2, b2, lsoft.astype(np.float32), [i[0]], applied, "ambiguous" if w < 1.0 else "single",
                      flags, 1.0, cat, p, False, None)

    # ---- base step
    if multi_name:
        n = AL.N_SOURCES.get(multi_name, 2)
        cross = False
        if cat == "multi_source" and rng.random() < ccfg.get("cross_person_fraction", 0.0):
            cross = True
            pa = pool.persons[int(rng.integers(len(pool.persons)))]
            others = [q for q in pool.persons if q != pa]
            allidx = [i for k, v in pool.by_pool.items() if k[0] == pa for i in v]
            i0 = draw(rng, pool, allidx, label_w, 1)
            rest_idx = [i for k, v in pool.by_pool.items() if k[0] in others for i in v]
            i1 = draw(rng, pool, rest_idx, label_w, n - 1, replace=n - 1 > len(rest_idx))
            if i0 is None or i1 is None:
                return None
            ids = i0 + i1
        elif multi_name in AL.SAME_CLASS:
            i0 = draw(rng, pool, idxs, label_w, 1)
            if i0 is None:
                return None
            i1 = draw(rng, pool, [i for i in idxs if i != i0[0]], label_w, 1, label=S(i0[0])["label"])
            if i1 is None:
                return None
            ids = i0 + i1
        elif multi_name in AL.SINGLE:
            ids = draw(rng, pool, idxs, label_w, 1)
            if ids is None:
                return None
        else:
            ids = draw(rng, pool, idxs, label_w, n)
            if ids is None:
                return None
            if multi_name in ("morph_linear", "morph_curve", "morph_partial", "morph_continuous", "mixup", "morph_multi") \
                    and len({S(i)["label"] for i in ids}) < 2 and rng.random() < 0.8:
                return None                            # morphing a class into itself is rarely informative
        srcs = [S(i) for i in ids]
        srcs_idx = list(ids)
        r = AL.MULTI[multi_name](rng, srcs, p)
        x, a, b, lsoft = r["x"], r["a"], r["b"], r["lsoft"]
        label_type = r["label_type"]
        segments = r["segments"]
        applied.append({"op": multi_name, "intensity": round(p, 3), "params": r["params"]})
        ret = 1.0
    else:
        w = pool.weights(idxs, label_w) if False else None
        ids = draw(rng, pool, idxs, label_w, 1)
        if ids is None:
            return None
        s = S(ids[0])
        x, a, b = s["x"].copy(), s["a"], s["b"]
        lsoft = s["lsoft"].copy()
        srcs_idx = list(ids)
        ret = 1.0

    # ---- unary steps
    lo, hi = ccfg.get("n_transforms", [0, 0])
    k = int(rng.integers(lo, hi + 1)) if kind != "style" else int(rng.integers(lo, hi + 1))
    if kind in ("unary", "mixed") and not multi_name:
        k = max(k, 1)
    names = list(rng.choice(ccfg["pool"], size=min(k, len(ccfg["pool"])), replace=False)) if k > 0 else []
    if cat == "noise_heavy" and names and rng.random() < 0.5 and "noise_lf" not in names:
        names[0] = "noise_lf" if rng.random() < 0.5 else "noise_artifact_bursts"   # emphasise arm swing artefacts
    x, a, b, ret2 = apply_unary(rng, x, a, b, names, p, applied)
    ret *= ret2
    return finish(pool, x, a, b, lsoft, srcs_idx, applied, label_type, flags, ret, cat, p, cross, segments)


def finish(pool, x, a, b, lsoft, srcs_idx, applied, label_type, flags, retained, cat, p, cross, segments):
    ops = [t["op"] for t in applied]
    invalid = cat == "invalid_samples" or any(o in AL.CORRUPTING for o in ops)
    unverified = any(o in AL.UNVERIFIED for o in ops)
    x = np.asarray(x, np.float32)
    if len(x) > 600:
        s = int(max(0, min(a, len(x) - 600)))
        x = x[s:s + 600]
        a, b = max(0, a - s), min(600, b - s)
    if not invalid:
        x = np.clip(x, 0.0, 2047.0)
    lsoft = np.asarray(lsoft, np.float32)
    if retained < 0.6 and label_type == "single":
        lsoft = retained * lsoft + (1 - retained) * np.eye(len(lsoft), dtype=np.float32)[pool.rest]
        label_type = "ambiguous"
        flags["weights_heuristic"] = True
    a = int(max(0, min(a, len(x) - 2)))
    b = int(max(a + 2, min(b, len(x))))
    return dict(x=x, a=a, b=b, lsoft=lsoft, srcs=srcs_idx, applied=applied, label_type=label_type, flags=flags,
                invalid=invalid, unverified=unverified, cross=cross, intensity=p, segments=segments)


# ----------------------------------------------------------------------------- quality control
def signature(x, bin_):
    y = np.nan_to_num(x, nan=0.0, posinf=1e4, neginf=0.0)
    z = AL.tn(y, 12)
    q = np.round(np.log1p(np.clip(z, 0, 1e5)) / bin_).astype(np.int16)
    return int.from_bytes(hashlib.blake2b(q.tobytes() + len(x).to_bytes(2, "little"), digest_size=8).digest(), "little")


def qc(c, pool, cfg, cat, sigs):
    x, a, b = c["x"], c["a"], c["b"]
    q = cfg["quality_control"]
    min_dist = q.get("min_rel_dist_to_source") or {}
    fails = []
    if x.ndim != 2 or x.shape[1] != 8:
        return ["bad_shape"]
    T = len(x)
    if T < cfg["min_len_frames"]:
        fails.append("too_short")
    if T > cfg["max_len_frames"]:
        fails.append("too_long")
    allow_nan = cat in ("partial_gestures", "invalid_samples") or any(o in AL.MISSING_MAKERS for o in
                                                                       [t["op"] for t in c["applied"]])
    nanf = float(np.isnan(x).mean())
    if np.isinf(x).any() and not c["invalid"]:
        fails.append("infinite")
    if nanf > 0 and not allow_nan:
        fails.append("unexpected_nan")
    if nanf > q["max_nan_fraction_partial"]:
        fails.append("too_much_missing")
    if not c["invalid"]:
        if np.nanmax(np.where(np.isnan(x), 0, x)) > cfg["value_range"][1] + 1e-3 or np.nanmin(np.where(np.isnan(x), 0, x)) < -1e-3:
            fails.append("out_of_range")
        if np.nanstd(x) < q["min_std"]:
            fails.append("flat_signal")
    if not (0 <= a < b <= T):
        fails.append("bad_active_span")
    ls = c["lsoft"]
    if not np.isfinite(ls).all() or abs(float(ls.sum()) - 1.0) > 2e-3:
        fails.append("bad_label_weights")
    if fails:
        return fails
    # trivial variant of its single source
    if len(c["srcs"]) == 1 and not c["invalid"]:
        s = pool.src[c["srcs"][0]]
        thr = float(min_dist.get(cat, q["trivial_variant_rel_l2"]))
        u, v = AL.tn(np.nan_to_num(x), 200), AL.tn(s["x"], 200)
        d = float(np.linalg.norm(u - v) / max(np.linalg.norm(v), 1e-6))
        c["dist_to_source"] = d
        if d < thr:
            return ["trivial_variant"]
    sg = signature(x, q["near_duplicate_log_bin"])
    if sg in sigs:
        return ["near_duplicate"]
    c["sig"] = sg
    return []


def realism(c, cat, ncount):
    if c["invalid"]:
        return "invalid", "invalid"
    if c["unverified"]:
        return "ambiguous", "unverified"
    if c["label_type"] in ("hybrid", "multi"):
        return "hybrid", "valid"
    if c["label_type"] == "ambiguous":
        return "ambiguous", "ambiguous"
    if c["intensity"] >= 0.5 or ncount >= 3 or cat in ("noise_heavy", "aggressive"):
        return "aggressive", "valid"
    return "realistic", "valid"


# ----------------------------------------------------------------------------- run
def estimate_storage(cfg, pool):
    avg = float(np.mean([len(s["x"]) for s in pool.src]))
    n = cfg["total_target"]
    raw = n * avg * 8 * 2
    return dict(avg_frames=avg, samples=n, data_uncompressed_gb=raw / 1e9, data_compressed_gb_est=raw * 0.55 / 1e9,
                metadata_gb_est=n * 450 / 1e9)


def run(cfg, workdir, only=None, resume=True, total_override=None):
    pool = Pool(cfg)
    if total_override:
        cfg = dict(cfg, total_target=int(total_override))
    est = estimate_storage(cfg, pool)
    print("storage estimate:", json.dumps({k: round(v, 2) for k, v in est.items()}))
    budget = cfg["storage_budget_gb"]
    tot_est = est["data_compressed_gb_est"] + est["metadata_gb_est"]
    if tot_est > budget:
        print(f"ABORT: estimate {tot_est:.1f} GB exceeds storage_budget_gb {budget}")
        sys.exit(2)
    free = __import__("shutil").disk_usage(workdir).free / 1e9
    if tot_est * 2.5 > free:
        print(f"ABORT: need about {tot_est*2.5:.1f} GB (dataset + package copy + archives), free {free:.1f} GB")
        sys.exit(2)
    cats = {k: v for k, v in cfg["categories"].items() if v.get("share", 0) > 0 and (only is None or k == only)}
    assert abs(sum(v["share"] for v in cfg["categories"].values()) - 1.0) < 1e-6, "category shares must sum to 1"
    os.makedirs(os.path.join(workdir, "dataset"), exist_ok=True)
    mdir = os.path.join(workdir, "metadata", "shards")
    sdir = os.path.join(workdir, "metadata", "sigs")
    rdir = os.path.join(workdir, "reports", "rejected")
    for d in (mdir, sdir, rdir):
        os.makedirs(d, exist_ok=True)
    sigs = set()
    for f in os.listdir(sdir):                                    # signatures of everything already generated
        sigs.update(int(v) for v in np.load(os.path.join(sdir, f)))
    conf = [tuple(p) for p in cfg["confusable_pairs"] if p[0] in pool.cidx and p[1] in pool.cidx]
    gseed = cfg["seed"]
    glabel_w = cfg["sources"].get("source_weights") or {}
    t_all = time.time()
    summary = {}
    for ci, (cat, ccfg) in enumerate(cats.items()):
        n_cat = int(round(cfg["total_target"] * ccfg["share"]))
        n_shards = int(np.ceil(n_cat / cfg["shard_size"]))
        label_w = dict(glabel_w, **(ccfg.get("source_weights") or {}))
        os.makedirs(os.path.join(workdir, "dataset", cat), exist_ok=True)
        for sh in range(n_shards):
            want = min(cfg["shard_size"], n_cat - sh * cfg["shard_size"])
            tag = f"{cat}_{sh:05d}"
            done = os.path.join(mdir, tag + ".done.json")
            if resume and os.path.exists(done):
                continue
            t0 = time.time()
            ids, xs, lsoft, act, rows = [], [], [], [], []
            rej = Counter()
            rejlog = []
            new_sigs = []
            draws = 0
            iso = datetime.now().isoformat(timespec="seconds")
            while len(xs) < want and draws < want * cfg["max_attempts_factor"]:
                draws += 1
                rng = np.random.default_rng([gseed, ci + 1, sh, draws])
                try:
                    c = make_sample(rng, pool, cfg, cat, ccfg, label_w, conf)
                except Exception as e:                       # a transform failing is a rejection, never silent
                    rej["exception:" + type(e).__name__] += 1
                    rejlog.append({"draw": draws, "reason": "exception", "detail": repr(e)[:200]})
                    continue
                if c is None:
                    rej["no_valid_source_combination"] += 1
                    continue
                fails = qc(c, pool, cfg, cat, sigs)
                if fails:
                    for f_ in fails:
                        rej[f_] += 1
                    rejlog.append({"draw": draws, "reason": fails, "ops": [t["op"] for t in c["applied"]]})
                    continue
                sigs.add(c["sig"])
                new_sigs.append(c["sig"])
                idx = len(xs)
                sid = f"{cat[:4]}-{sh:05d}-{idx:05d}"
                srcs = [pool.src[i] for i in c["srcs"]]
                persons = sorted({s["person"] for s in srcs})
                if c["cross"] or cat == "invalid_samples" or len(persons) > 1:
                    sp1 = sp2 = "excluded"
                else:
                    sp1 = srcs[0]["split"]
                    sp2 = srcs[0]["split2"]
                    assert all(s["split"] == sp1 for s in srcs), "split mix"
                ncount = len(c["applied"])
                real, valid = realism(c, cat, ncount)
                ls = c["lsoft"]
                top = int(np.argmax(ls))
                nz = {pool.classes[j]: round(float(ls[j]), 4) for j in range(len(ls)) if ls[j] > 0.005}
                ops = [t["op"] for t in c["applied"]]
                f = c["flags"]
                rows.append(dict(
                    sample_id=sid, category=cat, split=sp1, split_person_holdout=sp2, person=",".join(persons),
                    source_ids=json.dumps([s["id"] for s in srcs]), source_labels=json.dumps([s["label"] for s in srcs]),
                    source_groups=json.dumps(sorted({s["group"] for s in srcs})),
                    primary_label=pool.classes[top], label_weights=json.dumps(nz), label_type=c["label_type"],
                    validity=valid, realism=real, use_for_supervised=bool(valid == "valid" and sp1 != "excluded"),
                    n_transforms=ncount, transforms=json.dumps(c["applied"], separators=(",", ":")),
                    segments=json.dumps(c["segments"]) if c["segments"] is not None else "",
                    intensity=round(float(c["intensity"]), 4), dist_to_source=round(float(c.get("dist_to_source", -1)), 4), length=int(len(c["x"])),
                    active_start=int(c["a"]), active_end=int(c["b"]),
                    has_missing=bool(np.isnan(c["x"]).any()),
                    is_hybrid=c["label_type"] == "hybrid", is_counterfactual=bool(f.get("is_counterfactual", False)),
                    is_hard_negative=bool(f.get("is_hard_negative", False)),
                    changed_factor=f.get("changed_factor", ""), weights_heuristic=bool(f.get("weights_heuristic", False)),
                    cross_person=bool(c["cross"]), qc_status="pass", qc_flags="",
                    seed=f"{gseed}-{ci + 1}-{sh}-{draws}", generated_iso=iso, code_version=CODE_VERSION,
                    shard=f"dataset/{cat}/shard_{sh:05d}.npz", row=idx, fs_hz=cfg["fs_hz"]))
                ids.append(sid)
                xs.append(c["x"])
                lsoft.append(ls)
                act.append([c["a"], c["b"]])
            shard_path = os.path.join(workdir, "dataset", cat, f"shard_{sh:05d}.npz")
            write_shard(shard_path, ids, xs, lsoft, act, cfg["output"]["dtype"])
            pd.DataFrame(rows).to_parquet(os.path.join(mdir, tag + ".parquet"), index=False)
            np.save(os.path.join(sdir, tag + ".npy"), np.array(new_sigs, dtype=np.uint64))
            if rejlog:
                with gzip.open(os.path.join(rdir, tag + ".jsonl.gz"), "wt", encoding="utf-8") as fh:
                    for r_ in rejlog:
                        fh.write(json.dumps(r_) + "\n")
            json.dump(dict(category=cat, shard=sh, wanted=want, produced=len(xs), draws=draws, rejected=dict(rej),
                           sha256=sha256_file(shard_path), bytes=os.path.getsize(shard_path),
                           seconds=round(time.time() - t0, 1), code_version=CODE_VERSION),
                      open(done, "w", encoding="utf-8"))
            summary.setdefault(cat, Counter())
            summary[cat]["produced"] += len(xs)
            summary[cat]["draws"] += draws
            print(f"[{cat} {sh + 1}/{n_shards}] {len(xs)}/{want}  draws {draws}  rejected {dict(rej)}  "
                  f"{time.time() - t0:.1f}s  total {time.time() - t_all:.0f}s", flush=True)
            if len(xs) < want:
                print(f"  !! shard short: {len(xs)} of {want} (see rejected log); NOT padded", flush=True)
    print("done in", round(time.time() - t_all), "s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "augmentation_config.yaml"))
    ap.add_argument("--pilot", type=int, default=0, help="generate this many samples into _pilot/ instead")
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--workdir", default=None, help="write here instead of next to the scripts (e.g. to reproduce from the package)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    work = os.path.abspath(a.workdir) if a.workdir else ROOT
    os.makedirs(work, exist_ok=True)
    if a.pilot:
        work = os.path.join(work, "_pilot")
        os.makedirs(work, exist_ok=True)
    run(cfg, work, only=a.only, resume=not a.no_resume, total_override=a.pilot or None)


if __name__ == "__main__":
    main()
