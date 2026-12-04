"""
Calibration V2 -- "supervised" per-wearer calibration. Qt-free, torch-free.

V1 (emg_app/calibration.py) measures ONE hold per gesture and sets each channel's reference to
the MAX over gestures of that hold's 95th percentile. That is a single extreme statistic of a
single hold: one wearer's CH3 reference ranged 174..1015 counts across sweeps, and the models read
calibrated per-channel levels, so a bad sweep means wrong gestures.

V2 asks for each gesture N times (3-5), and uses the WHOLE time course of every hold:

  stage A  (closed form, ~50 ms)   robust levels. For every hold take the median over its steady
           part (first 0.5 s and last 0.3 s skipped: onset and release say nothing about the
           level). The training data gives, per gesture and channel, the calibrated level a model
           expects (`class_templates`). The reference of channel c is the robust (weighted median
           over gestures) value that maps the wearer's measured levels onto those templates:
               y_gc = target * (m_gc - rest_c) / (ref_c - rest_c)  ~=  T_gc
           A single spike or a single odd hold cannot move a median.
  stage B  (~15-35 s)   refinement against the models actually in use. Every steady window of
           every hold is a labelled example (we KNOW which gesture was cued). The objective is the
           class-balanced negative log-likelihood of the correct class under the deployed
           classifier(s) -- every small part of every hold counts, not just its peak. Searched
           by coordinate descent on per-channel log-gains around the stage-A solution, penalised
           for leaving it (few reps => overfitting is the danger) and clamped to 0.5x..2x.
  gate     leave-one-hold-out: refit without one hold of each gesture and score the held-out
           holds, for V2 and for V1 built from the same data. V2 is offered only if it is at
           least as good and the solution is sane; otherwise V1's numbers are used and the reason
           is reported. The record is the SAME shape as V1's (rest[], reference[]), so every
           consumer (training, LivePredictor, NN worker) keeps working; only metadata is added.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from emg_app import config as cfg
from emg_app.calibration import calibration_record
from emg_app.features import nominal_rate, resample_uniform
from emg_app.signal_processing import bandpass_filter

MODEL_FS = 60.0
SKIP_START_S = 0.5
SKIP_END_S = 0.3
STRIDE_S = 0.12
CLAMP = (0.5, 2.0)            # stage B may move a channel's (ref - rest) by this factor at most
PROB_CLIP = 0.02
REST_WEIGHT = 1.5             # a false gesture costs more than a missed one when driving a robot
TEMPLATE_CACHE = "class_templates.json"


# ------------------------------------------------------------------------------ windows
@dataclass
class Prepared:
    W: np.ndarray                     # (N, win, 8) float32, device counts @ MODEL_FS
    y: np.ndarray                     # (N,) str label
    hold: np.ndarray                  # (N,) int hold id
    rest: np.ndarray                  # (8,) median of REST
    medians: Dict[str, List[np.ndarray]] = field(default_factory=dict)   # label -> per hold (8,)
    p95: Dict[str, List[np.ndarray]] = field(default_factory=dict)       # label -> per hold (8,)
    window_s: float = 1.0

    @property
    def n_holds(self):
        return int(self.hold.max()) + 1 if self.hold.size else 0


def _cut(emg, t, window_s, skip_start=SKIP_START_S, skip_end=SKIP_END_S, stride_s=STRIDE_S):
    emg = np.asarray(emg, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if emg.shape[0] < 8:
        return np.empty((0, int(round(window_s * MODEL_FS)), emg.shape[1] if emg.ndim == 2 else 8),
                        dtype=np.float32), emg[:0]
    t = t - t[0]
    keep = (t >= skip_start) & (t <= t[-1] - skip_end)
    if keep.sum() < 8:
        keep = np.ones_like(keep)
    e, tt = emg[keep], t[keep]
    n = max(4, int(round((tt[-1] - tt[0]) * MODEL_FS)))
    blk = resample_uniform(e, tt, max(n, int(round(window_s * MODEL_FS)))).astype(np.float32)
    win = int(round(window_s * MODEL_FS))
    step = max(1, int(round(stride_s * MODEL_FS)))
    idx = range(0, blk.shape[0] - win + 1, step)
    return (np.stack([blk[i:i + win] for i in idx]) if len(idx) else
            np.empty((0, win, blk.shape[1]), dtype=np.float32)), e


def prepare(rest_block, holds: Dict[str, List[tuple]], window_s=1.0) -> Prepared:
    """rest_block: (n,8) raw counts. holds: label -> [(emg, t), ...] one entry per repetition."""
    rest_block = np.asarray(rest_block, dtype=np.float64)
    rest = np.median(rest_block, axis=0)
    Ws, ys, hs = [], [], []
    med: Dict[str, List[np.ndarray]] = {}
    p95: Dict[str, List[np.ndarray]] = {}
    hid = 0
    for lab, reps in holds.items():
        for emg, t in reps:
            W, steady = _cut(emg, t, window_s)
            if len(W) == 0:
                continue
            Ws.append(W)
            ys += [lab] * len(W)
            hs += [hid] * len(W)
            med.setdefault(lab, []).append(np.median(steady, axis=0))
            p95.setdefault(lab, []).append(np.percentile(np.asarray(emg, float), 95, axis=0))
            hid += 1
    # REST windows from the REST capture (whole thing: there is no onset to skip)
    t_rest = np.arange(len(rest_block)) / float(nominal_rate())
    Wr, _ = _cut(rest_block, t_rest, window_s, 0.2, 0.1)
    if len(Wr):
        Ws.append(Wr)
        ys += ["REST"] * len(Wr)
        hs += [hid] * len(Wr)
    if not Ws:
        raise ValueError("no usable holds")
    return Prepared(np.concatenate(Ws), np.asarray(ys, dtype=object), np.asarray(hs),
                    rest, med, p95, window_s)


# ------------------------------------------------------------------------------ features (batch)
def level_features_batch(W, rest, ref, target=None):
    """(N,win,8) raw -> (N,50) 'level' features of the affine-calibrated, bandpassed windows.
    Identical to model_feature_vector(window,'bandpass','level',False,fs,cal) per window
    (checked in tests/test_calibration_v2.py), but ONE filter call for the whole batch."""
    target = float(cfg.CALIBRATION_TARGET_LEVEL if target is None else target)
    W = np.asarray(W, dtype=np.float64)
    scale = np.maximum(np.asarray(ref, float) - np.asarray(rest, float), 1.0)
    X = np.maximum((W - np.asarray(rest, float)) * (target / scale), 0.0)       # (N,win,8)
    N, n, c = X.shape
    flat = X.transpose(1, 0, 2).reshape(n, N * c)
    flat = bandpass_filter(flat, MODEL_FS)
    X = flat.reshape(n, N, c).transpose(1, 0, 2)
    mag = np.abs(X)
    mean = mag.mean(1)
    median = np.median(mag, axis=1)
    p90 = np.percentile(mag, 90, axis=1)
    std = mag.std(1)
    total = mean.sum(1, keepdims=True)
    share = np.where(total > 0, mean / np.maximum(total, 1e-12), 1.0 / c)
    log_mean = np.log1p(mean)
    total_log = np.log1p(total[:, 0])
    mm = mean.mean(1)
    focality = np.where(mm > 0, mean.max(1) / np.maximum(mm, 1e-12), 0.0)
    return np.concatenate([mean, median, p90, std, share, log_mean,
                           total_log[:, None], focality[:, None]], axis=1).astype(np.float32)


# ------------------------------------------------------------------------------ templates
def class_templates(root: str, refresh=False) -> Dict[str, List[float]]:
    """{gesture: [calibrated channel level]} the training people produced (median over windows of
    the per-window channel mean, on each person's DERIVED calibration). Cached by dataset digest."""
    from emg_app.dataset import dataset_fingerprint, load_dataset
    from emg_app.calibration import (calibration_from_recordings, resolve_calibration,
                                     apply_calibration)
    try:
        digest = str(dataset_fingerprint(root).get("uid_digest") or "")
    except Exception:
        digest = ""
    path = os.path.join(root, TEMPLATE_CACHE)
    if not refresh and digest and os.path.exists(path):
        try:
            d = json.load(open(path, encoding="utf-8"))
            if d.get("digest") == digest and d.get("templates"):
                return d["templates"]
        except (OSError, ValueError):
            pass
    out = templates_from_recordings(load_dataset(root, stage="prefer_trimmed"))
    if digest and out and os.path.isdir(root):
        try:
            tmp = path + ".partial"
            json.dump({"digest": digest, "templates": out}, open(tmp, "w", encoding="utf-8"))
            os.replace(tmp, path)
        except OSError:
            pass
    return out


def templates_from_recordings(recs, exclude=()) -> Dict[str, List[float]]:
    """Per gesture: median over recordings of the calibrated per-channel median level, each
    person on their DERIVED calibration. `exclude` = people left out (honest benchmarks)."""
    from emg_app.calibration import (calibration_from_recordings, resolve_calibration,
                                     apply_calibration)
    per: Dict[str, List[np.ndarray]] = {}
    for person in sorted({r.person_id for r in recs} - set(exclude)):
        rp = [r for r in recs if r.person_id == person]
        derived = calibration_from_recordings(recs, person)
        cal = resolve_calibration(derived, "affine") if derived else None
        if cal is None:
            continue
        for r in rp:
            a, b = int(r.label_start_index), int(r.label_end_index)
            if b - a < 16:
                continue
            blk = apply_calibration(np.asarray(r.emg[a:b], float), cal)
            per.setdefault(r.label, []).append(np.median(blk, axis=0))
    return {g: np.median(np.vstack(v), axis=0).tolist() for g, v in per.items()}


# ------------------------------------------------------------------------------ stage A
def _wmedian(values, weights):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    o = np.argsort(values)
    cw = np.cumsum(weights[o])
    return float(values[o][np.searchsorted(cw, cw[-1] / 2.0)])


def stage_a(prep: Prepared, templates: Dict[str, List[float]], target=None):
    """Closed-form reference from robust steady levels and the training templates -> ref (8,)."""
    target = float(cfg.CALIBRATION_TARGET_LEVEL if target is None else target)
    rest = prep.rest
    ref = np.zeros(8)
    used = [g for g in prep.medians if g in templates]
    for c in range(8):
        ratios, w = [], []
        for g in used:
            T = float(templates[g][c])
            if T < 0.05 * target:                     # channel silent for this gesture: no info
                continue
            u = float(np.median([m[c] for m in prep.medians[g]]) - rest[c])
            if u <= 0:
                continue
            ratios.append(target * u / T)             # (ref - rest) that would make y == T
            w.append(T)
        ref[c] = rest[c] + (_wmedian(ratios, w) if ratios else 0.0)
    return ref


def stage_v1(prep: Prepared):
    """V1 from the same holds: max over gestures of the p95 (per hold, then median over holds)."""
    ref = np.max([np.median(np.vstack(v), axis=0) for v in prep.p95.values()], axis=0)
    return ref


def _sane(ref, rest):
    """Keep every channel strictly above rest by a margin; validate_calibration refuses otherwise."""
    ref = np.asarray(ref, float).copy()
    return np.maximum(ref, rest + 20.0)


# ------------------------------------------------------------------------------ scoring
class Scorer:
    """Wraps the deployed classifier(s): features -> probabilities over `labels`."""

    def __init__(self, predict_proba: Callable[[np.ndarray], np.ndarray], labels: List[str],
                 adapt: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        self.predict_proba, self.labels, self.adapt = predict_proba, list(labels), adapt

    def probs(self, F):
        if self.adapt is not None:
            F = self.adapt(F)
        return np.asarray(self.predict_proba(F), dtype=float)

    def probs_for(self, W, rest, ref):
        """raw windows + candidate calibration -> probabilities (features are rebuilt)."""
        return self.probs(level_features_batch(W, rest, ref))


class JointScorer:
    """Several classifiers (e.g. the ML vote AND the neural net) as one objective: the weighted
    mean of their probabilities, aligned to the first one's label order."""

    def __init__(self, scorers, weights=None):
        self.scorers = list(scorers)
        self.weights = np.asarray(weights if weights is not None else [1.0] * len(self.scorers), float)
        self.weights = self.weights / self.weights.sum()
        self.labels = list(self.scorers[0].labels)

    def probs_for(self, W, rest, ref):
        out = 0.0
        for w, sc in zip(self.weights, self.scorers):
            P = sc.probs_for(W, rest, ref)
            if sc.labels != self.labels:                     # align by name
                idx = [sc.labels.index(l) if l in sc.labels else -1 for l in self.labels]
                P = np.stack([P[:, i] if i >= 0 else np.zeros(len(P)) for i in idx], axis=1)
            out = out + w * P
        return out

    def close(self):
        for sc in self.scorers:
            if hasattr(sc, "close"):
                sc.close()


class NNWorkerScorer:
    """The neural net(s) as a scorer: a torch subprocess (training/nn_calib_worker.py) holds the
    checkpoint(s) and the candidate windows; each evaluation sends only (rest, reference)."""

    def __init__(self, model_paths, labels=None, device="auto", python=None):
        import subprocess
        import sys
        self.labels = list(labels or [])
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "training", "nn_calib_worker.py")
        cmd = [python or sys.executable, script, "--device", device]
        for p in model_paths:
            cmd += ["--model", p]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._sets = {}
        hello = self._read()
        if not hello.get("ok"):
            raise RuntimeError("nn worker: " + str(hello.get("error")))
        self.labels = hello["labels"]

    def _read(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return {"ok": False, "error": "worker exited"}
            if line.startswith("{"):
                return json.loads(line)

    def _send(self, obj):
        self.proc.stdin.write(json.dumps(obj) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def probs_for(self, W, rest, ref):
        key = (W.shape, float(np.asarray(W[:, :, :1]).sum()), float(np.asarray(W[-1]).sum()))
        sid = self._sets.get(key)
        if sid is None:
            import tempfile
            fd, path = tempfile.mkstemp(suffix=".npy")
            os.close(fd)
            np.save(path, np.asarray(W, dtype=np.float32))
            sid = len(self._sets)
            r = self._send({"cmd": "windows", "id": sid, "path": path})
            os.remove(path)
            if not r.get("ok"):
                raise RuntimeError("nn worker: " + str(r.get("error")))
            self._sets[key] = sid
        r = self._send({"cmd": "score", "id": sid, "rest": [float(x) for x in rest],
                        "ref": [float(x) for x in ref],
                        "target": float(cfg.CALIBRATION_TARGET_LEVEL)})
        if not r.get("ok"):
            raise RuntimeError("nn worker: " + str(r.get("error")))
        return np.asarray(r["probs"], dtype=float)

    def close(self):
        try:
            self.proc.stdin.write('{"cmd":"quit"}\n')
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def nll(P, y_idx, classes_w=None):
    """Class-balanced clipped negative log-likelihood of the correct class."""
    p = np.clip(P[np.arange(len(y_idx)), y_idx], PROB_CLIP, 1.0)
    w = np.ones(len(y_idx))
    for k in np.unique(y_idx):
        m = y_idx == k
        w[m] = 1.0 / m.sum()
    if classes_w is not None:
        w = w * classes_w[y_idx]
    return float(-(w * np.log(p)).sum() / w.sum())


def accuracy(P, y_idx):
    return float((P.argmax(1) == y_idx).mean())


def _y_idx(prep, labels):
    return np.asarray([labels.index(v) if v in labels else -1 for v in prep.y])


# ------------------------------------------------------------------------------ stage B
def start_costs(prep: Prepared, scorer: Scorer, candidates: Dict[str, np.ndarray]):
    """NLL of every candidate starting reference on the holds -> {name: cost}."""
    rest = prep.rest
    labels = scorer.labels
    yi = _y_idx(prep, labels)
    keep = yi >= 0
    cw = np.ones(len(labels))
    if "REST" in labels:
        cw[labels.index("REST")] = REST_WEIGHT
    out = {}
    for name, ref in candidates.items():
        P = scorer.probs_for(prep.W[keep], rest, ref)
        out[name] = nll(P, yi[keep], cw)
    return out


def stage_b(prep: Prepared, scorer: Scorer, ref0, time_budget=25.0, lam=0.01, progress=None,
            clamp=CLAMP):
    """Coordinate descent on per-channel log-gains (+ one global gain) around ref0."""
    rest = prep.rest
    labels = scorer.labels
    yi = _y_idx(prep, labels)
    keep = yi >= 0
    W, yi = prep.W[keep], yi[keep]
    cw = np.ones(len(labels))
    if "REST" in labels:
        cw[labels.index("REST")] = REST_WEIGHT
    d0 = np.maximum(np.asarray(ref0, float) - rest, 5.0)

    def cost(g):
        ref = rest + d0 * np.exp(g)
        return nll(scorer.probs_for(W, rest, ref), yi, cw) + lam * float(np.sum(g ** 2))

    lo, hi = np.log(clamp[0]), np.log(clamp[1])
    g = np.zeros(8)
    best = cost(g)
    start_cost = best
    t0 = time.time()
    n_eval = 1
    steps = [0.30, 0.15, 0.07]
    for step in steps:
        improved = True
        while improved and time.time() - t0 < time_budget:
            improved = False
            for c in list(range(8)) + [-1]:               # -1 = the global gain
                if time.time() - t0 > time_budget:
                    break
                for sgn in (+1, -1):
                    g2 = g.copy()
                    if c < 0:
                        g2 = g2 + sgn * step
                    else:
                        g2[c] += sgn * step
                    if np.any(g2 < lo) or np.any(g2 > hi):
                        continue
                    n_eval += 1
                    v = cost(g2)
                    if v < best - 1e-4:
                        g, best, improved = g2, v, True
                        break
            if progress:
                progress(min(1.0, (time.time() - t0) / time_budget))
    ref = rest + d0 * np.exp(g)
    return ref, {"start_cost": start_cost, "end_cost": best, "evals": n_eval,
                 "gain": [float(x) for x in np.exp(g)], "seconds": time.time() - t0}


# ------------------------------------------------------------------------------ whole fit
def fit(rest_block, holds, scorer: Optional[Scorer], templates=None, time_budget=25.0, progress=None,
        window_s=1.0, validate=True, labels=None) -> dict:
    """Build the V2 result. Returns {"record_levels": (rest, ref), "method", "report", ...}.
    `report` has everything the UI/HTML shows: per-hold medians, V1 vs V2 scores, LOHO, gains."""
    t_all = time.time()
    prep = prepare(rest_block, holds, window_s)
    rest = prep.rest
    labels = scorer.labels if scorer else (labels or ["REST"] + sorted(holds))
    ref_v1 = _sane(stage_v1(prep), rest)
    notes: List[str] = []
    cands = {"v1": ref_v1,
             "v1_pool": _sane(np.percentile(np.vstack([e for reps in holds.values() for e, _ in reps]),
                                            95, axis=0), rest)}
    if templates and any(g in templates for g in prep.medians):
        cands["templates"] = _sane(stage_a(prep, templates), rest)
    if scorer is not None:
        sc0 = start_costs(prep, scorer, cands)
        start = min(sc0, key=sc0.get)
        notes.append("start levels: " + ", ".join(f"{k} {v:.2f}" for k, v in sc0.items())
                     + f" -> {start}")
    else:
        start = "templates" if "templates" in cands else "v1"
    ref_a = cands[start]
    method = f"{start}+B"
    if scorer is not None:
        ref_b, info = stage_b(prep, scorer, ref_a, time_budget=time_budget, progress=progress)
    else:
        ref_b, info = ref_a, {"start_cost": None, "end_cost": None, "evals": 0,
                              "gain": [1.0] * 8, "seconds": 0.0}
        method = method.replace("+B", "") + " (no classifier to refine against)"
        validate = False

    yi = _y_idx(prep, labels)
    m = yi >= 0

    def score(ref):
        if scorer is None:
            return {"acc": None, "nll": None}
        P = scorer.probs_for(prep.W[m], rest, ref)
        return {"acc": accuracy(P, yi[m]), "nll": nll(P, yi[m])}

    s_v1, s_a, s_b = score(ref_v1), score(ref_a), score(ref_b)
    out = {"method": method, "rest": rest.tolist(), "ref_v1": ref_v1.tolist(), "ref_a": ref_a.tolist(),
           "ref_b": ref_b.tolist(), "scores_in_sample": {"v1": s_v1, "a": s_a, "b": s_b},
           "n_rest": int(len(np.asarray(rest_block))),
           "n_effort": int(sum(len(e) for reps in holds.values() for e, _ in reps)),
           "stage_b": info, "n_holds": prep.n_holds, "n_windows": int(len(prep.y)), "notes": notes,
           "medians": {g: [x.tolist() for x in v] for g, v in prep.medians.items()}}

    # leave-one-hold-out: refit WITHOUT hold k of each gesture, score on the held-out holds only
    if validate:
        loho = {"v1": [], "v2": []}
        n_rep = min(len(v) for v in holds.values())
        if n_rep >= 2:
            for k in range(n_rep):
                train_h = {g: [r for i, r in enumerate(v) if i != k] for g, v in holds.items()}
                test_h = {g: [v[k]] for g, v in holds.items()}
                pt = prepare(rest_block, train_h, window_s)
                pe = prepare(rest_block, test_h, window_s)
                r1 = _sane(stage_v1(pt), pt.rest)
                ra = _sane(stage_a(pt, templates), pt.rest) if templates else r1
                rb, _ = stage_b(pt, scorer, ra, time_budget=max(3.0, time_budget / (n_rep + 1)))
                ye = _y_idx(pe, labels)
                me = (ye >= 0) & (pe.y != "REST")
                for tag, r in (("v1", r1), ("v2", rb)):
                    P = scorer.probs_for(pe.W[me], pt.rest, r)
                    loho[tag].append(accuracy(P, ye[me]))
            out["loho"] = {t: float(np.mean(v)) for t, v in loho.items()}
            out["loho_per_fold"] = loho
    out["seconds"] = time.time() - t_all
    out["accept"], out["reason"] = decide(out, prep)
    out["ref"] = (ref_b if out["accept"] else ref_v1).tolist()
    return out


def decide(res, prep: Prepared):
    """Accept V2 only if it is at least as good as V1 on held-out holds and the solution is sane."""
    reasons = []
    g = np.asarray(res["stage_b"]["gain"])
    if "loho" in res:
        if res["loho"]["v2"] < res["loho"]["v1"] - 0.005:
            reasons.append(f"leave-one-hold-out V2 {res['loho']['v2']*100:.0f}% < V1 {res['loho']['v1']*100:.0f}%")
        if res["loho"]["v2"] < 0.5:
            reasons.append(f"leave-one-hold-out only {res['loho']['v2']*100:.0f}%")
    sb, s1 = res["scores_in_sample"]["b"]["acc"], res["scores_in_sample"]["v1"]["acc"]
    if sb is not None and sb < s1 - 0.02:
        reasons.append("in-sample accuracy below V1")
    spread = []
    for gname, reps in res["medians"].items():
        a = np.vstack(reps)
        if len(a) >= 2:
            spread.append(float(np.median(np.std(a, 0) / np.maximum(np.mean(a, 0), 1.0))))
    if spread and float(np.median(spread)) > 0.45:
        reasons.append(f"holds disagree a lot (median spread {np.median(spread)*100:.0f}%) -- repeat the gestures more evenly")
    if reasons:
        return False, "; ".join(reasons)
    return True, "V2 is at least as good as V1 on held-out holds"


# ------------------------------------------------------------------------------ record
def make_record(result: dict, person_id="", fs=None, session_id="") -> dict:
    rest = np.asarray(result["rest"], float)
    ref = np.asarray(result["ref"], float)
    extra = {
        "calibration_version": 2,
        "method_v2": result["method"],
        "v2_accepted": bool(result["accept"]),
        "v2_reason": result["reason"],
        "v2_loho": result.get("loho"),
        "v2_gain": result["stage_b"]["gain"],
        "v2_holds": int(result["n_holds"]),
        "v1_fallback": {"rest": result["rest"], "reference": result["ref_v1"]},
        "gesture_sweep": {"gestures": sorted(result["medians"]), "version": 2},
    }
    return calibration_record(rest, ref, person_id=person_id, session_id=session_id, fs=fs,
                              n_rest=result.get("n_rest", 0), n_effort=result.get("n_effort", 0),
                              source="robot_control_gesture_sweep_v2", extra=extra)
