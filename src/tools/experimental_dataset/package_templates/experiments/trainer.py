"""Training and evaluation for neural and classic models on windows.  Used by run.py.

Flow of one batch (neural): gather windows (counts) -> [augment] -> normalise (train-fitted) -> representation -> model.
Selection of the best epoch uses VALIDATION only; test sets are evaluated once, after training, by evaluate_all().
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import CLASSES, FS, N_CLASSES, REST_INDEX
from . import advanced, env, features as feat, metrics, smoothing, windows
from .classic import ClassicModel
from .models import ModelUnavailable, build_model, choose_size, count_params, soft_ce
from .representations import Representations


class WindowSet:
    """Window candidates of one SampleSet: arrays sidx/start, ordered by sample then time."""

    def __init__(self, S, W, overlap, max_per_sample=None, active_only=True):
        self.S, self.W = S, W
        self.sidx, self.start = windows.candidates(S, W, overlap, max_per_sample, active_only)

    def __len__(self):
        return len(self.sidx)

    def get(self, ids):
        return windows.gather(self.S, self.sidx[ids], self.start[ids], self.W)

    def soft(self, ids, hard=False):
        y = self.S.y_soft[self.sidx[ids]]
        if hard:
            y = np.eye(N_CLASSES, dtype=np.float32)[y.argmax(1)]
        return y


def window_frames(spec):
    wm = spec.get("window_ms", 500)
    if not wm:
        return int(spec.get("full_len", 150)), 0.0, 1
    return windows.frames_for(wm), float(spec.get("overlap", 0.5)), None


def make_ws(S, spec, train: bool):
    W, ov, one = window_frames(spec)
    if train:
        cap = one or spec.get("max_windows_per_sample")
    else:
        cap = one or int(spec.get("eval_max_windows", 24))
    return WindowSet(S, W, ov, cap), W


def _hash(d):
    return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]


# ------------------------------------------------------------------------------------------------------ eval helpers
def evaluate_probs(S, ws, win_probs, fs=FS, smooth=None):
    probs = windows.aggregate(ws.sidx, win_probs, len(S))
    y = S.y
    m = metrics.score(y, probs, S.y_soft)
    m["rest"] = metrics.rest_false_trigger(y, probs, REST_INDEX)
    wp = win_probs.argmax(1)
    wy = y[ws.sidx]
    wm = metrics.from_confusion(metrics.confusion(wy, wp))
    m["window"] = {"accuracy": wm["accuracy"], "macro_f1": wm["macro_f1"], "n": wm["n"]}
    m["stability"] = windows.stability_latency(S, ws.sidx, ws.start, ws.W, wp, y, fs)
    cats = S.meta["category"].values
    byc = {}
    if len(set(cats)) > 1:
        pred = probs.argmax(1)
        for c in sorted(set(cats)):
            k = cats == c
            byc[c] = {"n": int(k.sum()), "accuracy": float((pred[k] == y[k]).mean()),
                      **metrics.rest_false_trigger(y[k], probs[k], REST_INDEX)}
    m["by_category"] = byc
    if smooth is not None:
        m["smoothing"] = smoothing.evaluate(S, ws.sidx, ws.start, ws.W, win_probs, smooth, fs)
    return m, probs


def _run_eval_batches(fn, n, bs, device):
    out, i = [], 0
    while i < n:
        try:
            out.append(fn(np.arange(i, min(n, i + bs))))
            i += bs
        except Exception as e:
            if env.is_oom(e) and bs > 8:
                bs //= 2
                env.empty_cache()
                continue
            raise
    return np.concatenate(out, 0) if out else np.zeros((0, N_CLASSES), np.float32)


@torch.no_grad()
def predict_windows(model, rep, norm, ws, device, bs=1024, amp=False, with_emb=False):
    model.eval()
    embs = []

    def fn(ids):
        x = torch.from_numpy(ws.get(ids)).to(device)
        inp = rep(norm.apply(x))
        with torch.autocast("cuda", enabled=bool(amp and device == "cuda")):
            f = model.features(inp)
            lg = model.head(f)
        if with_emb:
            embs.append(f.float().cpu().numpy())
        return F.softmax(lg.float(), 1).cpu().numpy()

    p = _run_eval_batches(fn, len(ws), bs, device)
    return (p, np.concatenate(embs, 0)) if with_emb else p


def evaluate_all(predict_fn, bundle, spec, which=None, fs=FS, save_dir=None, run_id=None):
    """predict_fn(S, ws) -> window probabilities (n_windows, 8).  Evaluates every test set the scheme allows."""
    res = {}
    for name, S in bundle.tests.items():
        if which and name not in which:
            continue
        ws, W = make_ws(S, spec, train=False)
        t0 = time.time()
        wp = predict_fn(S, ws)
        dt = time.time() - t0
        m, probs = evaluate_probs(S, ws, wp, fs, smoothing.config_from_spec(spec))
        m["infer_ms_per_sample"] = 1000 * dt / max(len(S), 1)
        m["infer_ms_per_window"] = 1000 * dt / max(len(ws), 1)
        res[name] = m
        if save_dir and run_id:
            advanced.save_probs(os.path.join(save_dir, f"{run_id}_{name}.npz"), S.meta["sample_id"].values, probs, S.y)
    return res


# ---------------------------------------------------------------------------------------------------- neural net
def _to_t(x, device):
    return torch.from_numpy(x).to(device, non_blocking=True)


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    from .preprocessing import Normalizer
    sp = ck["spec"]
    W, _, _ = window_frames(sp)
    rep = Representations(sp["rep"], W, sp.get("channels"), int(sp.get("img", 32))).to(device)
    model = build_model(sp["model"], rep.out_specs, size=ck["size"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return dict(model=model, rep=rep, norm=Normalizer.from_dict(ck["norm"]), spec=sp, W=W)


def train_nn(bundle, spec, device, run_dir, log=print, deadline=None):
    seed = int(spec.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    names = spec.get("rep", "raw")
    names = [names] if isinstance(names, str) else list(names)
    ws, W = make_ws(bundle.train, spec, train=True)
    rep = Representations(names, W, spec.get("channels"), int(spec.get("img", 32)), n_fft=int(spec.get("n_fft", 16)),
                          rp_mode=spec.get("rp_mode", "soft"), cwt_kind=spec.get("cwt_kind", "morlet")).to(device)
    size = choose_size(spec.get("size", "small"), device)
    model = build_model(spec["model"], rep.out_specs, size=size).to(device)
    n_params = count_params(model)
    norm = bundle.norm
    hard = spec.get("label_mode", "soft") == "hard"
    cw = torch.tensor(bundle.class_weights, device=device) if spec.get("class_weights", "balanced") not in (None, "none") else None
    amp = bool(spec.get("amp", True)) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    frames = np.concatenate([bundle.train.sample(i).astype(np.float32) for i in range(min(len(bundle.train), 200))], 0)
    aug = advanced.Augmenter(spec.get("aug") or [], p=float(spec.get("aug_p", 0.5)), strength=float(spec.get("aug_strength", 1.0)),
                             nonneg=bool(frames.min() >= 0), seed=seed)
    persons = sorted(set(bundle.train.meta["person"].values))
    pidx = {p: i for i, p in enumerate(persons)}
    sample_person = np.array([pidx[p] for p in bundle.train.meta["person"].values])
    aux = advanced.Aux(spec, model.feat_dim, len(persons), device)
    teacher = None
    if spec.get("teacher_ckpt"):
        teacher = load_ckpt(spec["teacher_ckpt"], device)
        if teacher["W"] != W:
            raise ModelUnavailable(f"distillation teacher uses {teacher['W']}-frame windows, student {W}: use the same window_ms")
        for p in teacher["model"].parameters():
            p.requires_grad_(False)
    params = list(model.parameters()) + aux.parameters()
    opt = torch.optim.AdamW(params, lr=float(spec.get("lr", 2e-3)), weight_decay=float(spec.get("weight_decay", 1e-4)))
    epochs = int(spec.get("epochs", 12))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    to_inputs = lambda xc: rep(norm.apply(xc))  # noqa: E731

    def draw(bs, raw=False, train=True):
        ids = rng.integers(0, len(ws), bs)
        x = _to_t(ws.get(ids), device)
        if raw:
            return x
        inp = to_inputs(aug(x) if train else x)
        return inp, _to_t(ws.soft(ids, hard), device), _to_t(sample_person[ws.sidx[ids]], device)

    # ---------------- resume -------------------------------------------------------------------------------------------
    part = os.path.join(run_dir, "partial.pt")
    sh = _hash({k: v for k, v in spec.items() if k not in ("epochs", "budget")})
    epoch0, hist, best_f1, best_state, since = 0, [], -1.0, None, 0
    bs = int(spec.get("batch_size") or 0)
    resumed = False
    if os.path.exists(part):
        try:
            ck = torch.load(part, map_location=device, weights_only=False)
            if ck["hash"] == sh:
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                sched.load_state_dict(ck["sched"])
                epoch0, hist, best_f1, best_state, since, bs = ck["epoch"], ck["hist"], ck["best_f1"], ck["best_state"], ck["since"], ck["bs"]
                resumed = True
                log(f"  resumed from epoch {epoch0}")
        except Exception as e:
            log(f"  partial checkpoint ignored ({e})")

    # ---------------- auto batch size (OOM -> halve) -----------------------------------------------------------------
    def step_try(b):
        model.train()
        inp, tgt, _ = draw(b)
        with torch.autocast("cuda", enabled=amp):
            lg = model(inp)
            loss = soft_ce(lg, tgt, cw)
        opt.zero_grad()
        loss.backward()
        opt.zero_grad()

    if not bs:
        bs = int(spec.get("max_batch", 512 if device == "cuda" else 128))
        while True:
            try:
                step_try(bs)
                break
            except Exception as e:
                if env.is_oom(e) and bs > 16:
                    bs //= 2
                    env.empty_cache()
                    log(f"  OOM during batch probe, batch size -> {bs}")
                    continue
                raise
    log(f"  model {spec['model']} size={size} params={n_params:,} batch={bs} window={W} frames rep={names}")

    # ---------------- self-supervised pretraining (before supervised training) ------------------------------------------
    ssl_info = None
    if spec.get("ssl") and not resumed:
        t0 = time.time()
        steps = int(spec.get("ssl_steps", 200))
        if spec["ssl"] == "masked":
            ssl_info = advanced.pretrain_masked(model, lambda b: draw(b, train=False), device, steps, bs=min(bs, 128), log=log)
        elif spec["ssl"] == "simclr":
            ssl_info = advanced.pretrain_simclr(model, lambda b, raw=False: draw(b, raw=True), aug if aug.names else
                                                advanced.Augmenter(["scale", "noise", "shift", "mask"], 0.8, nonneg=aug.nonneg, seed=seed),
                                                device, steps, bs=min(bs, 128), log=log, to_inputs=to_inputs)
        else:
            raise ModelUnavailable(f"unknown ssl {spec['ssl']!r}; use masked or simclr")
        log(f"  ssl pretraining took {time.time() - t0:.1f}s")

    # ---------------- validation ----------------------------------------------------------------------------------------
    val_ws = WindowSet(bundle.val, W, float(spec.get("overlap", 0.5)) if spec.get("window_ms") else 0.0,
                       1 if not spec.get("window_ms") else int(spec.get("val_windows", 8)))

    def val_score():
        if len(val_ws) == 0:
            return float("nan"), float("nan")
        p = predict_windows(model, rep, norm, val_ws, device, bs=max(bs, 256), amp=amp)
        m, _ = evaluate_probs(bundle.val, val_ws, p)
        return m["macro_f1"], m["accuracy"]

    n_epoch = int(spec.get("max_windows_epoch", 200000))
    patience = int(spec.get("patience", 4))
    t_train = time.time()
    stopped = None
    for ep in range(epoch0, epochs):
        model.train()
        order = rng.permutation(len(ws))[:n_epoch]
        tl, nb, i = 0.0, 0, 0
        te = time.time()
        while i < len(order):
            ids = order[i:i + bs]
            if len(ids) < 2:
                break
            try:
                x = _to_t(ws.get(ids), device)
                tgt = _to_t(ws.soft(ids, hard), device)
                per = _to_t(sample_person[ws.sidx[ids]], device)
                x = aug(x)
                if aug.has_mixup():
                    x, tgt = aug.mix(x, tgt)
                inp = to_inputs(x)
                with torch.autocast("cuda", enabled=amp):
                    f = model.features(inp)
                    lg = model.head(f)
                    loss = soft_ce(lg, tgt, cw)
                    if teacher is not None:
                        with torch.no_grad():
                            tl_ = teacher["model"](teacher["rep"](teacher["norm"].apply(x)))
                        loss = advanced.distill_loss(lg, tl_, tgt, alpha=float(spec.get("distill_alpha", 0.5)), class_w=cw)
                    if aux.active:
                        loss = loss + aux.loss(f.float(), tgt, per, (ep + i / max(len(order), 1)) / max(epochs, 1))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                tl += float(loss.detach())
                nb += 1
                i += bs
            except Exception as e:
                if env.is_oom(e) and bs > 8:
                    bs //= 2
                    opt.zero_grad(set_to_none=True)
                    env.empty_cache()
                    log(f"  OOM: batch size -> {bs}")
                    continue
                raise
        sched.step()
        f1, acc = val_score()
        hist.append({"epoch": ep + 1, "train_loss": tl / max(nb, 1), "val_macro_f1": f1, "val_accuracy": acc, "seconds": time.time() - te,
                     "batch_size": bs})
        log(f"  epoch {ep + 1}/{epochs}  loss {tl / max(nb, 1):.4f}  val F1 {f1:.4f} acc {acc:.4f}  ({time.time() - te:.1f}s)")
        score = f1 if f1 == f1 else -tl / max(nb, 1)
        if score > best_f1:
            best_f1, since = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        torch.save({"hash": sh, "epoch": ep + 1, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "hist": hist, "best_f1": best_f1, "best_state": best_state, "since": since, "bs": bs}, part)
        if since >= patience:
            stopped = f"early stop (no validation gain for {patience} epochs)"
            break
        if deadline and time.time() > deadline:
            stopped = "stopped: time budget"
            break
    train_seconds = time.time() - t_train
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    head = None
    if spec.get("eval_head") == "proto":
        sub = WindowSet(bundle.train, W, float(spec.get("overlap", 0.5)), 4)
        sel = np.random.default_rng(0).permutation(len(sub))[:30000]
        sub_ws = WindowSet.__new__(WindowSet)
        sub_ws.S, sub_ws.W, sub_ws.sidx, sub_ws.start = sub.S, sub.W, sub.sidx[sel], sub.start[sel]
        _, emb = predict_windows(model, rep, norm, sub_ws, device, bs=max(bs, 256), amp=amp, with_emb=True)
        head = advanced.PrototypeClassifier().fit(emb, bundle.train.y[sub_ws.sidx])

    def predict_fn(S, w):
        if head is None:
            return predict_windows(model, rep, norm, w, device, bs=max(bs, 256), amp=amp)
        _, e = predict_windows(model, rep, norm, w, device, bs=max(bs, 256), amp=amp, with_emb=True)
        return head.predict_proba(e)

    info = dict(n_params=n_params, size=size, batch_size=bs, window_frames=W, epochs_run=len(hist), best_val_macro_f1=best_f1,
                train_seconds=train_seconds, stopped=stopped, history=hist, ssl_loss=ssl_info, rep_warnings=rep.warnings,
                rep_specs={k: [v[0], list(v[1])] for k, v in rep.out_specs.items()}, resumed=resumed)

    def save(path):
        torch.save({"spec": {k: v for k, v in spec.items() if k != "teacher_ckpt"}, "state": model.state_dict(), "size": size,
                    "norm": norm.to_dict(), "classes": CLASSES}, path)
        return os.path.getsize(path)

    if os.path.exists(part):
        try:
            os.remove(part)
        except OSError:
            pass
    return dict(model=model, rep=rep, norm=norm, predict_fn=predict_fn, info=info, save=save, W=W, ws=ws, device=device, amp=amp, bs=bs)


# ------------------------------------------------------------------------------------------------------- classic
def window_features(S, ws, feats, chunk=20000):
    out = []
    for i in range(0, len(ws), chunk):
        ids = np.arange(i, min(len(ws), i + chunk))
        out.append(feat.extract(ws.get(ids), feats))
    return np.concatenate(out, 0) if out else np.zeros((0, 1), np.float32)


def train_classic(bundle, spec, log=print, feats=None, name=None, max_samples=None):
    seed = int(spec.get("seed", 0))
    feats = feats or list(spec.get("features", ["mav", "rms", "var", "wl", "zc", "ssc", "iemg", "wamp"]))
    name = name or spec["model"]
    W, ov, one = window_frames(spec)
    ws = WindowSet(bundle.train, W, ov, one or int(spec.get("max_windows_per_sample") or 4))
    n = len(ws)
    cap = int(spec.get("max_train_windows", 300000))
    sel = np.random.default_rng(seed).permutation(n)[:cap] if n > cap else np.arange(n)
    sub = WindowSet.__new__(WindowSet)
    sub.S, sub.W, sub.sidx, sub.start = ws.S, ws.W, ws.sidx[sel], ws.start[sel]
    t0 = time.time()
    X = window_features(bundle.train, sub, feats)
    y = bundle.train.y[sub.sidx]
    sw = bundle.class_weights[y] if spec.get("class_weights", "balanced") not in (None, "none") else None
    t_feat = time.time() - t0
    t0 = time.time()
    model = ClassicModel(name, seed, int(spec.get("n_jobs", -1)), spec.get("params"), max_samples or spec.get("svm_max"))
    model.fit(X, y, sw)
    train_s = time.time() - t0
    log(f"  {name}: {len(X):,} windows x {X.shape[1]} features (fit on {model.fit_n:,}), features {t_feat:.1f}s fit {train_s:.1f}s")

    def predict_fn(S, w):
        out = []
        for i in range(0, len(w), 20000):
            ids = np.arange(i, min(len(w), i + 20000))
            out.append(model.predict_proba(feat.extract(w.get(ids), feats)))
        return np.concatenate(out, 0) if out else np.zeros((0, N_CLASSES), np.float32)

    # validation score (selection)
    vws = WindowSet(bundle.val, W, ov, one or int(spec.get("val_windows", 8)))
    vf1 = vacc = float("nan")
    if len(vws):
        m, _ = evaluate_probs(bundle.val, vws, predict_fn(bundle.val, vws))
        vf1, vacc = m["macro_f1"], m["accuracy"]
    info = dict(n_params=model.n_params(), size="n/a", batch_size=None, window_frames=W, train_seconds=train_s + t_feat, best_val_macro_f1=vf1,
                n_features=int(X.shape[1]), n_train_windows=int(len(X)), fit_samples=int(model.fit_n), epochs_run=0, history=[],
                val_accuracy=vacc, rep_warnings=["zc/ssc/wamp/mnf/mdf are weak on a 50 Hz envelope (see features.py)"])
    return dict(model=model, predict_fn=predict_fn, info=info, W=W)


def dc_only_control(bundle, spec, log=print):
    """Train a classifier on the 8 channel means only (same windows, same data, same seed); returns metrics per test set."""
    s = dict(spec)
    s["features"] = ["dc"]
    r = train_classic(bundle, s, log=lambda *_: None, feats=["dc"], name="dc_only")
    res = evaluate_all(r["predict_fn"], bundle, spec)
    return {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"], "n": v["n"]} for k, v in res.items()}, r["info"]["best_val_macro_f1"]
