"""Visual report from the results store:  python -m experiments.report --out <results folder> [--root <dataset root>]

Writes <out>/report/index.html (self-contained: relative image links, a few lines of JS for sortable tables; open by double
click) and report/img/*.png.  Every number comes from results.jsonl; the 'what mattered' text is computed, not written by hand.
Colours: Okabe-Ito (colour-blind safe); one hue per entity; labelled axes; direct labels where there are few series.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import CLASSES  # noqa: E402
from .store import Store  # noqa: E402

OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermillion": "#D55E00", "sky": "#56B4E9", "purple": "#CC79A7",
      "yellow": "#F0E442", "grey": "#666666"}
C_T1, C_T2, C_T3 = OI["blue"], OI["orange"], OI["green"]
C_RAW, C_VOTE, C_HMM = OI["grey"], OI["sky"], OI["vermillion"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
                     "font.size": 9, "axes.titlesize": 10, "figure.dpi": 110, "savefig.bbox": "tight"})


def g(d, *path, default=np.nan):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return default if d is None else d


# ------------------------------------------------------------------------------------------------------ flatten
SM_METHODS = ["raw", "vote3", "vote5", "vote9", "hmm_forward", "hmm_viterbi"]


def flat(rec):
    s = rec.get("spec", {})
    row = {"id": rec["id"], "name": rec["name"], "label": rec["label"], "phase": rec["phase"], "twin": rec["twin"], "group": rec["group"],
           "seed": rec["seed"], "scheme": rec["scheme"], "model": s.get("model"), "rep": "+".join(s.get("rep") or []) if s.get("kind") == "nn" else "features",
           "pre": "+".join(s.get("pre") or ["raw"]), "norm": s.get("norm"), "window_ms": s.get("window_ms"), "overlap": s.get("overlap"),
           "channels": "all" if s.get("channels") is None else str(s.get("channels")), "img": s.get("img"), "size": s.get("size"),
           "calibration": s.get("calibration"), "aug": "+".join(s.get("aug") or []) or "none", "cats": s.get("train_categories"),
           "kind": s.get("kind"), "val_f1": g(rec, "val", "macro_f1"), "params": rec.get("params") or 0, "train_s": rec.get("train_seconds") or np.nan,
           "vram": rec.get("peak_vram_mb", np.nan), "ram": rec.get("peak_ram_mb", np.nan), "bytes": rec.get("model_bytes", np.nan)}
    for t in ("t1", "t2", "t3", "t3o", "tg1", "tg2"):
        tt = g(rec, "tests", t, default=None)
        row[f"{t}_acc"] = g(tt, "accuracy") if tt else np.nan
        row[f"{t}_f1"] = g(tt, "macro_f1") if tt else np.nan
        row[f"{t}_rest"] = g(tt, "rest", "rest_false_trigger") if tt else np.nan
        row[f"{t}_infer"] = g(tt, "infer_ms_per_sample") if tt else np.nan
        row[f"{t}_dc"] = g(rec, "dc_control", "tests", t, "accuracy")
        for m in SM_METHODS:
            for k, kk in (("acc", "accuracy"), ("f1", "macro_f1"), ("flips", "flips_per_second"), ("lat", "windows_to_first_correct_median"),
                          ("rft", "rest_false_trigger")):
                row[f"{t}_{m}_{k}"] = g(tt, "smoothing", m, kk) if tt else np.nan
    return row


def merge_twins(rows):
    """One row per (twin, seed): T1/T2 from the person_holdout run, T3 from the default run, TG from group_holdout."""
    by = {}
    for r in rows:
        by.setdefault((r["twin"], r["seed"]), []).append(r)
    out = []
    for (tw, sd), lst in by.items():
        base = dict(next((r for r in lst if r["scheme"] == "person_holdout"), lst[0]))
        for r in lst:
            if r is base or r["scheme"] == base["scheme"]:
                continue
            for k, v in r.items():
                if k.startswith(("t3", "tg")) and v == v:
                    base[k] = v
            if base["val_f1"] != base["val_f1"]:
                base["val_f1"] = r["val_f1"]
        base["schemes"] = "+".join(sorted(r["scheme"] for r in lst))
        out.append(base)
    return out


def agg(rows):
    """mean/std over seeds per twin key."""
    by = {}
    for r in rows:
        by.setdefault(r["twin"], []).append(r)
    out = []
    num = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and k not in ("phase", "seed")]
    for tw, lst in by.items():
        a = dict(lst[0])
        for k in num:
            v = np.array([x.get(k, np.nan) for x in lst], float)
            a[k] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            a[k + "_std"] = float(np.nanstd(v)) if np.isfinite(v).sum() > 1 else np.nan
        a["n_seeds"] = len(lst)
        out.append(a)
    return out


# ---------------------------------------------------------------------------------------------------------- helpers
class Out:
    def __init__(self, folder):
        self.dir = os.path.join(folder, "report")
        self.img = os.path.join(self.dir, "img")
        os.makedirs(self.img, exist_ok=True)
        self.parts = []
        self.toc = []

    def fig(self, name, caption):
        path = os.path.join(self.img, name + ".png")
        plt.savefig(path)
        plt.close()
        return f'<figure><img src="img/{name}.png" alt="{html.escape(caption)}"><figcaption>{caption}</figcaption></figure>'

    def section(self, sid, title, body):
        self.toc.append((sid, title))
        self.parts.append(f'<section id="{sid}"><h2>{html.escape(title)}</h2>{body}</section>')


def pct(v, d=1):
    return "-" if v != v else f"{100 * v:.{d}f}"


def pm(a, k, d=1):
    v, s = a.get(k, np.nan), a.get(k + "_std", np.nan)
    if v != v:
        return "-"
    return f"{100 * v:.{d}f}" + (f" ± {100 * s:.{d}f}" if s == s else "")


def table(headers, rows, sortable=True, cls=""):
    h = "".join(f"<th>{html.escape(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{"sortable" if sortable else ""} {cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def best_by_val(A, n=1, key="t1_acc"):
    ok = [a for a in A if a["val_f1"] == a["val_f1"]]
    return sorted(ok, key=lambda a: -a["val_f1"])[:n]


def short(a):
    return f"{a['name']} [{a['label']}]" if a["label"] != "explicit" else a["name"]


# ------------------------------------------------------------------------------------------------------- sections
def sec_leaderboard(O, A):
    rows = []
    for a in sorted(A, key=lambda a: -(a["val_f1"] if a["val_f1"] == a["val_f1"] else -1)):
        rows.append([f"p{a['phase']}", html.escape(short(a)), a["model"], a["rep"], a["n_seeds"], pct(a["val_f1"]),
                     pm(a, "t1_acc"), pm(a, "t1_f1"), pm(a, "t2_acc"), pm(a, "t3_acc"), pct(a["t1_dc"]),
                     f"{pct(a['t1_raw_acc'])} / {pct(a['t1_vote5_acc'])} / {pct(a['t1_hmm_forward_acc'])}",
                     f"{pct(a['t2_raw_acc'])} / {pct(a['t2_vote5_acc'])} / {pct(a['t2_hmm_forward_acc'])}",
                     f"{pct(a['t3_raw_acc'])} / {pct(a['t3_vote5_acc'])} / {pct(a['t3_hmm_forward_acc'])}",
                     pct(a["t1_rest"]), f"{a['params']:,.0f}", "-" if a["train_s"] != a["train_s"] else f"{a['train_s']:.0f}",
                     "-" if a["t1_infer"] != a["t1_infer"] else f"{a['t1_infer']:.2f}", "-" if a["vram"] != a["vram"] else f"{a['vram']:.0f}"])
    head = ["ph", "run", "model", "input", "seeds", "val F1 %", "T1 acc %", "T1 F1 %", "T2 acc %", "T3 acc %", "DC-only T1 %",
            "T1 acc raw / vote5 / HMM", "T2 raw / vote5 / HMM", "T3 raw / vote5 / HMM", "T1 REST false-trig %", "params", "train s",
            "ms/sample", "VRAM MB"]
    body = ("<p>Sorted by <b>validation</b> macro-F1 (the only number allowed for choosing). <b>T1</b> = real clips of unseen people (the honest "
            "number), <b>T2</b> = generated samples of unseen people, <b>T3</b> = same people, unseen source groups (from the separately "
            "trained default-scheme twin). Mean ± std over seeds. 'raw / vote5 / HMM' = accuracy of the unsmoothed decision, the causal average "
            "of the last 5 windows and the causal sticky-HMM filter (see section Smoothing). Click a header to sort.</p>" + table(head, rows))
    O.section("leaderboard", "Leaderboard", body)


def sec_phase_bars(O, A):
    body = ""
    for ph in sorted({a["phase"] for a in A}):
        L = [a for a in A if a["phase"] == ph and a["t1_acc"] == a["t1_acc"]]
        if not L:
            continue
        L = sorted(L, key=lambda a: a["t1_acc"])[-30:]
        fig, ax = plt.subplots(1, 2, figsize=(11, 0.28 * len(L) + 1.4), sharey=True)
        y = np.arange(len(L))
        for k, (m, col, ttl) in enumerate((("t1_acc", C_T1, "accuracy, T1 (real clips, unseen people)"), ("t1_f1", OI["purple"], "macro-F1, T1"))):
            ax[k].barh(y, [a[m] for a in L], xerr=[0 if a.get(m + "_std", 0) != a.get(m + "_std", 0) else a.get(m + "_std", 0) for a in L],
                       color=col, capsize=2, height=0.7, error_kw={"lw": 0.8})
            ax[k].set_title(ttl)
            ax[k].set_xlim(0, 1)
            ax[k].set_xlabel("fraction")
        ax[0].set_yticks(y)
        ax[0].set_yticklabels([short(a)[:44] for a in L], fontsize=7)
        body += O.fig(f"phase{ph}_bars", f"Phase {ph}: T1 accuracy and macro-F1 per run (error bars = std over seeds)")
    O.section("phases", "Per phase: accuracy and macro-F1 with seed error bars", body or "<p>no data</p>")


def sec_gap(O, A):
    L = [a for a in A if a["t1_acc"] == a["t1_acc"] and (a["t2_acc"] == a["t2_acc"] or a["t3_acc"] == a["t3_acc"])]
    if not L:
        O.section("gap", "Honest vs generated gap", "<p>no data</p>")
        return
    L = sorted(L, key=lambda a: -a["val_f1"])[:30][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(L) + 1.5))
    y = np.arange(len(L))
    for m, c, lab in (("t1_acc", C_T1, "T1 real clips, unseen people (honest)"), ("t2_acc", C_T2, "T2 generated, unseen people"),
                      ("t3_acc", C_T3, "T3 generated+real, same people, unseen groups")):
        ax.scatter([a[m] for a in L], y, c=c, label=lab, s=28, zorder=3)
    for yi, a in zip(y, L):
        v = [a[m] for m in ("t1_acc", "t2_acc", "t3_acc") if a[m] == a[m]]
        ax.plot([min(v), max(v)], [yi, yi], c="#bbbbbb", lw=1, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([short(a)[:40] for a in L], fontsize=7)
    ax.set_xlabel("accuracy")
    ax.legend(loc="lower left", fontsize=7)
    ax.set_title("Honest-vs-generated gap (top 30 by validation)")
    gaps = [a["t2_acc"] - a["t1_acc"] for a in A if a["t2_acc"] == a["t2_acc"] and a["t1_acc"] == a["t1_acc"]]
    note = f"<p>Mean T2 - T1 over all runs: <b>{100 * np.mean(gaps):+.1f} points</b> (n={len(gaps)}). A large positive gap means the model learned the generator, not the gesture.</p>" if gaps else ""
    O.section("gap", "Honest vs generated gap (T1 vs T2 vs T3)", note + O.fig("gap", "Same run on the three test sets; the grey line spans the gap"))


def sec_confusion(O, recs):
    ok = [r for r in recs if r["status"] == "ok" and r["scheme"] == "person_holdout" and g(r, "tests", "t1", default=None)]
    if not ok:
        O.section("confusion", "Confusion matrices and per-gesture scores", "<p>no data</p>")
        return
    ok = sorted(ok, key=lambda r: -(g(r, "val", "macro_f1") if g(r, "val", "macro_f1") == g(r, "val", "macro_f1") else -1))
    body = ""
    for i, r in enumerate(ok[:3]):
        t = r["tests"]["t1"]
        cm = np.array(t["confusion"], float)
        sup = cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(cm / np.maximum(sup, 1), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(CLASSES, rotation=60, ha="right", fontsize=7)
        ax.set_yticklabels(CLASSES, fontsize=7)
        ax.grid(False)
        for a_ in range(8):
            for b_ in range(8):
                if cm[a_, b_]:
                    ax.text(b_, a_, int(cm[a_, b_]), ha="center", va="center", fontsize=7, color="white" if cm[a_, b_] / max(sup[a_, 0], 1) > 0.5 else "black")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{r['name']} [{r['label']}] seed {r['seed']}, T1 (row-normalised, counts shown)", fontsize=8)
        body += O.fig(f"confusion_{i + 1}", f"Confusion matrix on T1, rank {i + 1} by validation")
    r = ok[0]
    pc = r["tests"]["t1"]["per_class"]
    M = np.array([[pc[c]["precision"], pc[c]["recall"], pc[c]["f1"]] for c in CLASSES])
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["precision", "recall", "F1"])
    ax.set_yticks(range(8))
    ax.set_yticklabels([f"{c} (n={pc[c]['support']})" for c in CLASSES], fontsize=7)
    ax.grid(False)
    for a_ in range(8):
        for b_ in range(3):
            ax.text(b_, a_, f"{M[a_, b_]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[a_, b_] < 0.6 else "black")
    ax.set_title("Per-gesture scores, best run, T1 (0 where the class is absent)", fontsize=8)
    body += O.fig("per_gesture", "Per-gesture precision / recall / F1 of the best run on T1")
    O.section("confusion", "Confusion matrices and per-gesture scores (best runs by validation)", body)


def sec_pareto(O, A):
    L = [a for a in A if a["t1_acc"] == a["t1_acc"]]
    if not L:
        O.section("pareto", "Accuracy vs cost", "<p>no data</p>")
        return
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for k, (m, lab) in enumerate((("train_s", "training time (s)"), ("params", "parameters"), ("vram", "peak VRAM (MB)"))):
        xs = np.array([a[m] if a[m] == a[m] and a[m] > 0 else np.nan for a in L], float)
        ys = np.array([a["t1_acc"] for a in L])
        col = [OI["blue"] if a["kind"] == "nn" else OI["orange"] for a in L]
        ax[k].scatter(xs, ys, c=col, s=22, alpha=0.8)
        ok = np.isfinite(xs)
        if ok.any():
            order = np.argsort(xs[ok])
            xs_, ys_ = xs[ok][order], ys[ok][order]
            front = np.maximum.accumulate(ys_)
            ax[k].step(xs_, front, where="post", c="#444444", lw=1)
            ax[k].set_xscale("log")
        ax[k].set_xlabel(lab)
    ax[0].set_ylabel("T1 accuracy")
    ax[0].scatter([], [], c=OI["blue"], label="neural")
    ax[0].scatter([], [], c=OI["orange"], label="classic")
    ax[0].legend(fontsize=7)
    O.section("pareto", "Accuracy vs training time, parameters, VRAM (Pareto front in grey)", O.fig("pareto", "T1 accuracy against cost; the step line is the best accuracy reachable at or below that cost"))


def sec_window(O, A):
    L = [a for a in A if a["t1_acc"] == a["t1_acc"] and a["kind"] == "nn" and a["rep"] == "raw" and a["model"] == "cnn1d" and a["norm"] == "zscore"
         and a["pre"] == "raw" and a["calibration"] == "off" and a["aug"] == "none"]
    ws = sorted({a["window_ms"] for a in L})
    ov = sorted({a["overlap"] for a in L})
    if len(ws) < 2 and len(ov) < 2:
        O.section("window", "Window length x overlap", "<p>no data</p>")
        return
    M = np.full((len(ov), len(ws)), np.nan)
    for a in L:
        M[ov.index(a["overlap"]), ws.index(a["window_ms"])] = a["t1_acc"]
    fig, ax = plt.subplots(figsize=(1 + 0.8 * len(ws), 1.5 + 0.5 * len(ov)))
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(ws)))
    ax.set_xticklabels([f"{w:g}" for w in ws])
    ax.set_yticks(range(len(ov)))
    ax.set_yticklabels([f"{int(o * 100)}%" for o in ov])
    ax.grid(False)
    for i in range(len(ov)):
        for j in range(len(ws)):
            if M[i, j] == M[i, j]:
                ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white")
    ax.set_xlabel("window length (ms)   [50 Hz: 100 ms = 5 frames]")
    ax.set_ylabel("overlap")
    ax.set_title("T1 accuracy (%), 1D CNN on raw", fontsize=9)
    plt.colorbar(im, ax=ax, label="T1 accuracy")
    lat = [(a["window_ms"], a["t1_raw_lat"], a["t1_raw_flips"]) for a in L if a["t1_raw_lat"] == a["t1_raw_lat"]]
    extra = ""
    if lat:
        rows = [[f"{w:g}", f"{l:.1f}", f"{f:.2f}"] for w, l, f in sorted(set(lat))]
        extra = "<p>Latency (windows to the first correct answer) and stability (changes/s) vs window length, unsmoothed:</p>" + table(
            ["window ms", "windows to first correct", "changes per s"], rows)
    note = "<p>The plan is one-factor-at-a-time, so only the row/column through the baseline is filled; add a full grid in plan.yaml if needed. " \
           "Windows of 100 ms are 5 frames: too short for frequency representations (see run records <code>rep_warnings</code>).</p>"
    O.section("window", "Window length x overlap; recognition latency and stability", note + O.fig("window", "T1 accuracy by window length and overlap") + extra)


def sec_rep(O, A):
    L = [a for a in A if a["t1_acc"] == a["t1_acc"] and a["phase"] == 3 and a["kind"] == "nn" and a["channels"] == "all" and a["img"] in (32, None)]
    if not L:
        O.section("rep", "Representation comparison", "<p>no data</p>")
        return
    L = sorted(L, key=lambda a: a["t1_acc"])
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(L) + 1.2))
    y = np.arange(len(L))
    ax.barh(y - 0.2, [a["t1_acc"] for a in L], 0.4, color=C_T1, label="T1 (honest)")
    ax.barh(y + 0.2, [a["t2_acc"] if a["t2_acc"] == a["t2_acc"] else 0 for a in L], 0.4, color=C_T2, label="T2 (generated)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a['rep']} ({a['model']})" for a in L], fontsize=8)
    ax.set_xlabel("accuracy")
    ax.legend(fontsize=7)
    ax.set_title("Representation comparison (multichannel input)")
    O.section("rep", "Representation comparison", O.fig("rep", "Each representation with its 2D/1D/MLP model"))


def sec_channels(O, A):
    body = ""
    for nm, lab in (("stft_channel", "STFT + 2D CNN"), ("raw_channel", "raw + 1D CNN")):
        L = [a for a in A if a["name"] == nm and a["t1_acc"] == a["t1_acc"]]
        if len(L) < 2:
            continue
        single = {a["channels"]: a for a in L}
        fig, ax = plt.subplots(figsize=(6, 3))
        xs, vals, errs = [], [], []
        for k in range(8):
            a = single.get(f"[{k}]")
            if a:
                xs.append(f"pod {k + 1}")
                vals.append(a["t1_acc"])
                errs.append(0 if a.get("t1_acc_std", 0) != a.get("t1_acc_std", 0) else a.get("t1_acc_std", 0))
        if "all" in single:
            xs.append("all 8")
            vals.append(single["all"]["t1_acc"])
            errs.append(0 if single["all"].get("t1_acc_std", 0) != single["all"].get("t1_acc_std", 0) else single["all"].get("t1_acc_std", 0))
        ax.bar(xs, vals, yerr=errs, color=[OI["sky"]] * (len(xs) - 1) + [C_T1], capsize=2)
        ax.set_ylabel("T1 accuracy")
        ax.set_title(f"Each pod alone vs all pods: {lab}")
        body += O.fig(f"channels_{nm}", f"Channel importance, {lab} (single pod vs multichannel)")
    O.section("channels", "Channel ablation / importance", body or "<p>no data</p>")


def sec_robust(O, recs):
    R = [r for r in recs if r["status"] == "ok" and r.get("robust")]
    if not R:
        O.section("robust", "Robustness", "<p>no data (phase 6 runs with robust: true)</p>")
        return
    body = ""
    kinds = [("noise", "relative noise level"), ("chdrop", "dead pods"), ("gain", "gain factor"), ("roll", "pod rotation (positions)")]
    sets = sorted({s for r in R for s in r["robust"] if s in ("t1", "t2", "t3", "t3o", "tg1", "tg2")})
    for s in sets[:2]:
        fig, ax = plt.subplots(2, 4, figsize=(14, 5.5), sharey="row")
        for j, (k, lab) in enumerate(kinds):
            for i, r in enumerate(R):
                d = g(r, "robust", s, k, default=None)
                if not d:
                    continue
                xs = sorted(d, key=float)
                col = [OI["blue"], OI["vermillion"], OI["green"], OI["purple"]][i % 4]
                ax[0, j].plot([float(x) for x in xs], [d[x].get("accuracy", np.nan) for x in xs], "o-", c=col, ms=3, label=f"{r['name']}"[:24])
                ax[1, j].plot([float(x) for x in xs], [d[x].get("rest_false_trigger", np.nan) for x in xs], "o-", c=col, ms=3)
            ax[1, j].set_xlabel(lab)
            ax[0, j].set_title(k)
        ax[0, 0].set_ylabel("accuracy")
        ax[1, 0].set_ylabel("REST false-trigger rate")
        ax[0, 0].legend(fontsize=6)
        body += O.fig(f"robust_{s}", f"Robustness curves on {s}")
    cc = [(r, g(r, "robust", "calibration_curve", default=None)) for r in R]
    cc = [(r, d) for r, d in cc if d and "all" in d]
    if cc:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        for r, d in cc:
            ks = [k for k in d if k not in ("set", "skipped")]
            ks = sorted(ks, key=lambda k: 10 ** 6 if k == "all" else int(k))
            ax.errorbar(range(len(ks)), [d[k]["accuracy"] for k in ks], [d[k].get("accuracy_std", 0) for k in ks], marker="o", capsize=2, label=r["name"][:24])
            ax.set_xticks(range(len(ks)))
            ax.set_xticklabels(ks)
        ax.set_xlabel("original clips of the NEW person used to fit the affine calibration (0 = none)")
        ax.set_ylabel("T1 accuracy")
        ax.legend(fontsize=7)
        body += O.fig("calibration_curve", "How much new-user data is needed for calibration")
    inv = [(r["name"], g(r, "robust", "invalid_probe", default=None)) for r in R]
    inv = [(n, d) for n, d in inv if d]
    if inv:
        body += "<p>Invalid (corrupted) samples: must not crash, should not be confident.</p>" + table(
            ["run", "crashed", "mean top probability", "share > 0.9", "predicted REST"],
            [[n, d.get("crashed"), f"{d.get('mean_confidence', np.nan):.2f}", f"{d.get('share_confident_gt_0.9', np.nan):.2f}",
              f"{d.get('predicted_rest_share', np.nan):.2f}"] for n, d in inv], sortable=False)
    O.section("robust", "Robustness: noise, dropped pods, gain, placement, REST false-triggers, calibration data", body)


def sec_curves(O, recs):
    ok = [r for r in recs if r["status"] == "ok" and r.get("history") and r["scheme"] == "person_holdout"]
    ok = sorted(ok, key=lambda r: -(g(r, "val", "macro_f1") if g(r, "val", "macro_f1") == g(r, "val", "macro_f1") else -1))[:5]
    if not ok:
        O.section("curves", "Learning curves", "<p>no data</p>")
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    cols = [OI["blue"], OI["vermillion"], OI["green"], OI["purple"], OI["orange"]]
    for c, r in zip(cols, ok):
        h = r["history"]
        ax[0].plot([x["epoch"] for x in h], [x["train_loss"] for x in h], c=c, label=r["name"][:22])
        ax[1].plot([x["epoch"] for x in h], [x["val_macro_f1"] for x in h], c=c)
    ax[0].set_ylabel("train loss")
    ax[1].set_ylabel("validation macro-F1")
    for a_ in ax:
        a_.set_xlabel("epoch")
    ax[0].legend(fontsize=7)
    O.section("curves", "Learning curves (top 5 by validation)", O.fig("curves", "Training loss and validation macro-F1 per epoch"))


def sec_smoothing(O, A, recs):
    rows = []
    ok = [r for r in recs if r["status"] == "ok"]
    for t, tn in (("t1", "T1"), ("t2", "T2"), ("t3", "T3")):
        for m in SM_METHODS:
            vals = {k: [] for k in ("accuracy", "macro_f1", "flips_per_second", "windows_to_first_correct_median", "rest_false_trigger")}
            for r in ok:
                d = g(r, "tests", t, "smoothing", m, default=None)
                if d:
                    for k in vals:
                        if d.get(k) == d.get(k):
                            vals[k].append(d[k])
            if vals["accuracy"]:
                rows.append([tn, m, len(vals["accuracy"])] + [f"{np.mean(vals[k]) * (100 if k in ('accuracy', 'macro_f1', 'rest_false_trigger') else 1):.2f}" for k in vals])
    if not rows:
        O.section("smoothing", "Smoothing over the model output", "<p>no data</p>")
        return
    body = ("<p>Window-sequence evaluation: the windows of a sample in time order are decoded <b>raw</b>, by <b>vote</b> (causal mean of the last N "
            "windows), by a sticky <b>HMM</b> (<code>hmm_forward</code> causal / online; <code>hmm_viterbi</code> offline, uses future windows). "
            "Accuracy and macro-F1 are over decoded WINDOWS against the sample label; changes/s = stability (lower is steadier); latency = windows "
            "to the first correct answer; REST false-trigger = share of true-REST windows decoded as a gesture. Averages over all finished runs:</p>"
            + table(["test set", "method", "runs", "accuracy %", "macro-F1 %", "changes / s", "windows to first correct", "REST false-trig %"], rows, sortable=False))
    L = [a for a in sorted(A, key=lambda a: -(a["val_f1"] if a["val_f1"] == a["val_f1"] else -1)) if a["t1_raw_acc"] == a["t1_raw_acc"]][:15][::-1]
    if L:
        fig, ax = plt.subplots(1, 3, figsize=(13, 0.3 * len(L) + 1.6), sharey=True)
        y = np.arange(len(L))
        ax[0].barh(y - 0.2, [100 * (a["t1_vote5_acc"] - a["t1_raw_acc"]) for a in L], 0.4, color=C_VOTE, label="vote5 - raw")
        ax[0].barh(y + 0.2, [100 * (a["t1_hmm_forward_acc"] - a["t1_raw_acc"]) for a in L], 0.4, color=C_HMM, label="HMM (causal) - raw")
        ax[0].axvline(0, c="k", lw=0.6)
        ax[0].set_xlabel("change of T1 window accuracy (points)")
        ax[0].legend(fontsize=7)
        for m, c, lab in (("raw", C_RAW, "raw"), ("vote5", C_VOTE, "vote5"), ("hmm_forward", C_HMM, "HMM")):
            ax[1].scatter([a[f"t1_{m}_flips"] for a in L], y, c=c, s=22, label=lab)
            ax[2].scatter([a[f"t1_{m}_lat"] for a in L], y, c=c, s=22)
        ax[1].set_xlabel("prediction changes per second (T1)")
        ax[2].set_xlabel("windows to first correct answer (T1)")
        ax[1].legend(fontsize=7)
        ax[0].set_yticks(y)
        ax[0].set_yticklabels([short(a)[:36] for a in L], fontsize=7)
        body += O.fig("smoothing_gain", "Effect of smoothing on the top 15 runs (T1): accuracy change, stability, latency")
    O.section("smoothing", "Smoothing over the model output: raw / vote / HMM", body)


def sec_examples(O, root):
    if not root:
        O.section("examples", "Examples of every representation", "<p>skipped: dataset root not given (--root)</p>")
        return
    try:
        import torch
        from . import data as D
        from .representations import Representations
        meta = D.read_meta(root)
        pos = np.flatnonzero((meta["category"] == "original").values)
        S = D.load_samples(root, meta, pos, None, "orig")
        W = 50
        names = ["stft", "cwt", "gasf", "gadf", "rp", "mtf", "corr"]
        rep = Representations(["raw"] + names, W, None, 32)
        classes = [c for c in CLASSES if (S.meta["primary_label"] == c).any()]
        fig, ax = plt.subplots(len(classes), len(names) + 1, figsize=(1.6 * (len(names) + 1), 1.5 * len(classes)))
        ax = np.atleast_2d(ax)
        for i, c in enumerate(classes):
            idx = int(np.flatnonzero(S.meta["primary_label"].values == c)[0])
            x = S.sample(idx).astype(np.float32)
            a0, a1 = S.active[idx]
            mid = max(0, min(len(x) - W, (a0 + a1) // 2 - W // 2))
            w = x[mid:mid + W]
            if len(w) < W:
                w = np.pad(w, ((0, W - len(w)), (0, 0)), mode="edge")
            w = (w - w.mean()) / (w.std() + 1e-6)
            o = rep(torch.from_numpy(w[None]))
            ch = int(np.argmax(x[mid:mid + W].mean(0)))
            ax[i, 0].plot(w[:, ch], lw=0.8)
            ax[i, 0].set_ylabel(c, fontsize=7)
            for j, n in enumerate(names):
                t = o[n][0]
                img = t[min(ch, t.shape[0] - 1)].numpy()
                ax[i, j + 1].imshow(img, cmap="magma", aspect="auto")
            for j in range(len(names) + 1):
                ax[i, j].set_xticks([])
                ax[i, j].set_yticks([])
                ax[i, j].grid(False)
                if i == 0:
                    ax[i, j].set_title((["raw"] + names)[j], fontsize=8)
        O.section("examples", "Examples of every representation per gesture", O.fig("examples", "One real original clip per gesture, strongest pod, 1 s window (z-scored)"))
    except Exception as e:  # the report must still build
        O.section("examples", "Examples of every representation", f"<p>not available: {html.escape(type(e).__name__ + ': ' + str(e))}</p>")


def sec_matter(O, A, recs):
    items = []
    # 1. factor effects (one-factor-at-a-time blocks) on T1 accuracy
    blocks = {}
    for a in A:
        if a["t1_acc"] == a["t1_acc"] and a["label"] != "explicit":
            blocks.setdefault((a["phase"], a["name"]), []).append(a)
    eff = []
    for (ph, nm), lst in blocks.items():
        if len(lst) < 2:
            continue
        accs = np.array([a["t1_acc"] for a in lst])
        sds = np.array([a.get("t1_acc_std", np.nan) for a in lst])
        spread = np.nanmean(sds) if np.isfinite(sds).any() else np.nan
        rng_ = accs.max() - accs.min()
        best, worst = lst[int(accs.argmax())], lst[int(accs.argmin())]
        if spread == spread:
            verdict = "larger than seed noise" if rng_ > 2 * spread else "NOT distinguishable from seed noise (range <= 2 x mean seed std)"
        else:
            verdict = "only one seed: cannot be separated from noise"
        eff.append((rng_, ph, nm, best, worst, spread, verdict))
    eff.sort(key=lambda e: -e[0])
    rows = [[f"p{ph}", nm, f"{100 * r:.1f}", best["label"], pct(best["t1_acc"]), worst["label"], pct(worst["t1_acc"]),
             "-" if sp != sp else f"{100 * sp:.1f}", v] for r, ph, nm, best, worst, sp, v in eff]
    body = "<h3>Which factor moved the honest score (T1)?</h3>" + (table(
        ["phase", "factor block", "range (points)", "best value", "best T1 %", "worst value", "worst T1 %", "mean seed std", "verdict"], rows) if rows else "<p>no one-factor blocks with results</p>")
    # 2. generator gap
    gaps = [a["t2_acc"] - a["t1_acc"] for a in A if a["t2_acc"] == a["t2_acc"] and a["t1_acc"] == a["t1_acc"]]
    if gaps:
        items.append(f"Mean accuracy on generated samples of unseen people (T2) minus real clips of unseen people (T1): {100 * np.mean(gaps):+.1f} points over {len(gaps)} setups"
                     + (" - the generated test set flatters the models; quote T1." if np.mean(gaps) > 0.03 else "."))
    dcs = [(a["t1_acc"], a["t1_dc"]) for a in A if a["t1_acc"] == a["t1_acc"] and a["t1_dc"] == a["t1_dc"]]
    if dcs:
        close = sum(1 for f, d in dcs if f - d < 0.05)
        items.append(f"DC-only control (8 channel means): within 5 points of the full model on T1 in {close} of {len(dcs)} setups"
                     + (" - those models mostly read amplitude levels, not gestures." if close else "."))
    sm = {}
    for r in recs:
        if r["status"] != "ok":
            continue
        for m in ("raw", "vote5", "hmm_forward"):
            d = g(r, "tests", "t1", "smoothing", m, default=None)
            if d:
                sm.setdefault(m, []).append(d)
    if "raw" in sm and "hmm_forward" in sm:
        f = lambda m, k: np.nanmean([d[k] for d in sm[m]])  # noqa: E731
        items.append(f"Smoothing on T1 (mean over {len(sm['raw'])} runs): window accuracy raw {100 * f('raw', 'accuracy'):.1f}% -> vote5 {100 * f('vote5', 'accuracy'):.1f}% -> causal HMM {100 * f('hmm_forward', 'accuracy'):.1f}%; "
                     f"changes/s {f('raw', 'flips_per_second'):.2f} -> {f('vote5', 'flips_per_second'):.2f} -> {f('hmm_forward', 'flips_per_second'):.2f}; "
                     f"windows to first correct {f('raw', 'windows_to_first_correct_median'):.1f} -> {f('vote5', 'windows_to_first_correct_median'):.1f} -> {f('hmm_forward', 'windows_to_first_correct_median'):.1f}.")
    nn = [a for a in A if a["kind"] == "nn" and a["t1_acc"] == a["t1_acc"]]
    cl = [a for a in A if a["kind"] == "classic" and a["t1_acc"] == a["t1_acc"]]
    if nn and cl:
        bn, bc = max(nn, key=lambda a: a["val_f1"] if a["val_f1"] == a["val_f1"] else -1), max(cl, key=lambda a: a["val_f1"] if a["val_f1"] == a["val_f1"] else -1)
        items.append(f"Best neural run by validation: {short(bn)} (T1 {pct(bn['t1_acc'])}%); best classic run by validation: {short(bc)} (T1 {pct(bc['t1_acc'])}%).")
    n_fail = sum(1 for r in recs if r["status"] == "failed")
    n_skip = sum(1 for r in recs if r["status"] == "skipped")
    items.append(f"Runs: {sum(1 for r in recs if r['status'] == 'ok')} ok, {n_skip} skipped (reason stored in each record), {n_fail} failed.")
    body = "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>" + body
    skipped = [r for r in recs if r["status"] in ("skipped", "failed")]
    if skipped:
        seen = {}
        for r in skipped:
            seen.setdefault((r["status"], (r.get("reason") or "")[:160]), []).append(r["name"])
        body += "<h3>Skipped / failed runs</h3>" + table(["status", "reason", "runs"], [[s, html.escape(why), html.escape(", ".join(sorted(set(n)))[:120])] for (s, why), n in seen.items()], sortable=False)
    O.section("matter", "What mattered (computed from the numbers)", body)


CSS = """body{font-family:Segoe UI,Arial,sans-serif;margin:24px;max-width:1500px;color:#222}h1{font-size:22px}h2{margin-top:36px;border-bottom:1px solid #ccc;padding-bottom:4px}
table{border-collapse:collapse;font-size:12px;margin:8px 0}th,td{border:1px solid #ddd;padding:3px 6px;text-align:right}th{background:#f3f3f3;cursor:pointer;position:sticky;top:0}
td:nth-child(2),td:nth-child(3),td:nth-child(4){text-align:left}figure{margin:10px 0;display:inline-block;vertical-align:top}img{max-width:100%}
figcaption{font-size:12px;color:#555}nav a{margin-right:12px}.note{background:#fff8e1;padding:8px;border-left:4px solid #E69F00}"""
JS = """document.querySelectorAll('table.sortable').forEach(t=>{t.querySelectorAll('th').forEach((th,i)=>{th.addEventListener('click',()=>{
const b=t.tBodies[0],rows=[...b.rows],asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
const v=r=>{const s=r.cells[i].textContent.trim().replace('%','').split(' ')[0];const n=parseFloat(s.replace(',',''));return isNaN(n)?s:n};
rows.sort((x,y)=>{const a=v(x),c=v(y);return (a>c?1:a<c?-1:0)*(asc?1:-1)});rows.forEach(r=>b.appendChild(r));});});});"""


def build(out_dir, root=None):
    store = Store(out_dir)
    recs = store.records()
    O = Out(out_dir)
    ok = [r for r in recs if r["status"] == "ok"]
    if ok:
        merged = merge_twins([flat(r) for r in ok])
        A = agg(merged)
        sec_leaderboard(O, A)
        sec_phase_bars(O, A)
        sec_gap(O, A)
        sec_smoothing(O, A, recs)
        sec_confusion(O, recs)
        sec_pareto(O, A)
        sec_window(O, A)
        sec_rep(O, A)
        sec_channels(O, A)
        sec_robust(O, recs)
        sec_curves(O, recs)
        sec_examples(O, root)
        sec_matter(O, A, recs)
    else:
        O.section("empty", "No finished runs", f"<p>{len(recs)} records in {html.escape(store.path)}, none with status ok.</p>")
    toc = "".join(f'<a href="#{i}">{html.escape(t)}</a>' for i, t in O.toc)
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>EMG experiments report</title><style>{CSS}</style></head><body>"
            f"<h1>EMG gesture experiments: report</h1><p class='note'>Honest numbers: T1 = real clips of unseen people. Selection by validation only; "
            f"test sets evaluated once per run. {len(recs)} records ({len(ok)} ok). Generated at {html.escape(__import__('time').strftime('%Y-%m-%d %H:%M'))}.</p>"
            f"<nav>{toc}</nav>" + "".join(O.parts) + f"<script>{JS}</script></body></html>")
    path = os.path.join(O.dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m experiments.report")
    ap.add_argument("--out", default=None, help="results folder (default <root>/experiment_results or ./experiment_results)")
    ap.add_argument("--root", default=None, help="dataset package root (for the representation example images)")
    a = ap.parse_args(argv)
    root = a.root
    if root is None and os.path.exists(os.path.join(os.getcwd(), "metadata", "classes.json")):
        root = os.getcwd()
    out = a.out or os.path.join(root or os.getcwd(), "experiment_results")
    if not os.path.exists(os.path.join(out, "results.jsonl")):
        print(f"ERROR: no results.jsonl in {out}", file=sys.stderr)
        return 2
    p = build(out, root)
    print("report written:", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
