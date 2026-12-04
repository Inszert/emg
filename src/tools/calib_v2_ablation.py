"""Ablation of calibration V2 design choices, same protocol as calib_v2_bench (k holds, LOPO models)."""
import argparse, json, os, sys, time
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "tools")); sys.path.insert(0, os.path.join(SRC, "training"))
import calib_v2_bench as B
import emg_dataset_tool as T
from emg_app import calibration_v2 as V2

VARIANTS = {
    "A-start lam.05 (bench)": dict(start="templates", lam=0.05, clamp=(0.5, 2.0)),
    "v1-start lam.05": dict(start="v1", lam=0.05, clamp=(0.5, 2.0)),
    "v1pool-start lam.05": dict(start="v1_pool", lam=0.05, clamp=(0.5, 2.0)),
    "best-start lam.05": dict(start="best", lam=0.05, clamp=(0.5, 2.0)),
    "best-start lam.20": dict(start="best", lam=0.20, clamp=(0.5, 2.0)),
    "best-start lam.01": dict(start="best", lam=0.01, clamp=(0.5, 2.0)),
    "best-start lam.05 wide": dict(start="best", lam=0.05, clamp=(0.33, 3.0)),
    "best-start lam.05 narrow": dict(start="best", lam=0.05, clamp=(0.7, 1.4)),
}
ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=3); ap.add_argument("--draws", type=int, default=6)
ap.add_argument("--budget", type=float, default=6.0); a = ap.parse_args()
recs = [r for r in T.load_dataset(os.path.join(SRC, "datasets"), stage="raw") if r.label in B.GEST]
labels = sorted(B.GEST); out = {}
for P in sorted({r.person_id for r in recs}):
    others = [p for p in sorted({r.person_id for r in recs}) if p != P]
    model = B.train_model(recs, others, labels)
    templates = V2.templates_from_recordings([r for r in recs if r.person_id != P])
    scorer = V2.Scorer(model.predict_proba, labels)
    by = {g: [r for r in recs if r.person_id == P and r.label == g] for g in B.GEST}
    rng = np.random.default_rng(100 + a.k); res = {v: [] for v in VARIANTS}; res["v1"] = []
    for d in range(a.draws):
        if min(len(by[g]) for g in B.GEST if g != "REST") <= a.k: continue
        pick = {g: [by[g][i] for i in rng.permutation(len(by[g]))[:a.k]] for g in B.GEST}
        test = {g: [r for r in by[g] if r not in pick[g]] for g in B.GEST}
        holds = {g: [(r.emg[int(r.label_start_index):int(r.label_end_index)],
                      r.t_rel[int(r.label_start_index):int(r.label_end_index)] - r.t_rel[int(r.label_start_index)]) for r in pick[g]]
                 for g in B.GEST if g != "REST"}
        restb = np.vstack([r.emg[int(r.label_start_index):int(r.label_end_index)] for r in pick["REST"]])
        prep = V2.prepare(restb, holds, 1.0); rest = prep.rest
        cands = {"v1": V2._sane(V2.stage_v1(prep), rest),
                 "v1_pool": V2._sane(np.percentile(np.vstack([e for v in holds.values() for e, _ in v]), 95, axis=0), rest),
                 "templates": V2._sane(V2.stage_a(prep, templates), rest)}
        sc0 = V2.start_costs(prep, scorer, cands)
        Wt, yt = [], []
        for g in B.GEST:
            for r in test[g]:
                W = B.windows_of(r); Wt.append(W); yt += [labels.index(g)] * len(W)
        Wt = np.concatenate(Wt); yt = np.asarray(yt)
        acc = lambda ref: V2.accuracy(scorer.probs(V2.level_features_batch(Wt, rest, ref)), yt)
        res["v1"].append(acc(cands["v1"]))
        for name, cfgv in VARIANTS.items():
            st = min(sc0, key=sc0.get) if cfgv["start"] == "best" else cfgv["start"]
            ref, _ = V2.stage_b(prep, scorer, cands[st], time_budget=a.budget, lam=cfgv["lam"], clamp=cfgv["clamp"])
            res[name].append(acc(ref))
    out[P] = {k: float(np.mean(v)) if v else None for k, v in res.items()}
    print(P, {k: (round(v * 100, 1) if v else None) for k, v in out[P].items()}, flush=True)
    json.dump(out, open(os.path.join(SRC, "results", f"calib_v2_ablation_k{a.k}.json"), "w"), indent=1)
means = {k: float(np.mean([out[P][k] for P in out if out[P][k] is not None])) for k in out[next(iter(out))]}
print("MEAN", {k: round(v * 100, 1) for k, v in means.items()})
