"""
Honest offline benchmark of calibration V1 vs V2.

For each person P (leave-one-person-out): the classifier is trained WITHOUT P. P "calibrates" with k
holds per gesture drawn from their own recordings (a stand-in for k sweep repetitions); everything is
scored on P's OTHER recordings. Methods:
   v1       max over gestures of the per-hold p95 (what the sweep does, from the same holds)
   v1_pool  the same but the p95 of the pooled holds
   v2a      stage A only (robust steady levels matched to training templates)
   v2       stage A + B (refined against the classifier, hold-time-course NLL)
   oracle   derived from ALL of P's recordings (leaks the test data: an upper reference)
Reported per k: window accuracy, NLL, and the spread of the reference across random draws.

    python tools/calib_v2_bench.py [--draws 6] [--ks 1 3 5] [--budget 8]
"""
import argparse, json, os, sys, time
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "training"))
import emg_dataset_tool as T
from emg_app import calibration_v2 as V2
from emg_app.prediction import MeanProba

GEST = ["REST", "FIST", "OPEN", "THUMB_UP", "WAVE_LEFT", "WAVE_RIGHT"]
FS = 60.0


def windows_of(rec, win=60, step=15):
    a, b = int(rec.label_start_index), int(rec.label_end_index)
    n = max(win, int(round((rec.t_rel[b - 1] - rec.t_rel[a]) * FS)))
    blk = T.resample_uniform(rec.emg[a:b], rec.t_rel[a:b], n).astype(np.float32)
    idx = range(0, len(blk) - win + 1, step)
    return np.stack([blk[i:i + win] for i in idx]) if len(idx) else np.empty((0, win, 8), np.float32)


def train_model(recs, people, labels):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    F, y = [], []
    for p in people:
        rp = [r for r in recs if r.person_id == p]
        d = T.calibration_from_recordings(recs, p)
        cal = T.resolve_calibration(d, "affine")
        for r in rp:
            W = windows_of(r)
            if len(W) == 0:
                continue
            F += [T.model_feature_vector(w, "bandpass", "level", False, FS, cal) for w in W]
            y += [labels.index(r.label)] * len(W)
    F, y = np.asarray(F, np.float32), np.asarray(y)
    ms = [ExtraTreesClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=0).fit(F, y),
          RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=1).fit(F, y)]
    return MeanProba(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument("--ks", type=int, nargs="*", default=[1, 3, 5])
    ap.add_argument("--budget", type=float, default=8.0)
    ap.add_argument("--people", nargs="*", default=None)
    a = ap.parse_args()
    recs = [r for r in T.load_dataset(os.path.join(SRC, "datasets"), stage="raw") if r.label in GEST]
    persons = a.people or sorted({r.person_id for r in recs})
    labels = sorted(GEST)
    out = {}
    for P in persons:
        others = [p for p in sorted({r.person_id for r in recs}) if p != P]
        t0 = time.time()
        model = train_model(recs, others, labels)
        templates = V2.templates_from_recordings([r for r in recs if r.person_id != P])
        scorer = V2.Scorer(model.predict_proba, labels)
        rp = [r for r in recs if r.person_id == P]
        by = {g: [r for r in rp if r.label == g] for g in GEST}
        print(f"[{P}] model trained without them ({time.time()-t0:.0f}s); recordings per gesture "
              + str({g: len(v) for g, v in by.items()}), flush=True)
        oracle_d = T.calibration_from_recordings(recs, P)
        oracle = np.asarray(oracle_d["reference"], float); orest = np.asarray(oracle_d["rest"], float)
        out[P] = {}
        for k in a.ks:
            rows = {m: {"acc": [], "nll": [], "ref": []} for m in ("v1", "v1_pool", "v2a", "v2", "oracle")}
            rng = np.random.default_rng(100 + k)
            for d in range(a.draws):
                if min(len(by[g]) for g in GEST if g != "REST") <= k:
                    continue
                pick = {g: [by[g][i] for i in rng.permutation(len(by[g]))[:k]] for g in GEST}
                test = {g: [r for r in by[g] if r not in pick[g]] for g in GEST}
                holds = {g: [(r.emg[int(r.label_start_index):int(r.label_end_index)],
                              r.t_rel[int(r.label_start_index):int(r.label_end_index)] - r.t_rel[int(r.label_start_index)])
                             for r in pick[g]] for g in GEST if g != "REST"}
                restb = np.vstack([r.emg[int(r.label_start_index):int(r.label_end_index)] for r in pick["REST"]])
                prep = V2.prepare(restb, holds, 1.0)
                rest = prep.rest
                refs = {"v1": V2._sane(V2.stage_v1(prep), rest)}
                allp = np.vstack([np.vstack([e for e, _ in v]) for v in holds.values()])
                refs["v1_pool"] = V2._sane(np.percentile(allp, 95, axis=0), rest)
                refs["v2a"] = V2._sane(V2.stage_a(prep, templates), rest)
                refs["v2"], _ = V2.stage_b(prep, scorer, refs["v2a"], time_budget=a.budget)
                refs["oracle"] = oracle
                Wt, yt = [], []
                for g in GEST:
                    for r in test[g]:
                        W = windows_of(r)
                        Wt.append(W); yt += [labels.index(g)] * len(W)
                Wt = np.concatenate(Wt); yt = np.asarray(yt)
                for m, ref in refs.items():
                    rr = orest if m == "oracle" else rest
                    P_ = scorer.probs(V2.level_features_batch(Wt, rr, ref))
                    rows[m]["acc"].append(V2.accuracy(P_, yt)); rows[m]["nll"].append(V2.nll(P_, yt))
                    rows[m]["ref"].append(np.asarray(ref, float).tolist())
            res = {}
            for m, r in rows.items():
                if not r["acc"]:
                    continue
                R = np.asarray(r["ref"]); cv = float(np.mean(np.std(R, 0) / np.mean(R, 0)))
                res[m] = {"acc": float(np.mean(r["acc"])), "acc_sd": float(np.std(r["acc"])), "nll": float(np.mean(r["nll"])),
                          "ref_cv": cv, "acc_all": r["acc"]}
            out[P][str(k)] = res
            print(f"  k={k}: " + "  ".join(f"{m} {v['acc']*100:4.1f}%±{v['acc_sd']*100:.1f} cv{v['ref_cv']:.2f}" for m, v in res.items()), flush=True)
        json.dump(out, open(os.path.join(SRC, "results", "calib_v2_bench.json"), "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
