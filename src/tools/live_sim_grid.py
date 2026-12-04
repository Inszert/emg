"""Grid of (window length, transition training, labelling threshold) x decoders -> results/live_sim_grid.json"""
import json, os, sys, time
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SRC, "tools"))
import live_sim_experiments as X
import live_sim as LS
import robot_config as rc

OUT = os.path.join(SRC, "results", "live_sim_grid.json")
CONFIGS = [
    # name, window_s, transitions, theta, ignore
    ("W1.0 plain (as deployed)", 1.0, False, 0.5, (0, -1)),
    ("W1.0 +transitions th0.5", 1.0, True, 0.5, (0, -1)),
    ("W0.7 +transitions th0.5", 0.7, True, 0.5, (0, -1)),
    ("W0.5 +transitions th0.5", 0.5, True, 0.5, (0, -1)),
    ("W0.7 +transitions th0.35", 0.7, True, 0.35, (0, -1)),
    ("W0.7 +transitions th0.6", 0.7, True, 0.6, (0, -1)),
]
only = sys.argv[1:]
recs = X.load_all()
cals = X.derived_cals(recs)
train, held = X.split(recs)
streams = X.held_streams(held, train)
print("train", len(train), "held", len(held), "streams", {p: len(s.events) for p, s in streams.items()}, flush=True)
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for name, w, trans, th, ign in CONFIGS:
    if only and not any(o in name for o in only):
        continue
    t0 = time.time()
    F, y, per = X.build_training(train, cals, w, theta=th, ignore=ign, transitions=trans, repeats=4, step_s=0.15)
    model, labels = X.fit_vote(F, y)
    print(f"[{name}] train windows {len(y)} fit {time.time()-t0:.0f}s", flush=True)
    rows = {}
    cache = {}
    for p, st in streams.items():
        pred = X.SimPredictor(model, labels, w, cals[p])
        cache[p] = (X.stream_probs(pred, st, 0.15), st)
        np.savez_compressed(os.path.join(SRC, "results", "live_sim_cache",
                            name.replace(" ", "_").replace("+", "p") + "__" + p + ".npz"),
                            times=cache[p][0][0], P=cache[p][0][1], labels=np.array(labels))
    for dec, n_ma in (("MA5", 5), ("MA3", 3), ("raw", 1)):
        agg = LS.Score()
        for p, ((times, P), st) in cache.items():
            Ps = LS.moving_average(P, n_ma)
            idx = Ps.argmax(1)
            eff = [labels[i] if Ps[k, i] >= rc.MIN_CONFIDENCE else "REST" for k, i in enumerate(idx)]
            stable, fires = LS.run_gate(rc, times, eff, Ps.max(1), labels)
            shown = [labels[i] for i in idx]
            s = LS.score_stream(st, times, stable, fires, shown=shown)
            for f in ("events", "correct_fire", "wrong_fire", "stray_fire", "missed"):
                setattr(agg, f, getattr(agg, f) + getattr(s, f))
            agg.latency += s.latency; agg.first_fire += s.first_fire; agg.release += s.release
            agg.phantom_s += s.phantom_s; agg.wrong_shown_s += s.wrong_shown_s; agg.wrong_runs += s.wrong_runs
        rows[dec] = {k: round(v, 3) for k, v in agg.summary().items()}
        print("  ", dec, rows[dec], flush=True)
    res[name] = {"window_s": w, "transitions": trans, "theta": th, "decoders": rows}
    json.dump(res, open(OUT, "w"), indent=1)
print("done")
