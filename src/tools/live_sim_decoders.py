"""Decoder sweep on CACHED probabilities (results/live_sim_cache) - no model passes needed."""
import glob, json, os, sys, itertools
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SRC, "tools")); sys.path.insert(0, os.path.join(SRC, "robot_control"))
import live_sim as LS
import live_sim_experiments as X
import robot_config as rc


class G:                       # gate settings container (Gate reads these from rc)
    pass


def make_rc(conf, stable, confirm):
    g = G()
    for k in dir(rc):
        if k.isupper():
            setattr(g, k, getattr(rc, k))
    g.MIN_CONFIDENCE, g.STABLE_PREDICTIONS, g.CONFIRM_S = conf, stable, confirm
    return g


def dec_ma(P, n):
    return LS.moving_average(P, n)


def dec_ema(P, alpha):
    out = np.empty_like(P); s = P[0].copy()
    for i, p in enumerate(P):
        s = alpha * p + (1 - alpha) * s; out[i] = s
    return out


def dec_hmm(P, stay=0.9, labels=None, rest_idx=None):
    """Sticky forward filter: posterior ~ (T^T prior) * likelihood, likelihood = P / class prior (uniform)."""
    k = P.shape[1]
    Tm = np.full((k, k), (1 - stay) / (k - 1)); np.fill_diagonal(Tm, stay)
    b = np.full(k, 1.0 / k); out = np.empty_like(P)
    for i, p in enumerate(P):
        b = (Tm.T @ b) * np.clip(p, 1e-3, None); b /= b.sum(); out[i] = b
    return out


def evaluate(cache_name, decoder, gate_args, per=("Dano", "Betka", "Bruno", "Miso")):
    agg = LS.Score(); g = make_rc(*gate_args)
    streams = X.held_streams(HELD, TRAIN)
    for p in per:
        d = np.load(f"{SRC}/results/live_sim_cache/{cache_name}__{p}.npz", allow_pickle=True)
        times, P, labels = d["times"], d["P"], list(d["labels"])
        Ps = decoder(P)
        idx = Ps.argmax(1)
        eff = [labels[i] if Ps[k, i] >= g.MIN_CONFIDENCE else "REST" for k, i in enumerate(idx)]
        stable, fires = LS.run_gate(g, times, eff, Ps.max(1), labels)
        s = LS.score_stream(streams[p], times, stable, fires, shown=[labels[i] for i in idx])
        for f in ("events", "correct_fire", "wrong_fire", "stray_fire", "missed"):
            setattr(agg, f, getattr(agg, f) + getattr(s, f))
        agg.latency += s.latency; agg.first_fire += s.first_fire; agg.release += s.release
        agg.phantom_s += s.phantom_s; agg.wrong_shown_s += s.wrong_shown_s; agg.wrong_runs += s.wrong_runs
    return agg.summary()


recs = X.load_all(); TRAIN, HELD = X.split(recs)
if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "W0.7_ptransitions_th0.5"
    rows = []
    for dname, dec in [("MA5", lambda P: dec_ma(P, 5)), ("MA3", lambda P: dec_ma(P, 3)), ("MA2", lambda P: dec_ma(P, 2)),
                       ("raw", lambda P: P), ("EMA.5", lambda P: dec_ema(P, .5)), ("EMA.7", lambda P: dec_ema(P, .7)),
                       ("HMM.8", lambda P: dec_hmm(P, .8)), ("HMM.9", lambda P: dec_hmm(P, .9)), ("HMM.95", lambda P: dec_hmm(P, .95))]:
        for conf, stable, confirm in ((0.65, 3, 0.3), (0.5, 2, 0.15), (0.5, 1, 0.0), (0.4, 2, 0.15), (0.6, 2, 0.15), (0.5, 2, 0.3)):
            s = evaluate(name, dec, (conf, stable, confirm))
            rows.append((dname, conf, stable, confirm, s))
            print(f"{dname:7} conf{conf:.2f} st{stable} cf{confirm:.2f} | hit {s['hit%']:3.0f} lat {s['latency_med']:.2f} p90 {s['latency_p90']:.2f} rel {s['release_med']:.2f} "
                  f"wrongS {s['wrong_shown_s/event']:.2f} runs {s['wrong_runs/event']:.2f} fireW {s['wrong_fire/event']:.2f} stray {s['stray_fire/event']:.2f}", flush=True)
