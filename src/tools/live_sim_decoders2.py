import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_sim_decoders import *


def dec_hmm2(P, labels, stay=0.93, to_rest=0.15, eps=0.01, rest_stay=0.93):
    k = P.shape[1]; r = labels.index("REST")
    Tm = np.zeros((k, k))
    for i in range(k):
        if i == r:
            Tm[i, :] = (1 - rest_stay) / (k - 1); Tm[i, i] = rest_stay
        else:
            Tm[i, :] = eps; Tm[i, i] = stay; Tm[i, r] = to_rest
            Tm[i] /= Tm[i].sum()
    b = np.full(k, 1.0 / k); out = np.empty_like(P)
    for i, p in enumerate(P):
        b = (Tm.T @ b) * np.clip(p, 1e-3, None); b /= b.sum(); out[i] = b
    return out


def run(name, labels_of):
    d0 = np.load(f"{SRC}/results/live_sim_cache/{name}__Dano.npz", allow_pickle=True)
    labels = list(d0["labels"])
    out = []
    for stay, to_rest, eps, rest_stay in [(0.93, 0.15, 0.01, 0.93), (0.95, 0.25, 0.01, 0.93), (0.9, 0.3, 0.02, 0.9),
                                          (0.95, 0.35, 0.005, 0.95), (0.97, 0.3, 0.005, 0.9)]:
        for gate in ((0.6, 2, 0.15), (0.5, 2, 0.15), (0.5, 1, 0.0)):
            s = evaluate(name, lambda P: dec_hmm2(P, labels, stay, to_rest, eps, rest_stay), gate)
            out.append((stay, to_rest, eps, rest_stay, gate, s))
            print(f"{name[:24]:24} hmm s{stay} r{to_rest} e{eps} rs{rest_stay} gate{gate} | hit {s['hit%']:3.0f} lat {s['latency_med']:.2f} p90 {s['latency_p90']:.2f} "
                  f"rel {s['release_med']:.2f} wrongS {s['wrong_shown_s/event']:.2f} runs {s['wrong_runs/event']:.2f} fireW {s['wrong_fire/event']:.2f}", flush=True)


for n in ("W1.0_ptransitions_th0.5", "W0.7_ptransitions_th0.5", "W0.5_ptransitions_th0.5"):
    run(n, None)
