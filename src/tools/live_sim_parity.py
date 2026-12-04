import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_sim_decoders import *
import engine as E

def prod_dec(P, labels):
    d = E.StickyDecoder(rc); out = np.empty_like(P)
    for i, p in enumerate(P): out[i] = d.step(p, labels)
    return out

for name in ("W1.0_plain_(as_deployed)", "W1.0_ptransitions_th0.5", "W0.7_ptransitions_th0.5"):
    labels = list(np.load(f"{SRC}/results/live_sim_cache/{name}__Dano.npz", allow_pickle=True)["labels"])
    for gname, gate in (("balanced", (0.5, 2, 0.15)), ("fast", (0.5, 1, 0.0))):
        s = evaluate(name, lambda P: prod_dec(P, labels), gate)
        print(f"{name:28} HMM(prod) {gname:9} | hit {s['hit%']:3.0f} lat {s['latency_med']:.2f} p90 {s['latency_p90']:.2f} rel {s['release_med']:.2f} wrongS {s['wrong_shown_s/event']:.2f} runs {s['wrong_runs/event']:.2f} fireW {s['wrong_fire/event']:.2f} stray {s['stray_fire/event']:.2f}")
