"""Plumbing check: the PRODUCTION predictor (selected zoo models) + StickyDecoder + Gate on a stitched stream.
NOTE: models trained on all recordings -> in-sample; use only to verify the pipeline, not as a score."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_sim as LS
import robot_config as rc
import engine as E

def run(ids, label, person="Dano", n_events=24, decoder="hmm", seed=3):
    cfg = E.init_emg_app(rc)
    cfg.MODEL_SELECTION_ENABLED = True; cfg.SELECTED_ML = list(ids)
    from emg_app.prediction import LivePredictor
    pred = LivePredictor(); assert pred.load(), pred.status
    recs = LS.load_world(person); rng = np.random.default_rng(seed)
    rest = LS._rest_pool(recs, person)
    pool = [r for r in recs if r.person_id == person and r.label != "REST"]
    order = list(rng.permutation(len(pool))[:n_events])
    st = LS.build_stream([pool[i] for i in order], rest, rng=rng, person=person)
    times, P, labels = LS.raw_probabilities(pred, st, step=cfg.PREDICTION_INTERVAL_MS / 1000.0)
    if decoder == "hmm":
        d = E.StickyDecoder(rc); Ps = np.vstack([d.step(p, labels) for p in P]); gate = (0.5, 2, 0.15)
    else:
        Ps = LS.moving_average(P, 5); gate = (0.65, 3, 0.3)
    class G: pass
    g = G()
    for k in dir(rc):
        if k.isupper(): setattr(g, k, getattr(rc, k))
    g.MIN_CONFIDENCE, g.STABLE_PREDICTIONS, g.CONFIRM_S = gate
    idx = Ps.argmax(1)
    eff = [labels[i] if Ps[k, i] >= g.MIN_CONFIDENCE else "REST" for k, i in enumerate(idx)]
    stable, fires = LS.run_gate(g, times, eff, Ps.max(1), labels)
    s = LS.score_stream(st, times, stable, fires, shown=[labels[i] for i in idx]).summary()
    print(f"{label:34} {decoder:6} hit {s['hit%']:3.0f} lat {s['latency_med']:.2f} p90 {s['latency_p90']:.2f} rel {s['release_med']:.2f} "
          f"wrongS {s['wrong_shown_s/event']:.2f} runs {s['wrong_runs/event']:.2f} fireW {s['wrong_fire/event']:.2f}", flush=True)

if __name__ == "__main__":
    V2 = ["ROB_CONTROL_V2-ml-rf-500-leaf3", "ROB_CONTROL_V2-ml-rf-500", "ROB_CONTROL_V2-ml-et-500-leaf3"]
    V3 = [i.replace("V2", "V3") for i in V2]
    run(V2, "V2 models (deployed before)", decoder="legacy")
    run(V2, "V2 models", decoder="hmm")
    run(V3, "V3 models", decoder="hmm")
    run(V3, "V3 models", decoder="legacy")
