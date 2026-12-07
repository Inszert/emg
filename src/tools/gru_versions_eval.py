"""
gru_versions_eval.py -- score every GRU version on the SAME held-out recordings, through the live path.

    python tools/gru_versions_eval.py [--seeds 0 1] [--only zoo sv ...]

For each trained model (results/gru_versions/zoo/CMP_<VARIANT>_s<seed>-nn-gru):
  held-out clips -> stitched streams (REST gap + clip + REST gap, tools/live_sim.build_stream)
  -> every 0.15 s: the last 0.7 s -> resample to the MODEL's win_samples (42 or 60) -> the person's
     calibration -> log1p/standardise -> the GRU -> softmax            (= what nn_serve does)
  -> decoder (HMM StickyDecoder  |  moving average of 5 = legacy) -> the real Gate -> score.

Stream sets
    S6    4 people, the 6 gestures every version knows         (all versions)
    S8    Dano, all 8 gestures incl. UP / DOWN                  (versions that know UP/DOWN)
  each also under Dano's 2 NEWEST real calibration sweeps (never trained on) -> "S6sw", "S8sw".
Writes results/gru_versions/eval.json (cached probabilities in eval_probs/).
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import sys
import types

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (SRC, os.path.join(SRC, "robot_control"), os.path.join(SRC, "tools"), os.path.join(SRC, "training")):
    if p not in sys.path:
        sys.path.insert(0, p)

import emg_dataset_tool as T                                         # noqa: E402
import live_sim as LS                                                # noqa: E402

OUT = os.path.join(SRC, "results", "gru_versions")
ZOO = os.path.join(OUT, "zoo")
STEP, WINDOW = 0.15, 0.7
COMMON6 = ("FIST", "OPEN", "THUMB_UP", "WAVE_LEFT", "WAVE_RIGHT")
VARIANTS = ["zoo", "sv", "v1", "v2", "v3", "v4", "v4w"]
KNOWS_UPDOWN = {"zoo": False, "sv": True, "v1": False, "v2": True, "v3": True, "v4": True, "v4w": True}
PAIRS = [("WAVE_RIGHT", "UP"), ("UP", "WAVE_RIGHT"), ("OPEN", "DOWN"), ("DOWN", "OPEN")]


# ----------------------------------------------------------------------------- data
def held_recordings():
    split = json.load(open(os.path.join(OUT, "split.json"), encoding="utf-8"))
    uids = {h["uid"] for h in split["held"]}
    recs = [r for r in T.load_dataset(os.path.join(SRC, "datasets"), stage="raw") if r.uid in uids]
    return recs


def make_streams(held, n_orders=3):
    """{'S6': [Stream...], 'S8': [Stream...]}"""
    out = {"S6": [], "S8": []}
    for person in ("Dano", "Betka", "Bruno", "Miso"):
        rest = [r for r in held if r.person_id == person and r.label == "REST"]
        mine = [r for r in held if r.person_id == person and r.label != "REST"]
        for k in range(n_orders):
            rng = np.random.default_rng(100 + k)
            six = [r for r in mine if r.label in COMMON6]
            order = [six[i] for i in rng.permutation(len(six))]
            out["S6"].append(LS.build_stream(order, rest, rng=np.random.default_rng(200 + k), person=person))
            if person == "Dano":
                order = [mine[i] for i in rng.permutation(len(mine))]
                out["S8"].append(LS.build_stream(order, rest, rng=np.random.default_rng(300 + k), person=person))
    return out


def eval_calibrations():
    """{'derived': {person: cal}, 'sweeps': [cal, cal]} -- from the common training root."""
    import train_model as TM
    import train_rob_control as R
    import train_nn as NN
    root = os.path.join(OUT, "roots", "rv")
    recs, _ = TM.load_recordings(root, persons=None, exclude_codes=NN.EXCLUDE_SETS["no_errors"])
    people = sorted({r.person_id for r in recs})
    cal, _f, _u = T.training_calibrations(root, T.CALIBRATION_MODE or "off", recs, people)
    sw = R.sweep_calibrations(root, "Dano")
    return {"derived": cal, "sweeps": [c for _iso, c in sw[-2:]], "sweep_iso": [i for i, _ in sw[-2:]]}


# ----------------------------------------------------------------------------- model pass
def load_net(path):
    import torch
    import nn_arch
    pl = torch.load(path, weights_only=False, map_location="cpu")
    net = nn_arch.build(pl["kind"], 8, len(pl["labels"]), pl["win_samples"],
                        hidden=nn_arch.HIDDEN, dropout=nn_arch.DROPOUT, seed=0)
    net.load_state_dict(pl["state_dict"])
    net.eval()
    mean = np.asarray(pl["scaler"]["mean"]).reshape(-1).astype(np.float32)
    std = np.asarray(pl["scaler"]["std"]).reshape(-1).astype(np.float32)
    return net, list(pl["labels"]), int(pl["win_samples"]), mean, std


_WIN_CACHE = {}


def stream_blocks(stream, sid, win, cal_key, cal):
    key = (sid, win, cal_key)
    if key in _WIN_CACHE:
        return _WIN_CACHE[key]
    times, X = [], []
    clock = WINDOW
    Tt = stream.t
    while clock <= stream.duration:
        m = (Tt <= clock) & (Tt > clock - WINDOW)
        if m.sum() >= 4:
            blk = T.resample_uniform(stream.emg[m], Tt[m], win)
            X.append(T.nn_input_block(blk, cal))
            times.append(clock)
        clock += STEP
    res = (np.array(times), np.asarray(X, dtype=np.float32))
    _WIN_CACHE[key] = res
    return res


def probs_for(net, labels, win, mean, std, stream, sid, cal_key, cal):
    import torch
    times, X = stream_blocks(stream, sid, win, cal_key, cal)
    Xs = ((np.log1p(np.abs(X)) - mean) / std).astype(np.float32)
    with torch.no_grad():
        logits = net(torch.from_numpy(Xs))
        P = torch.softmax(logits, 1).numpy()
    return times, P


# ----------------------------------------------------------------------------- decoders + scoring
def rc_namespace(rc, **over):
    ns = types.SimpleNamespace(**{k: getattr(rc, k) for k in dir(rc) if k.isupper()})
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def decode(kind, rc, times, P, labels):
    """-> (eff labels, conf) for the gate"""
    import engine as E
    if kind == "hmm":
        dec = E.StickyDecoder(rc)
        post = np.vstack([dec.step(p, labels) for p in P])
    else:
        post = LS.moving_average(P, 5)
    idx = post.argmax(1)
    conf = post.max(1)
    eff = [labels[i] if c >= rc.MIN_CONFIDENCE else "REST" for i, c in zip(idx, conf)]
    return eff, conf


def event_pred(stream, times, stable, ev):
    """dominant non-REST stable answer inside the event (REST if there is none)."""
    cnt = collections.Counter(s for t, s in zip(times, stable) if ev.t_start <= t <= ev.t_end + 0.3 and s != "REST")
    return cnt.most_common(1)[0][0] if cnt else "REST"


def score_config(stream, times, P, labels, rc, kind, gate_over):
    rcg = rc_namespace(rc, **gate_over)
    eff, conf = decode(kind, rcg, times, P, labels)
    stable, fires = LS.run_gate(rcg, times, eff, conf, labels)
    sc = LS.score_stream(stream, times, stable, fires, shown=eff)
    preds = [(ev.label, event_pred(stream, times, stable, ev)) for ev in stream.events]
    # steady-state window accuracy (raw argmax) inside each event, first 0.7 s skipped
    ok = tot = 0
    raw = P.argmax(1)
    for ev in stream.events:
        for t, i in zip(times, raw):
            if ev.t_start + 0.7 <= t <= ev.t_end:
                tot += 1
                ok += int(labels[i] == ev.label)
    return sc, preds, (ok, tot)


GATES = {
    "hmm_balanced": ("hmm", {}),
    "legacy_balanced": ("legacy", {}),
    "legacy_oldgate": ("legacy", {"MIN_CONFIDENCE": 0.65, "STABLE_PREDICTIONS": 3, "CONFIRM_S": 0.3}),
}


def aggregate(items):
    """items: [(Score, preds, (ok,tot))] -> metric dict (events pooled)."""
    lat, rel, first = [], [], []
    ev = miss = wf = sf = 0
    ph = ws = wr = 0.0
    conf = collections.defaultdict(collections.Counter)
    ok = tot = 0
    for sc, preds, (o, t) in items:
        ev += sc.events
        miss += sc.missed
        wf += sc.wrong_fire
        sf += sc.stray_fire
        ph += sc.phantom_s
        ws += sc.wrong_shown_s
        wr += sc.wrong_runs
        lat += sc.latency
        rel += sc.release
        first += sc.first_fire
        ok += o
        tot += t
        for a, b in preds:
            conf[a][b] += 1
    pct = lambda v, q: float(np.percentile(v, q)) if len(v) else None
    per_g = {g: {"n": int(sum(c.values())), "hit": float(c[g] / max(1, sum(c.values())))} for g, c in conf.items()}
    return {
        "events": ev, "hit": 100.0 * (ev - miss) / max(1, ev),
        "correct_pct": 100.0 * sum(conf[g][g] for g in conf) / max(1, sum(sum(c.values()) for c in conf.values())),
        "latency_med": pct(lat, 50), "latency_p90": pct(lat, 90),
        "release_med": pct(rel, 50),
        "phantom_s": ph / max(1, ev), "wrong_shown_s": ws / max(1, ev), "wrong_runs": wr / max(1, ev),
        "wrong_fire": wf / max(1, ev), "stray_fire": sf / max(1, ev),
        "window_acc": 100.0 * ok / max(1, tot),
        "confusion": {a: dict(c) for a, c in conf.items()}, "per_gesture": per_g,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    import robot_config as rc
    import engine as E
    E.init_emg_app(rc)
    held = held_recordings()
    streams = make_streams(held)
    cals = eval_calibrations()
    print("held recordings", len(held), {k: len(v) for k, v in streams.items()},
          "events", {k: sum(len(s.events) for s in v) for k, v in streams.items()})
    result = {"meta": {"held": len(held), "events": {k: sum(len(s.events) for s in v) for k, v in streams.items()},
                       "sweep_iso": cals["sweep_iso"], "gates": {k: v[1] for k, v in GATES.items()},
                       "rc": {"MIN_CONFIDENCE": rc.MIN_CONFIDENCE, "STABLE_PREDICTIONS": rc.STABLE_PREDICTIONS,
                              "CONFIRM_S": rc.CONFIRM_S}},
              "models": {}}
    for variant in (a.only or VARIANTS):
        for seed in a.seeds:
            path = os.path.join(ZOO, f"CMP_{variant.upper()}_s{seed}-nn-gru", "model.pt")
            if os.environ.get("GRU_EVAL_MOCK"):          # layout test only: the DEPLOYED (in-sample) models
                mid = {"zoo": "nn-gru", "sv": "ROB_CONTROL_V2-nn-gru"}.get(variant, "ROB_CONTROL_%s-nn-gru" % variant.upper())
                path = os.path.join(SRC, "models", "zoo", mid, "model.pt")
            if not os.path.exists(path):
                print("missing", path)
                continue
            net, labels, win, mean, std = load_net(path)
            entry = {"win_samples": win, "labels": labels, "sets": {}}
            sets = {"S6": ("derived", streams["S6"]), "S6sw": ("sweeps", [s for s in streams["S6"] if s.person == "Dano"]),
                    "S6d": ("derived", [s for s in streams["S6"] if s.person == "Dano"])}
            if KNOWS_UPDOWN[variant]:
                sets["S8"] = ("derived", streams["S8"])
                sets["S8sw"] = ("sweeps", streams["S8"])
            for sname, (calmode, strs) in sets.items():
                cfg_items = {g: [] for g in GATES}
                replay_done = set()
                for si, st in enumerate(strs):
                    cal_list = ([("d", cals["derived"][st.person])] if calmode == "derived"
                                else [(f"sw{i}", c) for i, c in enumerate(cals["sweeps"])])
                    for ck, cal in cal_list:
                        sid = (sname if calmode == "derived" else "x", si, id(st))
                        times, P = probs_for(net, labels, win, mean, std, st, (id(st),), ck, cal)
                        for g, (kind, over) in GATES.items():
                            cfg_items[g].append(score_config(st, times, P, labels, rc, kind, over))
                        if sname in ("S8", "S6") and calmode == "derived" and st.person == "Dano":
                            entry.setdefault("replay", {}).setdefault(sname, [])
                            for ev in st.events:
                                if ev.label in ("WAVE_RIGHT", "UP", "OPEN", "DOWN") and (sname, ev.label) not in replay_done:
                                    replay_done.add((sname, ev.label))
                                    eff, conf = decode("hmm", rc, times, P, labels)
                                    stable, _f = LS.run_gate(rc, times, eff, conf, labels)
                                    m = (times >= ev.t_start - 1.2) & (times <= ev.t_end + 1.2)
                                    entry["replay"][sname].append({
                                        "label": ev.label, "t0": float(ev.t_start), "t1": float(ev.t_end),
                                        "times": [round(float(x), 3) for x in times[m]],
                                        "P": [[round(float(v), 3) for v in row] for row in P[m]],
                                        "stable": [stable[i] for i in np.flatnonzero(m)]})
                entry["sets"][sname] = {g: aggregate(v) for g, v in cfg_items.items()}
            result["models"][f"{variant}_s{seed}"] = entry
            m = entry["sets"]["S6"]["hmm_balanced"]
            print(f"{variant} s{seed} win={win}  S6 hmm: hit {m['hit']:.0f}%  correct {m['correct_pct']:.0f}%  "
                  f"lat {m['latency_med']}  phantom {m['phantom_s']:.2f}")
    with open(os.path.join(OUT, "eval_mock.json" if os.environ.get("GRU_EVAL_MOCK") else "eval.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print("written", os.path.join(OUT, "eval.json"))


if __name__ == "__main__":
    main()
