"""
Cut free takes into labelled clips with REAL rest context, from the signal itself.

Per take: calibrated (derived, per person) mean level over channels -> smoothed envelope ->
rest level = low percentile -> threshold with hysteresis -> active spans. Each span becomes an
ordinary stage-raw recording = [pad before | gesture | pad after] with label_start_index /
label_end_index around the gesture (what UP/DOWN already have), so training sees real transitions.

    python tools/cut_takes.py plot  <take.npz> ...        # PNG with the proposed cuts, nothing written
    python tools/cut_takes.py write <take.npz> ...        # write clips through DatasetWriter
The take itself is never touched (safety rule 9).
"""
import os, sys, json, glob
import numpy as np
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC)
import emg_dataset_tool as T

PAD_S = 0.4          # context kept before/after the gesture
MIN_S, MAX_S = 0.8, 6.0
MERGE_S = 0.6        # gaps shorter than this inside one gesture are bridged
HI, LO = 0.35, 0.18  # fractions of (p95 - rest) for start / stay (hysteresis)


def envelope(emg, t, cal):
    x = T.apply_calibration(np.asarray(emg, float), cal) if cal else np.asarray(emg, float)
    e = x.mean(1)
    dt = float(np.median(np.diff(t))); k = max(1, int(round(0.2 / dt)))
    return np.convolve(e, np.ones(k) / k, mode="same")


def find_spans(e, t):
    rest = float(np.percentile(e, 15)); top = float(np.percentile(e, 97))
    hi, lo = rest + HI * (top - rest), rest + LO * (top - rest)
    on, spans, start = False, [], 0
    for i, v in enumerate(e):
        if not on and v >= hi:
            on, start = True, i
        elif on and v < lo:
            on = False; spans.append([start, i])
    if on: spans.append([start, len(e)])
    # walk each start back / end forward while still above lo (hysteresis tails)
    merged = []
    for a, b in spans:
        if merged and t[a] - t[merged[-1][1] - 1] < MERGE_S: merged[-1][1] = b
        else: merged.append([a, b])
    out = [(a, b) for a, b in merged if MIN_S <= t[b - 1] - t[a] <= MAX_S]
    return out, rest, hi, lo


def load(path):
    z = np.load(path, allow_pickle=True)
    return dict(emg=z["emg"], t=np.asarray(z["t_rel"], float), tu=np.asarray(z["t_unix"], float),
                label=str(z["label"]), person=str(z["person_id"]), session=str(z["session_id"]))


def plot(paths):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    recs = T.load_dataset(os.path.join(SRC, "datasets"), stage="raw")
    for p in paths:
        d = load(p)
        c = T.calibration_from_recordings(recs, d["person"]); cal = T.resolve_calibration(c, "affine")
        e = envelope(d["emg"], d["t"], cal); spans, rest, hi, lo = find_spans(e, d["t"])
        fig, ax = plt.subplots(figsize=(14, 3)); ax.plot(d["t"], e, lw=.8)
        ax.axhline(hi, c="g", ls="--"); ax.axhline(lo, c="orange", ls="--")
        for a, b in spans: ax.axvspan(d["t"][a], d["t"][b - 1], color="r", alpha=.2)
        ax.set_title(f"{d['label']}: {len(spans)} spans, median {np.median([d['t'][b-1]-d['t'][a] for a,b in spans]) if spans else 0:.1f}s")
        out = os.path.join(SRC, "results", "cut", os.path.basename(p).replace(".npz", ".png")); fig.savefig(out, dpi=80, bbox_inches="tight")
        print(out, len(spans), "spans")


def write(paths):
    from emg_app.recording import DatasetWriter, Recording
    import emg_app.config as cfg
    from emg_app.recording import STAGE_RAW
    recs = T.load_dataset(os.path.join(SRC, "datasets"), stage="raw")
    for p in paths:
        d = load(p)
        c = T.calibration_from_recordings(recs, d["person"]); cal = T.resolve_calibration(c, "affine")
        e = envelope(d["emg"], d["t"], cal); spans, *_ = find_spans(e, d["t"])
        cfg.PERSON_ID, cfg.SESSION_ID = d["person"], d["session"]
        w = DatasetWriter(os.path.join(SRC, "datasets"), d["person"], d["session"])
        meta_p = json.load(open(p.replace(".npz", "_meta.json"), encoding="utf-8")) if os.path.exists(p.replace(".npz", "_meta.json")) else {}
        n = 0
        for a, b in spans:
            dt = float(np.median(np.diff(d["t"]))); pad = int(round(PAD_S / dt))
            s, f = max(0, a - pad), min(len(e), b + pad)
            meta = {"emg_mode": meta_p.get("emg_mode", cfg.EMG_MODE), "handedness": meta_p.get("handedness", cfg.HANDEDNESS),
                    "arm_worn_on": meta_p.get("arm_worn_on", cfg.ARM_WORN_ON), "device": meta_p.get("device", cfg.DEVICE_NAME),
                    "capture_style": "cut_from_take", "selected_by_operator": False, "auto_cut": "cut_takes.py",
                    "parent_take_uid": meta_p.get("uid", ""), "parent_take_label": d["label"],
                    "parent_take_file": os.path.basename(p), "take_start_index": int(s), "take_end_index": int(f)}
            clip = Recording(emg=d["emg"][s:f].copy(), timestamps=d["tu"][s:f].copy(), label=d["label"], person_id=d["person"],
                             session_id=d["session"], repetition=w.next_repetition(d["label"]), stage=STAGE_RAW,
                             label_start_index=int(a - s), label_end_index=int(b - s), meta=meta)
            w.save(clip, STAGE_RAW); n += 1
        print(f"{os.path.basename(p)[:30]}: wrote {n} clips")


if __name__ == "__main__":
    cmd, paths = sys.argv[1], sys.argv[2:]
    paths = [q for a in paths for q in sorted(glob.glob(a))]
    plot(paths) if cmd == "plot" else write(paths)
