"""
gru_versions_split.py -- ONE held-out split of recordings, and the scratch dataset roots every GRU
version is trained on, so that all versions are compared on the SAME unseen recordings.

    python tools/gru_versions_split.py          # writes results/gru_versions/split.json + roots/

* The pool the split is drawn from = the ORIGINAL recordings (not the auto-cut clips of 2026-12-04),
  four people (Dano, Betka, Bruno, Miso). Per person and gesture the NEWEST 2 recordings are held
  out (UP / DOWN: 8; REST: the newest 1) -- tools/live_sim_experiments.split.
* Held-out recordings, and every auto-cut clip that comes from the same free take as a held-out
  recording, are removed from EVERY training root.
* Nothing under datasets/ is touched: each root is a filtered COPY (csv/npz/json of the kept
  recordings + calibration files), built under results/gru_versions/roots/.

Roots
    zoo   Barbora Betka Bruno Dano Miso, 6 gestures (no UP/DOWN), no auto clips   -> GRU "bez V"
    rv    Betka Bruno Dano Miso, 8 gestures incl. UP/DOWN, no auto clips          -> "s V", V2, V3
    rv1   same people, 6 gestures + Dano's old POINT / FINGERS_IN_HLAFWAY (from _deleted) -> V1
    rv4   like rv + the auto-cut clips (minus overlaps with held-out)             -> V4, V4W
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (SRC, os.path.join(SRC, "robot_control"), os.path.join(SRC, "tools"), os.path.join(SRC, "training")):
    if p not in sys.path:
        sys.path.insert(0, p)

import emg_dataset_tool as T                                         # noqa: E402

OUT = os.path.join(SRC, "results", "gru_versions")
ROOTS = os.path.join(OUT, "roots")
DATA = os.path.join(SRC, "datasets")
PEOPLE4 = ("Dano", "Betka", "Bruno", "Miso")
PEOPLE5 = ("Barbora", "Betka", "Bruno", "Dano", "Miso")
UID_RE = re.compile(r"_([0-9a-f]{8})_(?:raw|trimmed)")
OLD_LABELS = ("POINT", "FINGERS_IN_HLAFWAY")


def hold_split(recs):
    """(train, held) over the given recordings -- same rule as live_sim_experiments.split."""
    import live_sim_experiments as X
    return X.split([r for r in recs if r.person_id in PEOPLE4])


def build_split():
    recs = T.load_dataset(DATA, stage="raw")
    auto = [r for r in recs if (r.meta or {}).get("auto_cut")]
    orig = [r for r in recs if not (r.meta or {}).get("auto_cut")]
    _train, held = hold_split(orig)
    held_uids = {r.uid for r in held}
    held_takes = {(r.meta or {}).get("parent_take_uid") for r in held} - {None}
    clash = [r.uid for r in auto if (r.meta or {}).get("parent_take_uid") in held_takes]
    info = {
        "held": [{"uid": r.uid, "person": r.person_id, "label": r.label, "n": int(r.n_samples),
                  "sec": round(float(r.duration), 2)} for r in held],
        "n_auto_clips": len(auto), "auto_clash_with_held": clash,
        "auto_uids": [r.uid for r in auto],
        "rule": "newest 2 original recordings per person+gesture (UP/DOWN 8, REST 1) of "
                "Dano/Betka/Bruno/Miso; auto-cut clips never held out; clips from the same free "
                "take as a held-out recording would be dropped from training",
    }
    return info, held_uids, set(clash)


def _copy_filtered(dst, people, drop_labels, drop_uids, extra_old=False):
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    n = 0
    for person in people:
        pdir = os.path.join(DATA, person)
        if not os.path.isdir(pdir):
            continue
        for name in os.listdir(pdir):
            full = os.path.join(pdir, name)
            if os.path.isfile(full):
                os.makedirs(os.path.join(dst, person), exist_ok=True)
                shutil.copy2(full, os.path.join(dst, person, name))
            elif os.path.isdir(full) and not name.startswith("_"):
                for g in os.listdir(full):
                    gdir = os.path.join(full, g)
                    if g.startswith("_") or not os.path.isdir(gdir):
                        if os.path.isfile(gdir):
                            os.makedirs(os.path.join(dst, person, name), exist_ok=True)
                            shutil.copy2(gdir, os.path.join(dst, person, name, g))
                        continue
                    if g in drop_labels:
                        continue
                    for fn in os.listdir(gdir):
                        m = UID_RE.search(fn)
                        if m and m.group(1) in drop_uids:
                            continue
                        os.makedirs(os.path.join(dst, person, name, g), exist_ok=True)
                        shutil.copy2(os.path.join(gdir, fn), os.path.join(dst, person, name, g, fn))
                        n += 1
        if extra_old and person == "Dano":
            # Dano's quarantined POINT / FINGERS_IN_HLAFWAY recordings (V1's two gestures), COPIED in
            ddir = os.path.join(DATA, "Dano", "session_01", "_deleted")
            for fn in os.listdir(ddir) if os.path.isdir(ddir) else []:
                for lab in OLD_LABELS:
                    if fn.startswith(lab + "_rep"):
                        tgt = os.path.join(dst, "Dano", "session_01", lab)
                        os.makedirs(tgt, exist_ok=True)
                        shutil.copy2(os.path.join(ddir, fn), os.path.join(tgt, fn))
                        n += 1
    return n


def main():
    os.makedirs(ROOTS, exist_ok=True)
    info, held_uids, clash = build_split()
    auto_uids = set(info["auto_uids"])
    spec = {
        "zoo": (PEOPLE5, {"UP", "DOWN"}, held_uids | auto_uids, False),
        "rv": (PEOPLE4, set(), held_uids | auto_uids, False),
        "rv1": (PEOPLE4, {"UP", "DOWN"}, held_uids | auto_uids, True),
        "rv4": (PEOPLE4, set(), held_uids | clash, False),
    }
    info["roots"] = {}
    for name, (people, drop_labels, drop_uids, old) in spec.items():
        n = _copy_filtered(os.path.join(ROOTS, name), people, drop_labels, drop_uids, old)
        info["roots"][name] = {"files_copied": n, "people": list(people),
                               "dropped_labels": sorted(drop_labels)}
        print(f"root {name}: {n} files")
    with open(os.path.join(OUT, "split.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    from collections import Counter
    c = Counter((h["person"], h["label"]) for h in info["held"])
    print("held-out recordings:", len(info["held"]), "auto clash:", len(clash))
    for k in sorted(c):
        print(" ", k, c[k])


if __name__ == "__main__":
    main()
