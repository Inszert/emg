"""
gru_versions_train.py -- train ONE GRU version on the common split (tools/gru_versions_split.py).

    python tools/gru_versions_train.py <variant> <seed> [--epochs 60] [--multi-calib 6]

Variants (the recipe of each version, everything else identical):
    zoo   plain zoo `nn-gru` recipe: 5 people (incl. Barbora), 6 gestures, plain windows (0.7 s)
    sv    "with V": the robot data (4 people, 8 gestures incl. UP/DOWN), plain windows, ONE calibration
    v1    V1: sv + Dano's old POINT/FINGERS_IN_HLAFWAY instead of UP/DOWN, windows repeated under K real sweeps
    v2    V2: robot data incl. UP/DOWN, windows repeated under K real sweeps
    v3    V3: v2 + stitched streams with rest<->gesture transitions (NN window 1.0 s, as it really was)
    v4    V4: v3 + the auto-cut clips from free takes
    v4w   V4W: v4 with the NN window 0.7 s (the fix)

Everything goes through training/train_rob_control.py (the real recipe code). Models are saved in
results/gru_versions/zoo/ (NOT models/zoo), logs in results/gru_versions/logs/. Run as a subprocess
per (variant, seed): the module state is patched here.
"""
from __future__ import annotations

import functools
import os
import sys

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (SRC, os.path.join(SRC, "training"), os.path.join(SRC, "tools"), os.path.join(SRC, "robot_control")):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = os.path.join(SRC, "results", "gru_versions")
VARIANTS = {
    #        root   people                                          extra args
    "zoo": ("zoo", ("Barbora", "Betka", "Bruno", "Dano", "Miso"), []),
    "sv": ("rv", ("Dano", "Betka", "Bruno", "Miso"), []),
    "v1": ("rv1", ("Dano", "Betka", "Bruno", "Miso"), ["multi"]),
    "v2": ("rv", ("Dano", "Betka", "Bruno", "Miso"), ["multi"]),
    "v3": ("rv", ("Dano", "Betka", "Bruno", "Miso"), ["multi", "--transitions", "--stream-repeats", "2"]),
    "v4": ("rv4", ("Dano", "Betka", "Bruno", "Miso"), ["multi", "--transitions", "--stream-repeats", "2"]),
    "v4w": ("rv4", ("Dano", "Betka", "Bruno", "Miso"),
            ["multi", "--transitions", "--stream-repeats", "2", "--window", "0.7"]),
}


def main(argv):
    variant, seed = argv[0], int(argv[1])
    epochs, k = 60, 6
    if "--epochs" in argv:
        epochs = int(argv[argv.index("--epochs") + 1])
    if "--multi-calib" in argv:
        k = int(argv[argv.index("--multi-calib") + 1])
    root_name, people, extra = VARIANTS[variant]
    import train_rob_control as R
    import nn_cv
    from emg_app import zoo

    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    zroot = os.path.join(OUT, "zoo")
    os.makedirs(zroot, exist_ok=True)
    zoo.zoo_root = lambda models_dir=None: zroot
    R.PEOPLE = tuple(people)
    R.PROGRESS = os.path.join(OUT, "logs", f"progress_{variant}_s{seed}.json")
    R.LOG = os.path.join(OUT, "logs", f"{variant}_s{seed}.log")
    nn_cv.fit_final = functools.partial(nn_cv.fit_final, seed=seed)
    import train_zoo as Z
    Z.nn_cv = nn_cv

    args = ["--nn-only", "--no-cv", "--epochs", str(epochs),
            "--root", os.path.join(OUT, "roots", root_name),
            "--prefix", f"CMP_{variant.upper()}", "--suffix", f"_s{seed}"]
    for a in extra:
        if a == "multi":
            args += ["--multi-calib", str(k), "--holdout-last", "2"]
        else:
            args.append(a)
    R.main(args)


if __name__ == "__main__":
    main(sys.argv[1:])
