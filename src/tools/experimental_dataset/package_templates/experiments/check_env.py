"""Environment check:  python -m experiments.check_env [--root <dataset>] [--device auto|cuda|cpu]

Prints Python / library versions, optional packages (with what is skipped without them), the GPU, RAM, disk, whether the
dataset package is found, and runs a few-second forward/backward pass on the device.  Exit code 1 if something REQUIRED is missing.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
import time

from . import env


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m experiments.check_env")
    ap.add_argument("--root", default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    bad = 0
    print(f"python {platform.python_version()} on {platform.platform()}")
    req = ["numpy", "pandas", "pyarrow", "yaml", "scipy", "matplotlib", "sklearn", "torch"]
    opt = {"xgboost": "XGBoost runs are skipped", "lightgbm": "LightGBM runs are skipped", "psutil": "RAM is read through resource/ctypes",
           "torchvision": "ResNet18/EfficientNet-B0 use the package's own small versions", "pywt": "not needed (own wavelet code)",
           "pyts": "not needed (own GAF/RP/MTF code)"}
    for m in req:
        try:
            mod = __import__(m)
            print(f"  [ok]      {m} {getattr(mod, '__version__', '')}")
        except Exception as e:
            print(f"  [MISSING] {m}  ({type(e).__name__}) -> pip install {'pyyaml' if m == 'yaml' else 'scikit-learn' if m == 'sklearn' else m}")
            bad += 1
    for m, why in opt.items():
        print(f"  [{'ok' if env.have(m) else 'absent'}]".ljust(12) + f" {m}" + ("" if env.have(m) else f"  (optional: {why})"))
    try:
        dev = env.resolve_device(a.device)
    except SystemExit as e:
        print(e)
        return 1
    print(env.banner(dev))
    if dev == "cuda":
        print(f"  free VRAM {env.free_vram_mb():.0f} MB / {env.total_vram_mb():.0f} MB")
    print(f"  RAM in use by this process: {env.ram_mb():.0f} MB")
    try:
        import psutil
        vm = psutil.virtual_memory()
        print(f"  system RAM: {vm.total / 2 ** 30:.1f} GB total, {vm.available / 2 ** 30:.1f} GB available")
    except Exception:
        pass
    du = shutil.disk_usage(os.getcwd())
    print(f"  disk free here: {du.free / 2 ** 30:.1f} GB (results, checkpoints and caches are written under experiment_results/)")
    from . import data as D
    try:
        root = D.find_root(a.root)
        meta = D.read_meta(root)
        print(f"  dataset: {root}  ({len(meta):,} samples in metadata, shards {'present' if os.path.isdir(os.path.join(root, 'dataset')) else 'MISSING'})")
    except Exception as e:
        print(f"  dataset: NOT FOUND ({e})")
        bad += 1
    try:
        import torch
        from . import models, representations
        t0 = time.time()
        rep = representations.Representations(["raw", "stft"], 25, None, 32).to(dev)
        net = models.build_model("multibranch", rep.out_specs, size="small").to(dev)
        x = torch.rand(16, 25, 8, device=dev) * 500
        loss = net(rep(x)).sum()
        loss.backward()
        if dev == "cuda":
            torch.cuda.synchronize()
        print(f"  forward/backward test on {dev}: ok ({time.time() - t0:.1f}s)")
    except Exception as e:
        print(f"  forward/backward test FAILED: {type(e).__name__}: {e}")
        bad += 1
    print("RESULT:", "PASS" if not bad else f"FAIL ({bad} problem(s))")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
