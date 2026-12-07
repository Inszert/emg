"""Device selection, the COMPUTE banner, memory probes. Fails loudly, never falls back silently."""
from __future__ import annotations

import os
import sys


def have(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def torch_or_none():
    try:
        import torch
        return torch
    except Exception:
        return None


def resolve_device(requested: str = "auto") -> str:
    """'auto' -> cuda if usable else cpu.  'cuda' requested but missing -> SystemExit (never a silent fallback)."""
    requested = (requested or "auto").lower()
    if requested not in ("auto", "cuda", "cpu"):
        raise SystemExit(f"--device must be auto, cuda or cpu (got {requested!r})")
    torch = torch_or_none()
    if requested == "cpu":
        return "cpu"
    ok = bool(torch is not None and torch.cuda.is_available())
    if requested == "cuda" and not ok:
        why = "torch is not installed" if torch is None else "torch.cuda.is_available() is False (CPU-only torch build, or no driver/GPU)"
        raise SystemExit(
            "\n" + "=" * 70 + f"\nCUDA was requested (--device cuda) but is NOT available: {why}.\n"
            "Install a CUDA build of torch, e.g.\n"
            "  python -m pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
            "(adapt cu128 to your GPU/driver), or run with --device cpu / --device auto.\n" + "=" * 70)
    return "cuda" if ok else "cpu"


def device_info(device: str) -> dict:
    torch = torch_or_none()
    info = {"device": device, "torch": getattr(torch, "__version__", None)}
    if torch is not None and device == "cuda":
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        info.update(gpu=p.name, vram_total_mb=round(total / 2**20), vram_free_mb=round(free / 2**20),
                    capability=f"{p.major}.{p.minor}", cuda=torch.version.cuda)
    return info


def banner(device: str) -> str:
    i = device_info(device)
    if device == "cuda":
        line = f">>> GPU <<<  {i['gpu']}  VRAM {i['vram_free_mb']}/{i['vram_total_mb']} MB free  CUDA {i['cuda']}  torch {i['torch']}"
    else:
        line = f">>> CPU <<<  torch {i['torch']}  (classic models always run on the CPU)"
    title = "COMPUTE"
    w = max(len(line), len(title)) + 4
    return "\n".join(["+" + "-" * (w - 2) + "+", "| " + title.ljust(w - 4) + " |", "| " + line.ljust(w - 4) + " |", "+" + "-" * (w - 2) + "+"])


def free_vram_mb() -> float:
    torch = torch_or_none()
    if torch is None or not torch.cuda.is_available():
        return 0.0
    return torch.cuda.mem_get_info()[0] / 2**20


def total_vram_mb() -> float:
    torch = torch_or_none()
    if torch is None or not torch.cuda.is_available():
        return 0.0
    return torch.cuda.mem_get_info()[1] / 2**20


def peak_vram_mb() -> float:
    torch = torch_or_none()
    if torch is None or not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 2**20


def reset_peak_vram():
    torch = torch_or_none()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def ram_mb() -> float:
    """Resident memory of this process now (psutil if present, else platform fallbacks)."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except Exception:
        pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 if sys.platform != "darwin" else r / 2**20
    except Exception:
        pass
    try:  # Windows without psutil
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t),
                        ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.WorkingSetSize / 2**20
    except Exception:
        return float("nan")


class RamPeak:
    """Tracks the max of ram_mb() over calls (call .tick() at phase boundaries)."""

    def __init__(self):
        self.peak = ram_mb()

    def tick(self):
        v = ram_mb()
        if v == v:
            self.peak = max(self.peak, v)
        return self.peak


def is_oom(exc: BaseException) -> bool:
    torch = torch_or_none()
    if torch is not None and isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def empty_cache():
    torch = torch_or_none()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
