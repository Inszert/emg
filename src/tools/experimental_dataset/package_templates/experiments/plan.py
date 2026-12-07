"""Experiment plan: defaults + 6 phases (plan.yaml) expanded into run specs with one-factor-at-a-time logic.

plan.yaml layout
    defaults: {...}            values every run starts from
    seeds: [0, 1, 2]
    phases:
      <n>:
        title: ...
        base: {...}            overrides on defaults for this phase
        runs:   [ {name: ..., <overrides>} ]                 explicit runs (each = base + overrides)
        ofat:   [ {name: ..., key: <spec key>, values: [...], with: {...}} ]   base with ONE key changed per value
        ofat_base: {...}       optional extra overrides for the ofat block (e.g. a different baseline model)
Every spec is expanded over seeds and (unless it fixes its own scheme) over the two honest schemes ("twins"):
person_holdout (reports T1, T2) and default (reports T3), see data.py.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os

import yaml

from . import classic as classic_mod
from .models import MODEL_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))

BUILTIN_DEFAULTS = dict(
    model="cnn1d", rep="raw", channels=None, img=32, pre=["raw"], norm="zscore", window_ms=500, overlap=0.5, size="small",
    epochs=12, batch_size=0, lr=2e-3, label_mode="soft", class_weights="balanced", train_categories="orig+cons",
    scheme="person_holdout", calibration="off", aug=[], aug_p=0.5, seed=0, features=["mav", "rms", "var", "wl", "zc", "ssc", "iemg", "wamp"],
    eval_max_windows=24, max_windows_epoch=200000, max_windows_per_sample=None, patience=4, data_seed=0, eval_max_samples=50000,
)
NON_HASH = {"phase", "name", "label", "tags", "id", "group", "twin", "also_in_phases"}


def kind_of(model: str) -> str:
    if model == "ensemble":
        return "ensemble"
    if model in MODEL_NAMES:
        return "nn"
    if model in classic_mod.CLASSIC:
        return "classic"
    raise ValueError(f"unknown model {model!r}. neural: {MODEL_NAMES}; classic: {classic_mod.CLASSIC}; or 'ensemble'")


def canon(spec: dict) -> dict:
    s = dict(spec)
    if isinstance(s.get("rep"), str):
        s["rep"] = [s["rep"]]
    if isinstance(s.get("pre"), str):
        s["pre"] = [s["pre"]]
    if isinstance(s.get("aug"), str):
        s["aug"] = [s["aug"]] if s["aug"] else []
    s["aug"] = list(s.get("aug") or [])
    if s.get("channels") == "all":
        s["channels"] = None
    if s.get("calibration") in (False, None):   # YAML 1.1 reads an unquoted off as False
        s["calibration"] = "off"
    return s


def spec_hash(spec: dict, drop=()) -> str:
    d = {k: v for k, v in canon(spec).items() if k not in NON_HASH and k not in drop}
    return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]


def load_plan(path: str | None = None) -> dict:
    path = path or os.path.join(HERE, "plan.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _one(defaults, base, over, phase, name, label):
    s = copy.deepcopy(defaults)
    s.update(copy.deepcopy(base))
    s.update(copy.deepcopy(over))
    s["phase"], s["name"], s["label"] = int(phase), name, label
    return canon(s)


def expand_phase(plan: dict, phase: int) -> list:
    defaults = {**BUILTIN_DEFAULTS, **(plan.get("defaults") or {})}
    ph = plan["phases"][phase]
    base = ph.get("base") or {}
    out = []
    for r in ph.get("runs") or []:
        r = dict(r)
        name = r.pop("name")
        out.append(_one(defaults, base, r, phase, name, "explicit"))
    for f in ph.get("ofat") or []:
        key, vals, w = f["key"], f["values"], f.get("with") or {}
        ob = {**(ph.get("ofat_base") or {}), **(f.get("base") or {})}
        for v in vals:
            nm = f.get("name", key)
            out.append(_one(defaults, {**base, **ob}, {**w, key: v}, phase, nm, f"{key}={_short(v)}"))
    return out


def _short(v):
    if isinstance(v, (list, tuple)):
        return "+".join(str(x) for x in v) if v else "none"
    return str(v)


def expand(plan: dict, phases=None, seeds=None, schemes="both", overrides: dict | None = None) -> list:
    """All runs: phase specs x seeds x scheme twins, de-duplicated by spec hash, ordered seed-major (so a time budget
    always leaves complete seed-0 coverage)."""
    seeds = seeds if seeds is not None else plan.get("seeds", [0, 1, 2])
    phases = phases or sorted(plan["phases"])
    runs, seen = [], {}
    for ph in phases:
        for sp in expand_phase(plan, ph):
            if overrides:
                sp.update(overrides)
            for sd in seeds:
                schs = [sp["scheme"]]
                if sp["scheme"] == "person_holdout" and schemes == "both":
                    schs = ["person_holdout", "default"]
                elif sp["scheme"] == "person_holdout" and schemes == "default":
                    schs = ["default"]
                for sc in schs:
                    s = dict(sp)
                    s["seed"], s["scheme"] = sd, sc
                    s["kind"] = kind_of(s["model"])
                    h = spec_hash(s)
                    s["id"] = h
                    s["group"] = spec_hash(s, drop=("seed",))
                    s["twin"] = spec_hash(s, drop=("seed", "scheme"))
                    if h in seen:
                        seen[h]["also_in_phases"] = sorted(set(seen[h].get("also_in_phases", [seen[h]["phase"]]) + [s["phase"]]))
                        continue
                    seen[h] = s
                    runs.append(s)
    runs.sort(key=lambda r: (r["seed"], r["phase"]))
    return runs


def select_runs(runs, only: list | None):
    if not only:
        return runs
    out = []
    for r in runs:
        for o in only:
            if r["id"].startswith(o) or o.lower() in r["name"].lower() or o.lower() == r["label"].lower():
                out.append(r)
                break
    return out
