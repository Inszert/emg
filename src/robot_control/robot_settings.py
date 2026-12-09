"""robot_settings.py -- the settings the SETTINGS window edits, kept in
robot_control/robot_settings.json (only values that differ from robot_config.py).

Qt-free. Hard caps are enforced HERE, so a typo in the window or in the json file can
never widen a limit past what the robot / the helper allows:
  * the target box (LIMITS) must lie inside the helper's own BRIDGE_LIMITS,
  * joint limits must lie inside the Magician's published ranges,
  * speed is 1-100 %.
"""
from __future__ import annotations

import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "robot_settings.json")

# the Magician's own joint ranges (degrees) -- the most JOINT_LIMITS may be set to
PHYSICAL_JOINTS = {"j1": (-136.0, 136.0), "j2": (-8.0, 85.0), "j3": (-20.0, 90.0)}
BASE_CAP = (-136.0, 136.0)
REACH_CAP = (100.0, 340.0)

# (group, rc name, sub key, label, kind, lo, hi, step, unit)
#   kind: "int" | "float";  sub key: None, a dict key, or ("tuple", index)
FIELDS = [
    ("ROBOT", "BRIDGE_SPEED_PERCENT", None, "Robot speed", "int", 1, 100, 1, "%"),
    ("ROBOT", "GRIP_MIN_INTERVAL_S", None, "Pause between gripper/sucker switches", "float", 0, 60, 0.5, "s"),
    ("PICTURE", "SIM_SPEED", "base_deg_s", "Simulation: turn speed", "float", 5, 360, 5, "deg/s"),
    ("PICTURE", "SIM_SPEED", "mm_s", "Simulation: move speed", "float", 5, 500, 5, "mm/s"),
    ("SMOOTH MODE (while a gesture is held)", "SMOOTH_SPEED", "base_deg_s", "Turn speed", "float", 2, 120, 1, "deg/s"),
    ("SMOOTH MODE (while a gesture is held)", "SMOOTH_SPEED", "mm_s", "Move speed", "float", 2, 200, 1, "mm/s"),
    ("SMOOTH MODE (while a gesture is held)", "SMOOTH_MAX_LEAD_MM", None, "Real robot: target may run ahead by", "float", 5, 100, 1, "mm"),
    ("SMOOTH MODE (while a gesture is held)", "SMOOTH_GAP_S", None, "Gap between gestures kept moving", "float", 0.0, 2.0, 0.05, "s"),
    ("TARGET LIMITS (app)", "LIMITS", ("base_deg", 0), "Base angle min", "float", -136, 136, 1, "deg"),
    ("TARGET LIMITS (app)", "LIMITS", ("base_deg", 1), "Base angle max", "float", -136, 136, 1, "deg"),
    ("TARGET LIMITS (app)", "LIMITS", ("reach_mm", 0), "Reach min", "float", 100, 340, 1, "mm"),
    ("TARGET LIMITS (app)", "LIMITS", ("reach_mm", 1), "Reach max", "float", 100, 340, 1, "mm"),
    ("TARGET LIMITS (app)", "LIMITS", ("z_mm", 0), "Height min", "float", -110, 170, 1, "mm"),
    ("TARGET LIMITS (app)", "LIMITS", ("z_mm", 1), "Height max", "float", -110, 170, 1, "mm"),
    ("JOINT LIMITS (physical)", "JOINT_LIMITS", ("j2", 0), "J2 (shoulder) min", "float", -8, 85, 1, "deg"),
    ("JOINT LIMITS (physical)", "JOINT_LIMITS", ("j2", 1), "J2 (shoulder) max", "float", -8, 85, 1, "deg"),
    ("JOINT LIMITS (physical)", "JOINT_LIMITS", ("j3", 0), "J3 (elbow) min", "float", -20, 90, 1, "deg"),
    ("JOINT LIMITS (physical)", "JOINT_LIMITS", ("j3", 1), "J3 (elbow) max", "float", -20, 90, 1, "deg"),
    ("JOINT LIMITS (physical)", "JOINT_LIMITS", ("j3_minus_j2", 0), "J3 - J2 min (arms folded)", "float", -60, 0, 1, "deg"),
    ("WHEN A GESTURE COUNTS", "MIN_CONFIDENCE", None, "Minimum confidence", "float", 0.30, 1.0, 0.01, ""),
    ("WHEN A GESTURE COUNTS", "STABLE_PREDICTIONS", None, "Same answer in a row", "int", 1, 20, 1, "x"),
    ("WHEN A GESTURE COUNTS", "CONFIRM_S", None, "Hold for at least", "float", 0.0, 5.0, 0.05, "s"),
    ("WHEN A GESTURE COUNTS", "COOLDOWN_S", None, "Cooldown after any action", "float", 0.0, 10.0, 0.1, "s"),
    ("WHEN A GESTURE COUNTS", "SAME_GESTURE_WAIT_S", None, "Same gesture again after", "float", 0.0, 20.0, 0.1, "s"),
    ("WHEN A GESTURE COUNTS", "UNSURE_MIN_MARGIN", None, "UNSURE: best two gestures closer than", "float", 0.0, 0.9, 0.05, ""),
    ("WHEN A GESTURE COUNTS", "UNSURE_MAX_ENTROPY", None, "UNSURE: answer smeared above (0-1)", "float", 0.1, 1.0, 0.05, ""),
    ("WHEN A GESTURE COUNTS", "REPEAT_S", None, "Repeat while held (0 = once)", "float", 0.0, 20.0, 0.1, "s"),
]
STEP_KEYS = (("base_deg", "base", "deg", -90, 90), ("reach_mm", "reach", "mm", -150, 150),
             ("z_mm", "height", "mm", -150, 150))

_DEFAULTS = None

# -- per-mode profiles --------------------------------------------------------------
# The SMOOTH button swaps these numbers (STEP values = robot_config.py's own constants,
# SMOOTH values = robot_config.SMOOTH_PROFILE). What the user edits by hand is remembered per
# mode in _OVERRIDES and wins over the profile default; DEFAULTS clears it.
PROFILE_KEYS = ("MIN_CONFIDENCE", "STABLE_PREDICTIONS", "CONFIRM_S", "COOLDOWN_S",
                "SAME_GESTURE_WAIT_S", "REPEAT_S", "SMOOTH_GAP_S")
_OVERRIDES = {"step": {}, "smooth": {}}


def mode_name(rc):
    return "smooth" if getattr(rc, "SMOOTH_MODE", False) else "step"


def _norm(v):
    return 0.0 if v is None else v


def mode_defaults(rc, mode):
    """The profile's own numbers for a mode (before any manual edit)."""
    base = {k: _norm((_DEFAULTS or {}).get(k, getattr(rc, k, 0.0))) for k in PROFILE_KEYS}
    if mode == "smooth":
        base.update({k: v for k, v in getattr(rc, "SMOOTH_PROFILE", {}).items() if k in base})
    return base


def _write_profile(rc, values):
    for k, v in values.items():
        if k == "REPEAT_S":
            v = None if (v or 0) <= 0 else v
        setattr(rc, k, v)


def remember(rc, mode=None):
    """Store what differs from the mode's profile as that mode's manual overrides."""
    mode = mode or mode_name(rc)
    d = mode_defaults(rc, mode)
    cur = {k: _norm(getattr(rc, k, d[k])) for k in PROFILE_KEYS}
    _OVERRIDES[mode] = {k: v for k, v in cur.items() if abs(float(v) - float(d[k])) > 1e-9}


def load_profile(rc, mode):
    """Put a mode's numbers (profile + manual overrides) into rc."""
    vals = mode_defaults(rc, mode)
    vals.update(_OVERRIDES.get(mode, {}))
    _write_profile(rc, vals)


def switch_mode(rc, new_mode):
    """SMOOTH button: keep the current mode's hand edits, then load the other mode's numbers."""
    remember(rc, mode_name(rc))
    rc.SMOOTH_MODE = (new_mode == "smooth")
    load_profile(rc, new_mode)


def snapshot_defaults(rc):
    """Remember robot_config.py's values (call once, before loading the json)."""
    global _DEFAULTS
    if _DEFAULTS is None:
        names = {f[1] for f in FIELDS} | {"GESTURE_ACTIONS"}
        _DEFAULTS = {n: copy.deepcopy(getattr(rc, n)) for n in names}
        _DEFAULTS["CALIBRATION_V3"] = bool(getattr(rc, "CALIBRATION_V3", False))
        _DEFAULTS["UNSURE_ENABLED"] = bool(getattr(rc, "UNSURE_ENABLED", False))
    return _DEFAULTS


# -- reading / writing one field ------------------------------------------------
def get_value(rc, name, sub):
    v = getattr(rc, name)
    if sub is None:
        return 0.0 if v is None else v
    if isinstance(sub, tuple):
        return v[sub[0]][sub[1]]
    return v[sub]


def _set(rc, name, sub, value):
    if sub is None:
        setattr(rc, name, value)
    elif isinstance(sub, tuple):
        d = getattr(rc, name)
        pair = list(d[sub[0]]); pair[sub[1]] = value
        d[sub[0]] = tuple(pair)                      # edited IN PLACE: ArmModel holds this dict
    else:
        getattr(rc, name)[sub] = value


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def validate(rc, values, steps):
    """values: {(name, sub): number}; steps: {(gesture, key): number}.
    Returns (clean_values, clean_steps, notes). Never raises; corrects and says so."""
    notes = []
    vals = {}
    for (g, name, sub, label, kind, lo, hi, _st, _u) in FIELDS:
        key = (name, sub if not isinstance(sub, list) else tuple(sub))
        v = values.get(key, get_value(rc, name, sub))
        v = int(round(v)) if kind == "int" else float(v)
        c = _clamp(v, lo, hi)
        if c != v:
            notes.append(f"{label}: {v:g} -> {c:g} (allowed {lo:g}..{hi:g})")
        vals[key] = c
    bridge = rc.BRIDGE_LIMITS
    # the app's target box must lie inside the helper's last line of defence
    z_lo, z_hi = bridge["z"]
    for key, (lo, hi) in ((("LIMITS", ("z_mm", 0)), (z_lo, z_hi)), (("LIMITS", ("z_mm", 1)), (z_lo, z_hi))):
        c = _clamp(vals[key], lo, hi)
        if c != vals[key]:
            notes.append(f"height {vals[key]:g} -> {c:g} (the helper's BRIDGE_LIMITS z is {lo:g}..{hi:g})")
            vals[key] = c
    # reach x base must keep (x, y) inside the helper's box
    ymax = bridge["y"][1]
    xmin = bridge["x"][0]
    rmax = vals[("LIMITS", ("reach_mm", 1))]
    bmax = max(abs(vals[("LIMITS", ("base_deg", 0))]), abs(vals[("LIMITS", ("base_deg", 1))]))
    import math
    if rmax * math.sin(math.radians(bmax)) > ymax + 0.5:
        notes.append(f"reach {rmax:g} at base {bmax:g} deg needs |y| > {ymax:g}: the helper would "
                     "clamp it (raise BRIDGE_LIMITS y in robot_config.py)")
    for lo_k, hi_k, label in ((("LIMITS", ("base_deg", 0)), ("LIMITS", ("base_deg", 1)), "base"),
                              (("LIMITS", ("reach_mm", 0)), ("LIMITS", ("reach_mm", 1)), "reach"),
                              (("LIMITS", ("z_mm", 0)), ("LIMITS", ("z_mm", 1)), "height"),
                              (("JOINT_LIMITS", ("j2", 0)), ("JOINT_LIMITS", ("j2", 1)), "J2"),
                              (("JOINT_LIMITS", ("j3", 0)), ("JOINT_LIMITS", ("j3", 1)), "J3")):
        if vals[lo_k] >= vals[hi_k]:
            old = get_value(rc, lo_k[0], lo_k[1]), get_value(rc, hi_k[0], hi_k[1])
            notes.append(f"{label}: min must be below max - kept {old[0]:g}..{old[1]:g}")
            vals[lo_k], vals[hi_k] = old
    cs = {}
    for (g, key), v in steps.items():
        lim = next(s for s in STEP_KEYS if s[0] == key)
        cs[(g, key)] = _clamp(float(v), lim[3], lim[4])
    return vals, cs, notes


def apply(rc, values, steps):
    """Write validated values into rc (in place). Returns the notes."""
    vals, cs, notes = validate(rc, values, steps)
    for (name, sub), v in vals.items():
        if name == "REPEAT_S":
            v = None if v <= 0 else v
        _set(rc, name, sub, v)
    for (g, key), v in cs.items():
        act = rc.GESTURE_ACTIONS.get(g)
        if act is None:
            continue
        if v:
            act[key] = v
        else:
            act.pop(key, None)
    return notes


def current(rc):
    vals = {(f[1], f[2]): get_value(rc, f[1], f[2]) for f in FIELDS}
    steps = {}
    for g, act in rc.GESTURE_ACTIONS.items():
        for key, *_ in STEP_KEYS:
            if act and key in act:
                steps[(g, key)] = act[key]
    return vals, steps


def reset_defaults(rc):
    _OVERRIDES["step"].clear(); _OVERRIDES["smooth"].clear()
    rc.CALIBRATION_V3 = bool((_DEFAULTS or {}).get("CALIBRATION_V3", False))   # the switch's default
    rc.UNSURE_ENABLED = bool((_DEFAULTS or {}).get("UNSURE_ENABLED", False))
    d = _DEFAULTS or {}
    for name, v in d.items():
        cur = getattr(rc, name)
        if isinstance(cur, dict):
            cur.clear(); cur.update(copy.deepcopy(v))   # in place
        else:
            setattr(rc, name, copy.deepcopy(v))
    load_profile(rc, mode_name(rc))                 # the shown mode's own defaults


# -- persistence ---------------------------------------------------------------
def save(rc):
    remember(rc)
    vals, steps = current(rc)
    out = {"fields": {json.dumps([n, list(s) if isinstance(s, tuple) else s]): v
                      for (n, s), v in vals.items()},
           "steps": {f"{g}|{k}": v for (g, k), v in steps.items()}}
    if getattr(rc, "DECODER", "hmm") != "hmm":            # default "hmm" is not stored
        out["decoder"] = rc.DECODER
    if getattr(rc, "SMOOTH_MODE", False):                 # default off is not stored
        out["smooth"] = True
    if getattr(rc, "CALIBRATION_V3", False):              # default off is not stored
        out["calib_v3"] = True
    if getattr(rc, "UNSURE_ENABLED", False):              # default off is not stored
        out["unsure"] = True
    out["profiles"] = {m: dict(v) for m, v in _OVERRIDES.items()}
    with open(PATH, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


def load(rc):
    """Apply robot_settings.json (if any) on top of robot_config.py. Returns notes."""
    snapshot_defaults(rc)
    if not os.path.exists(PATH):
        return []
    try:
        with open(PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        vals = {}
        for k, v in data.get("fields", {}).items():
            name, sub = json.loads(k)
            vals[(name, tuple(sub) if isinstance(sub, list) else sub)] = v
        steps = {tuple(k.split("|", 1)): v for k, v in data.get("steps", {}).items()}
        if data.get("decoder") in ("hmm", "legacy"):
            rc.DECODER = data["decoder"]
        rc.SMOOTH_MODE = bool(data.get("smooth", False))
        rc.UNSURE_ENABLED = bool(data.get("unsure", False))
        if "calib_v3" in data:                             # absent = whatever robot_config.py says
            rc.CALIBRATION_V3 = bool(data["calib_v3"])
    except (OSError, ValueError, TypeError) as exc:
        return [f"robot_settings.json ignored: {exc}"]
    full = {(f[1], f[2]): get_value(rc, f[1], f[2]) for f in FIELDS}
    full.update(vals)
    notes = apply(rc, full, steps)
    mode = mode_name(rc)
    prof = data.get("profiles")
    if isinstance(prof, dict):                         # new file: per-mode hand edits
        for m in ("step", "smooth"):
            _OVERRIDES[m] = {k: float(v) for k, v in (prof.get(m) or {}).items() if k in PROFILE_KEYS}
    else:                                              # old file: the numbers belonged to STEP mode
        remember(rc, "step") if mode == "step" else None
    load_profile(rc, mode)
    return notes
