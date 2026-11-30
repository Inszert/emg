"""
arm.py -- the arm's target pose, its limits, and a simple animated "shown" pose.

Cylindrical target: base angle (deg), reach (mm), height z (mm). The side-view
geometry is approximate (rounded catalogue link lengths); it is only used to
DRAW the arm. What is sent to the robot is the Cartesian target (x, y, z).
"""
from __future__ import annotations

import math

BASE_H, L_REAR, L_FORE = 138.0, 135.0, 147.0      # approximate Magician geometry
TOOL_F, TOOL_D = 59.7, 57.0     # wrist -> tool tip: forward / down (approximate)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class ArmModel:
    def __init__(self, rc):
        self.rc = rc
        self.limits = rc.LIMITS
        self.target = {}
        self.grip_closed = False
        self.reset()
        self.shown = dict(self.target)
        self.grip_shown = self.grip_closed

    def reset(self):
        s = self.rc.START_POSE
        self.target = {"base": float(s["base_deg"]), "reach": float(s["reach_mm"]),
                       "z": float(s["z_mm"])}
        self.grip_closed = False

    # -- actions ---------------------------------------------------------
    def apply(self, action: dict) -> str:
        """Apply one gesture step; return a short human-readable description."""
        if action.get("home"):
            self.reset()
            return "home"
        parts = []
        spec = (("base_deg", "base", "base", "°"),
                ("reach_mm", "reach", "reach", " mm"),
                ("z_mm", "z", "height", " mm"))
        for key, tkey, name, unit in spec:
            delta = action.get(key)
            if not delta:
                continue
            old = self.target[tkey]
            new = clamp(old + float(delta), *self.limits[key])
            self.target[tkey] = new
            parts.append(f"{name} {old:.0f}→{new:.0f}{unit}"
                         + ("" if abs(new - old) > 1e-6 else " (limit)"))
        grip = action.get("grip")
        if grip:
            if grip == "toggle":
                self.grip_closed = not self.grip_closed
            elif grip == "close":
                self.grip_closed = True
            elif grip == "open":
                self.grip_closed = False
            parts.append("gripper " + ("closed" if self.grip_closed else "open"))
        return ", ".join(parts) or "-"

    # -- geometry --------------------------------------------------------
    def cartesian(self):
        th = math.radians(self.target["base"])
        r = self.target["reach"]
        return r * math.cos(th), r * math.sin(th), self.target["z"]

    @staticmethod
    def profile(reach: float, z: float):
        """Side view points (r, z): base, shoulder, elbow, wrist."""
        dz = z - BASE_H
        d = clamp(math.hypot(reach, dz), abs(L_REAR - L_FORE) + 1.0,
                  L_REAR + L_FORE - 1.0)
        ang = math.atan2(dz, reach)
        cos_a = clamp((L_REAR ** 2 + d ** 2 - L_FORE ** 2) / (2 * L_REAR * d),
                      -1.0, 1.0)
        a = ang + math.acos(cos_a)
        return [(0.0, 0.0), (0.0, BASE_H),
                (L_REAR * math.cos(a), BASE_H + L_REAR * math.sin(a)),
                (d * math.cos(ang), BASE_H + d * math.sin(ang))]

    @staticmethod
    def chain(reach: float, z: float):
        """Side-view joints (r, z): base, shoulder, elbow, wrist, tool knee, tip.
        The tip is the commanded point; the wrist sits TOOL_F behind and TOOL_D
        above it (the end effector hangs level, as on the real arm)."""
        wr, wz = reach - TOOL_F, z + TOOL_D
        base, shoulder, elbow, wrist = ArmModel.profile(wr, wz)
        tip = (wrist[0] + TOOL_F, wrist[1] - TOOL_D)
        knee = (wrist[0] + TOOL_F, wrist[1])
        return [base, shoulder, elbow, wrist, knee, tip]

    # -- animation -------------------------------------------------------
    def animate(self, dt: float):
        sp = self.rc.SIM_SPEED
        for key, step in (("base", sp["base_deg_s"]), ("reach", sp["mm_s"]),
                          ("z", sp["mm_s"])):
            cur, tgt = self.shown[key], self.target[key]
            self.shown[key] = cur + clamp(tgt - cur, -step * dt, step * dt)
        self.grip_shown = self.grip_closed
