"""
arm.py -- the arm's target pose, its limits, and a simple animated "shown" pose.

Cylindrical target: base angle (deg), reach (mm), height z (mm). The side-view
geometry is approximate (rounded catalogue link lengths); it is only used to
DRAW the arm. What is sent to the robot is the Cartesian target (x, y, z).
"""
from __future__ import annotations

import math
import time

# Magician geometry. Checked on the real robot (robot_measure.py, 13 poses): the
# forward kinematics from the joint angles, r = 59.7 + 135 sin(J2) + 147 cos(J3) and
# z = 135 cos(J2) - 147 sin(J3), reproduce the reported pose to 0.00 mm.
BASE_H, L_REAR, L_FORE = 138.0, 135.0, 147.0
TOOL_F, TOOL_D = 59.7, 57.0     # wrist -> tool tip: forward / down
# The robot's z is 0 when the wrist hinge is level with the shoulder (BASE_H above the
# base), so the tip (TOOL_D below the hinge) is Z0 above the picture's floor at z = 0.
Z0 = BASE_H - TOOL_D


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
        self.live = False            # True: `shown` is the REAL robot's pose
        self._grip_t = -1e9          # when the gripper / sucker last switched
        self.sim_free_grip = False   # True while only simulating (set by the controller)

    def settled(self, tol_deg=0.6, tol_mm=0.8) -> bool:
        """The drawn arm has reached the target (a recording waits for this between steps)."""
        s, t = self.shown, self.target
        return (abs(s["base"] - t["base"]) <= tol_deg and abs(s["reach"] - t["reach"]) <= tol_mm
                and abs(s["z"] - t["z"]) <= tol_mm)

    def reset(self):
        s = self.rc.START_POSE
        self.target = {"base": float(s["base_deg"]), "reach": float(s["reach_mm"]),
                       "z": float(s["z_mm"])}
        self.grip_closed = False

    def sync_to(self, x, y, z):
        """Adopt a measured (x, y, z) as the current target AND shown pose."""
        self.target = {"base": math.degrees(math.atan2(y, x)),
                       "reach": math.hypot(x, y), "z": float(z)}
        self.shown = dict(self.target)

    def outside_limits(self):
        """Names of the target coordinates that are outside LIMITS (for warnings)."""
        bad = []
        for key, tkey in (("base_deg", "base"), ("reach_mm", "reach"), ("z_mm", "z")):
            lo, hi = self.limits[key]
            if not (lo - 0.5 <= self.target[tkey] <= hi + 0.5):
                bad.append(f"{tkey} {self.target[tkey]:.0f} (allowed {lo:g}..{hi:g})")
        bad += self.joint_problems(self.target["base"], self.target["reach"],
                                   self.target["z"])
        return bad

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
            tag = "" if abs(new - old) > 1e-6 else " (limit)"
            if self.joint_problems(self.target["base"], self.target["reach"],
                                   self.target["z"]):
                self.target[tkey] = old            # would need a joint past its limit
                new, tag = old, " (joint limit)"
            parts.append(f"{name} {old:.0f}→{new:.0f}{unit}{tag}")
        grip = action.get("grip")
        if grip:
            want = (not self.grip_closed) if grip == "toggle" else grip == "close"
            what = "suction" if getattr(self.rc, "END_EFFECTOR", "gripper") == "suction" else "gripper"
            gap = float(getattr(self.rc, "GRIP_MIN_INTERVAL_S", 5.0) or 0.0)
            if self.sim_free_grip:
                gap = 0.0                  # pure simulation: no real valve to protect
            wait = gap - (time.monotonic() - self._grip_t)
            if want != self.grip_closed and wait > 0:
                parts.append(f"{what} NOT switched - wait {wait:.1f} s (min pause {gap:g} s)")
            else:
                if want != self.grip_closed:
                    self._grip_t = time.monotonic()
                self.grip_closed = want
                if what == "suction":
                    parts.append("suction " + ("ON" if self.grip_closed else "OFF"))
                else:
                    parts.append("gripper " + ("closed" if self.grip_closed else "open"))
        return ", ".join(parts) or "-"

    def nudge(self, action: dict, dt: float, speed: dict) -> bool:
        """SMOOTH mode: move the target a little along the action's direction (the sign of
        its base / reach / z step) at `speed` (deg/s, mm/s). Same limits and joint limits as
        apply(). Returns True when the target actually moved."""
        moved = False
        for key, tkey, sp in (("base_deg", "base", "base_deg_s"), ("reach_mm", "reach", "mm_s"),
                              ("z_mm", "z", "mm_s")):
            d = action.get(key)
            if not d:
                continue
            old = self.target[tkey]
            new = clamp(old + math.copysign(float(speed[sp]) * dt, float(d)), *self.limits[key])
            self.target[tkey] = new
            if self.joint_problems(self.target["base"], self.target["reach"], self.target["z"]):
                self.target[tkey] = old                  # would need a joint past its limit
            elif abs(new - old) > 1e-9:
                moved = True
        return moved

    def lead_mm(self) -> float:
        """How far the target is ahead of the drawn / real arm (mm, rough)."""
        th, sh = math.radians(self.target["base"]), math.radians(self.shown["base"])
        tx, ty = self.target["reach"] * math.cos(th), self.target["reach"] * math.sin(th)
        sx, sy = self.shown["reach"] * math.cos(sh), self.shown["reach"] * math.sin(sh)
        return math.sqrt((tx - sx) ** 2 + (ty - sy) ** 2 + (self.target["z"] - self.shown["z"]) ** 2)

    # -- geometry --------------------------------------------------------
    def cartesian(self):
        th = math.radians(self.target["base"])
        r = self.target["reach"]
        return r * math.cos(th), r * math.sin(th), self.target["z"]

    @staticmethod
    def joints(base: float, reach: float, z: float):
        """Robot joint angles (J1, J2, J3, degrees) for a target (inverse kinematics,
        checked against the real robot to 0.0001 deg). None if out of reach."""
        wr, wz = reach - TOOL_F, z + 0.0
        d = math.hypot(wr, wz)
        if not (abs(L_REAR - L_FORE) < d < L_REAR + L_FORE):
            return None
        # law of cosines at the shoulder; the arm points from the shoulder to the hinge
        ang = math.atan2(wr, wz)                  # from vertical
        a = math.acos(clamp((L_REAR ** 2 + d ** 2 - L_FORE ** 2) / (2 * L_REAR * d), -1, 1))
        j2 = ang - a
        sj3 = (L_REAR * math.cos(j2) - wz) / L_FORE
        if abs(sj3) > 1.0:
            return None                         # no forearm angle reaches it
        j3 = math.asin(sj3)
        return base, math.degrees(j2), math.degrees(j3)

    def z_max(self, reach: float, base: float = 0.0):
        """Highest z the arm can really reach at this reach (JOINT_LIMITS), or the
        LIMITS ceiling if none is lower."""
        top = self.limits["z_mm"][1]
        z = top
        while z > self.limits["z_mm"][0] and self.joint_problems(base, reach, z):
            z -= 1.0
        return z

    def line_ok(self, p0, p1, n: int = 16):
        """True if the STRAIGHT line from p0 to p1 (x, y, z in mm) stays inside the joint
        limits all the way - only then may the robot be sent a straight (MOVL) move."""
        for k in range(n + 1):
            t = k / n
            x, y, z = (a + (b - a) * t for a, b in zip(p0, p1))
            if self.joint_problems(math.degrees(math.atan2(y, x)), math.hypot(x, y), z):
                return False
        return True

    def joint_problems(self, base, reach, z):
        """Names of the joints a target would drive outside JOINT_LIMITS."""
        jl = getattr(self.rc, "JOINT_LIMITS", None)
        if not jl:
            return []
        j = ArmModel.joints(base, reach, z)
        if j is None:
            return ["out of reach"]
        vals = {"j1": j[0], "j2": j[1], "j3": j[2], "j3_minus_j2": j[2] - j[1]}
        names = {"j3_minus_j2": "J3-J2"}
        return [f"{names.get(n, n.upper())} {v:.0f}° (allowed {jl[n][0]:g}..{jl[n][1]:g})"
                for n, v in vals.items()
                if n in jl and not (jl[n][0] - 0.5 <= v <= jl[n][1] + 0.5)]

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
        wr, wz = reach - TOOL_F, z + Z0 + TOOL_D       # z = the robot's z
        base, shoulder, elbow, wrist = ArmModel.profile(wr, wz)
        tip = (wrist[0] + TOOL_F, wrist[1] - TOOL_D)
        knee = (wrist[0] + TOOL_F, wrist[1])
        return [base, shoulder, elbow, wrist, knee, tip]

    # -- animation -------------------------------------------------------
    def show_real(self, x, y, z):
        """Draw the arm where the real robot really is (not where it was told to go)."""
        self.shown = {"base": math.degrees(math.atan2(y, x)),
                      "reach": math.hypot(x, y), "z": float(z)}
        self.grip_shown = self.grip_closed

    def animate(self, dt: float):
        if self.live:
            self.grip_shown = self.grip_closed
            return
        sp = self.rc.SIM_SPEED
        for key, step in (("base", sp["base_deg_s"]), ("reach", sp["mm_s"]),
                          ("z", sp["mm_s"])):
            cur, tgt = self.shown[key], self.target[key]
            self.shown[key] = cur + clamp(tgt - cur, -step * dt, step * dt)
        self.grip_shown = self.grip_closed
