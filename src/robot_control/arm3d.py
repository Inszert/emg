"""arm3d.py -- a 3D view of the Magician (QPainter, no OpenGL needed).

Drag with the mouse to rotate, wheel to zoom, double-click to reset.
Geometry is approximate (see arm.py); it is a picture of the commanded pose.
"""
from __future__ import annotations

import json
import math
import os

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QPainter, QPen, QPolygonF,
                           QRadialGradient, QLinearGradient)
from PySide6.QtWidgets import QWidget

from arm import ArmModel, Z0

PANEL = "#1c2027"
ORANGE = QColor("#e8e8ea")      # the Magician is white / light grey ...
DARK = QColor("#2b2f36")        # ... with dark joints
ACCENT = QColor("#f97316")


SCENE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_scene.json")
OBJECT_COLOURS = ["#ef4444", "#3b82f6", "#22c55e", "#f59e0b", "#a855f7", "#14b8a6"]
MAX_OBJECTS = 6
# the floor area objects may be moved on (mm, in the robot's x forward / y left)
FLOOR_X, FLOOR_Y = (-90.0, 400.0), (-330.0, 330.0)


def default_objects():
    # "z" = height of the object's centre (it rests on the table: size / 2)
    return [
        {"name": "CUBE 1", "kind": "cube", "x": 230.0, "y": 70.0, "size": 30.0, "z": 15.0,
         "color": OBJECT_COLOURS[0], "on": True},
        {"name": "CUBE 2", "kind": "cube", "x": 230.0, "y": -70.0, "size": 30.0, "z": 15.0,
         "color": OBJECT_COLOURS[1], "on": True},
        {"name": "CYLINDER 1", "kind": "cylinder", "x": 190.0, "y": 0.0, "size": 34.0, "z": 17.0,
         "color": OBJECT_COLOURS[2], "on": False},
    ]


class Arm3DView(QWidget):
    def __init__(self, arm: ArmModel, rc):
        super().__init__()
        self.arm, self.rc = arm, rc
        self.az, self.el, self.zoom = 40.0, 28.0, 1.0
        self._drag = None
        self._grab = None            # (object index, dx, dy) while an object is dragged
        self._hover = None
        self.frame = None            # QColor of the status frame (set by the window)
        self.bg_on = False           # table + backdrop
        self.objects = default_objects()
        self.on_scene_change = None  # called when the list of objects changes
        self.held = None             # index of the object the tool is carrying
        self._was_held = None
        self._hold_dz = 0.0
        self._vz = {}                # falling speed per object (mm/s)
        self.load_scene()
        self.setMinimumSize(460, 360)
        self.setMouseTracking(True)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("drag = rotate, wheel = zoom, double-click = reset\n"
                        "drag an object (cube / cylinder) = move it on the floor")

    # -- the scene: background + simulated objects (saved in sim_scene.json) ----
    def load_scene(self):
        try:
            with open(SCENE_FILE, encoding="utf-8") as fh:
                d = json.load(fh)
            objs = [o for o in d.get("objects", [])
                    if o.get("kind") in ("cube", "cylinder")][:MAX_OBJECTS]
            self.bg_on = bool(d.get("bg", False))
            for o in objs:
                o["x"], o["y"] = float(o["x"]), float(o["y"])
                o["size"] = float(o.get("size", 30.0)); o["on"] = bool(o.get("on", True))
                o["z"] = o["size"] / 2                # starts on the table
                o.setdefault("color", OBJECT_COLOURS[0]); o.setdefault("name", o["kind"].upper())
            if objs or "objects" in d:
                self.objects = objs
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def save_scene(self):
        try:
            with open(SCENE_FILE, "w", encoding="utf-8") as fh:
                json.dump({"bg": self.bg_on, "objects": self.objects}, fh, indent=1)
        except OSError:
            pass

    def _changed(self):
        self.save_scene()
        self.update()
        if self.on_scene_change:
            self.on_scene_change()

    def set_bg(self, on):
        self.bg_on = bool(on); self._changed()

    def set_object_on(self, i, on):
        if 0 <= i < len(self.objects):
            self.objects[i]["on"] = bool(on); self._changed()

    def add_object(self, kind):
        if len(self.objects) >= MAX_OBJECTS:
            return False
        n = 1 + sum(1 for o in self.objects if o["kind"] == kind)
        while any(o["name"] == f"{kind.upper()} {n}" for o in self.objects):
            n += 1
        k = len(self.objects)
        self.objects.append({"name": f"{kind.upper()} {n}", "kind": kind,
                             "x": 200.0 + 15 * (k % 3), "y": -40.0 + 40 * (k % 3),
                             "size": 30.0 if kind == "cube" else 34.0,
                             "z": 15.0 if kind == "cube" else 17.0,
                             "color": OBJECT_COLOURS[k % len(OBJECT_COLOURS)], "on": True})
        self._changed()
        return True

    def reset_objects(self):
        self.held = None
        self.objects = default_objects(); self._changed()

    # -- picking things up with the suction cup / gripper -----------------------
    def _rest_z(self, i):
        """Height of object i's centre when it lies on the table or on another object."""
        o = self.objects[i]
        z = o["size"] / 2
        for j, q in enumerate(self.objects):
            if j == i or not q["on"] or j == self.held:
                continue
            # only what is BELOW it can hold it up (else two stacked objects lift each other
            # for ever); at the same height the higher index goes on top
            below = q["z"] < o["z"] - 0.01 or (abs(q["z"] - o["z"]) <= 0.01 and j < i)
            if below and math.hypot(o["x"] - q["x"], o["y"] - q["y"]) < (o["size"] + q["size"]) * 0.45:
                z = max(z, q["z"] + q["size"] / 2 + o["size"] / 2)
        return z

    def step(self, dt):
        """Called every frame: carry the held object with the tool, drop it when the
        suction / gripper lets go, let loose objects fall onto the table or a pile."""
        ch, f, _ = self._joints3d()
        tx, ty, tz = f(ch[5])
        on = bool(self.arm.grip_shown)
        suction = getattr(self.rc, "END_EFFECTOR", "gripper") == "suction"
        if self.held is not None and (not on or self.held >= len(self.objects)
                                      or not self.objects[self.held]["on"]):
            self.held = None
        if self.held is None and on:
            best, best_d = None, 1e9
            for i, o in enumerate(self.objects):
                if not o["on"] or (self._grab and self._grab[0] == i):
                    continue
                top, bottom = o["z"] + o["size"] / 2, o["z"] - o["size"] / 2
                d = math.hypot(o["x"] - tx, o["y"] - ty)
                if d <= max(14.0, o["size"] * 0.6 + 6) and bottom - 20 <= tz <= top + 12 and d < best_d:
                    best, best_d = i, d
            if best is not None:
                self.held = best
                o = self.objects[best]
                self._hold_dz = (-o["size"] / 2) if suction else max(-o["size"], min(8.0, o["z"] - tz))
                self._vz.pop(best, None)
        if self.held is not None:
            o = self.objects[self.held]
            o["x"], o["y"] = tx, ty
            o["z"] = max(o["size"] / 2, tz + self._hold_dz)
        moved = False
        for i, o in enumerate(self.objects):
            if i == self.held or not o["on"]:
                continue
            rest = self._rest_z(i)
            if o["z"] > rest + 0.01:
                v = self._vz.get(i, 0.0) + 2200.0 * dt
                self._vz[i] = v
                o["z"] = max(rest, o["z"] - v * dt)
                moved = True
            else:
                o["z"] = rest
                self._vz.pop(i, None)
        if self.held is not None or moved:
            self.update()
        if self._was_held != self.held:           # picked up / dropped: remember the place
            self._was_held = self.held
            self.save_scene()

    # -- picking / dragging objects ---------------------------------------------
    def _unproj(self, pos, z):
        """screen point -> (x, y) on the horizontal plane at height z (inverse of proj)."""
        s = self._s
        k = 1.0
        xr = yr = 0.0
        for _ in range(6):
            sxp = (pos.x() - self._cx) / (s * k) + self._ox
            syp = (self._cy - pos.y()) / (s * k) + self._oy
            xr = sxp
            yr = (syp - z * self._ce) / self._se
            k = 1100.0 / (1100.0 + (yr * self._ce - z * self._se))
        return xr * self._ca + yr * self._sa, -xr * self._sa + yr * self._ca

    def _pick(self, pos):
        best, best_d = None, 1e9
        for i, o in enumerate(self.objects):
            if not o["on"] or i == self.held:
                continue
            c, depth, s = self.proj(o["x"], o["y"], o["z"])
            r = o["size"] * 0.8 * s
            if math.hypot(c.x() - pos.x(), c.y() - pos.y()) <= max(r, 8.0) and depth < best_d:
                best, best_d = i, depth
        return best

    # -- mouse -------------------------------------------------------------
    def mousePressEvent(self, e):
        self._setup()
        i = self._pick(e.position()) if e.button() == Qt.LeftButton else None
        if i is not None:
            o = self.objects[i]
            gx, gy = self._unproj(e.position(), o["z"])
            self._grab = (i, o["x"] - gx, o["y"] - gy)
            self.setCursor(Qt.SizeAllCursor)
            self.update()
            return
        self._drag = (e.position(), self.az, self.el)
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._grab:
            self._setup()
            i, dx, dy = self._grab
            o = self.objects[i]
            gx, gy = self._unproj(e.position(), o["z"])
            o["x"] = max(FLOOR_X[0], min(FLOOR_X[1], gx + dx))
            o["y"] = max(FLOOR_Y[0], min(FLOOR_Y[1], gy + dy))
            self.update()
        elif self._drag:
            p0, az0, el0 = self._drag
            d = e.position() - p0
            self.az = az0 - d.x() * 0.5
            self.el = max(4.0, min(88.0, el0 + d.y() * 0.4))
            self.update()
        else:
            self._setup()
            h = self._pick(e.position())
            if h != self._hover:
                self._hover = h
                self.setCursor(Qt.PointingHandCursor if h is not None else Qt.OpenHandCursor)
                self.update()

    def mouseReleaseEvent(self, e):
        if self._grab:
            self._grab = None
            self.save_scene()
        self._drag = None
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, e):
        self.az, self.el, self.zoom = 40.0, 28.0, 1.0
        self.update()

    def wheelEvent(self, e):
        self.zoom = max(0.5, min(2.5, self.zoom * (1.1 if e.angleDelta().y() > 0 else 1 / 1.1)))
        self.update()

    # -- projection --------------------------------------------------------
    def _setup(self):
        self._ca, self._sa = math.cos(math.radians(self.az)), math.sin(math.radians(self.az))
        self._ce, self._se = math.cos(math.radians(self.el)), math.sin(math.radians(self.el))
        W, H = self.width(), self.height()
        self._s = min(W / 720.0, H / 520.0) * self.zoom
        self._cx, self._cy = W / 2, H / 2
        # keep the middle of the workspace in the middle of the picture
        mx, my, mz = 130.0, 0.0, 80.0
        xr = mx * self._ca - my * self._sa
        yr = mx * self._sa + my * self._ca
        self._ox, self._oy = xr, mz * self._ce + yr * self._se

    def proj(self, x, y, z):
        """world (x fwd, y left, z up, mm) -> (screen point, depth, scale)."""
        xr = x * self._ca - y * self._sa
        yr = x * self._sa + y * self._ca
        sx = xr
        sy = z * self._ce + yr * self._se
        depth = yr * self._ce - z * self._se
        k = 1100.0 / (1100.0 + depth)
        s = self._s * k
        return QPointF(self._cx + (sx - self._ox) * s, self._cy - (sy - self._oy) * s), depth, s

    # -- 3D points of the arm ------------------------------------------------
    def _joints3d(self):
        sh = self.arm.shown
        th = math.radians(sh["base"])
        ct, st = math.cos(th), math.sin(th)
        ch = ArmModel.chain(sh["reach"], sh["z"])
        f = lambda rz, off=0.0: (rz[0] * ct - off * st, rz[0] * st + off * ct, rz[1])
        return ch, f, (ct, st)

    # -- drawing -----------------------------------------------------------
    def paintEvent(self, _e):
        self._setup()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        bg = QLinearGradient(0, 0, 0, self.height())
        if self.bg_on:
            bg.setColorAt(0, QColor("#46506a")); bg.setColorAt(1, QColor("#2a303d"))
        else:
            bg.setColorAt(0, QColor("#232831")); bg.setColorAt(1, QColor("#171a20"))
        p.fillRect(self.rect(), QBrush(bg))
        if self.bg_on:
            self._backdrop(p)
        self._floor(p)
        ch, f, (ct, st) = self._joints3d()
        tip = f(ch[5])
        self._shadow(p, ch, f)
        self._target(p, tip)
        self._object_shadows(p)

        prims = []            # (depth, draw function)
        add = lambda pt, fn: prims.append((self.proj(*pt)[1], fn))
        X0, Y0, Z0v = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        for i, o in enumerate(self.objects):
            if not o["on"]:
                continue
            col, s2 = QColor(o["color"]), o["size"] / 2
            c3 = (o["x"], o["y"], o["z"])
            if o["kind"] == "cube":
                add(c3, lambda c3=c3, s2=s2, col=col: self._box(p, c3, (X0, Y0, Z0v), (s2, s2, s2), col))
            else:
                add(c3, lambda c3=c3, s2=s2, col=col: self._cyl(p, c3, Z0v, X0, Y0, s2 * 0.8, s2, col))

        # Dobot Magician look: square black base plate, white turntable and links,
        # dark motor housings at the joints, suction cup (or gripper) at the end.
        fwd, lat, up = (ct, st, 0.0), (-st, ct, 0.0), (0.0, 0.0, 1.0)
        X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        mid = lambda a, b: ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)

        def link_axes(a, b):
            d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
            n = math.sqrt(sum(c * c for c in d)) or 1.0
            d = (d[0] / n, d[1] / n, d[2] / n)
            # in-plane normal: perpendicular to d, inside the arm's vertical plane
            dr = d[0] * ct + d[1] * st
            nrm = (-d[2] * ct, -d[2] * st, dr)
            return n, (d, lat, nrm)

        # base plate (does not turn) and the turntable (turns with the arm)
        add((0, 0, 5), lambda: self._box(p, (0, 0, 5), (X, Y, Z), (78, 78, 5), QColor("#23262c")))
        add((0, 0, 14), lambda: self._box(p, (0, 0, 14), (X, Y, Z), (66, 66, 4), QColor("#d9dbe0")))
        add((0, 0, 28), lambda: self._cyl(p, (0, 0, 18), Z, X, Y, 52, 20, QColor("#25282e")))
        add((0, 0, 40), lambda: self._cyl(p, (0, 0, 36), Z, X, Y, 48, 18, QColor("#eceef1")))
        # marker on the turntable pointing where the arm points
        add((0, 0, 56), lambda: self._line3(p, (0, 0, 55), (44 * ct, 44 * st, 55), 6, ACCENT, ACCENT.darker(150)))
        # shoulder column
        top = ch[1][1]
        add((0, 0, (54 + top) / 2), lambda: self._box(p, (0, 0, (54 + top) / 2), (fwd, lat, up),
                                                       (30, 26, (top - 54) / 2), QColor("#eceef1")))
        s_, e_, w_ = f(ch[1]), f(ch[2]), f(ch[3])
        kn, tp = f(ch[4]), f(ch[5])
        # parallelogram rod behind the rear arm
        ra, rb = f(ch[1], 30), f(ch[2], 30)
        add(mid(ra, rb), lambda: self._tube(p, ra, rb, 8, QColor("#a8aeb8")))
        # rear arm (thick), forearm (slimmer)
        ln, ax = link_axes(s_, e_)
        add(mid(s_, e_), lambda: self._box(p, mid(s_, e_), ax, (ln / 2, 17, 14), QColor("#eceef1")))
        ln2, ax2 = link_axes(e_, w_)
        add(mid(e_, w_), lambda: self._box(p, mid(e_, w_), ax2, (ln2 / 2, 13, 11), QColor("#e4e6ea")))
        # joint motors: dark cylinders across the arm
        add(s_, lambda: self._cyl(p, s_, lat, fwd, up, 30, 30, DARK))
        add(e_, lambda: self._cyl(p, e_, lat, fwd, up, 20, 21, DARK))
        add(w_, lambda: self._cyl(p, w_, lat, fwd, up, 14, 17, DARK))
        # end-effector housing, then the tool
        lh, axh = link_axes(w_, kn)
        add(mid(w_, kn), lambda: self._box(p, mid(w_, kn), axh, (lh / 2, 11, 9), QColor("#2b2f36")))
        suction = getattr(self.rc, "END_EFFECTOR", "gripper") == "suction"
        on = bool(self.arm.grip_shown)
        if suction:
            tube_top = kn[2]
            add(kn, lambda: self._cyl(p, (kn[0], kn[1], (tube_top + tp[2] + 12) / 2), Z, X, Y, 8,
                                       (tube_top - tp[2] - 12) / 2, QColor("#2b2f36")))
            ring = QColor("#22c55e") if on else QColor("#6b7280")
            add(tp, lambda: self._cyl(p, (tp[0], tp[1], tp[2] + 6), Z, X, Y, 12, 6, QColor("#3b4049")))
            add(tp, lambda: self._cyl(p, (tp[0], tp[1], tp[2] + 1.5), Z, X, Y, 14, 1.5, ring))
        else:
            gap = 5.0 if on else 20.0
            if on and self.held is not None and self.held < len(self.objects):
                # closed ON an object: the fingers press its sides (outside it, never inside)
                h = self.objects[self.held]
                half = (h["size"] * 0.4 if h["kind"] == "cylinder"
                        else h["size"] / 2 * (abs(ct) + abs(st)))
                gap = max(gap, half + 5.0)
            tops = []
            for sgn in (-1, 1):
                a2 = (tp[0] - sgn * gap * st, tp[1] + sgn * gap * ct, tp[2] + 14)
                b2 = (tp[0] - sgn * gap * st, tp[1] + sgn * gap * ct, tp[2] - 12)
                tops.append(a2)
                add(b2, lambda a2=a2, b2=b2: self._tube(p, a2, b2, 7,
                                                         QColor("#ef4444" if on else "#22c55e")))
            # The gripper's body: a stem from the end-effector housing down to a bar across the
            # finger tops. Without it the two fingers hang in the air under the arm.
            palm_z = tp[2] + 14
            add(kn, lambda: self._cyl(p, (kn[0], kn[1], (kn[2] + palm_z) / 2), Z, X, Y, 8,
                                       (kn[2] - palm_z) / 2, QColor("#2b2f36")))
            add(mid(tops[0], tops[1]), lambda: self._tube(p, tops[0], tops[1], 9, QColor("#3b4049")))
        for _d, fn in sorted(prims, key=lambda t: -t[0]):
            fn()
        self._object_labels(p)
        self._hud(p)
        if self.frame is not None:                     # robot status: green / blue / red
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(self.frame, 6))
            p.drawRect(self.rect().adjusted(3, 3, -3, -3))

    # -- pieces --------------------------------------------------------------
    def _floor(self, p):
        lim = self.rc.LIMITS
        # grid
        p.setPen(QPen(QColor("#2d343f"), 1))
        for v in range(-350, 351, 50):
            p.drawLine(self.proj(-100, v, 0)[0], self.proj(400, v, 0)[0])
        for v in range(-100, 351, 50):
            p.drawLine(self.proj(v, -350, 0)[0], self.proj(v, 350, 0)[0])
        # reachable wedge
        a0, a1 = lim["base_deg"]
        r0, r1 = lim["reach_mm"]
        pts = []
        for r, seq in ((r1, range(int(a0), int(a1) + 1, 4)), (r0, range(int(a1), int(a0) - 1, -4))):
            for a in seq:
                t = math.radians(a)
                pts.append(self.proj(r * math.cos(t), r * math.sin(t), 0)[0])
        poly = QPolygonF(pts)
        p.setBrush(QColor(96, 165, 250, 28))
        pen = QPen(QColor("#4b5d78"), 1, Qt.DashLine)
        p.setPen(pen)
        p.drawPolygon(poly)
        # height limits as a faint column at the middle of the wedge
        t = 0.0
        mid_r = (r0 + r1) / 2
        z0, z1 = lim["z_mm"][0] + Z0, self.arm.z_max((r0 + r1) / 2) + Z0
        p.setPen(QPen(QColor("#4b5d78"), 1, Qt.DotLine))
        p.drawLine(self.proj(mid_r, 0, z0)[0], self.proj(mid_r, 0, z1)[0])

    def _shadow(self, p, ch, f):
        pts = [self.proj(*f(c)[:2], 0)[0] for c in ch[1:]]
        p.setPen(QPen(QColor(0, 0, 0, 70), 10 * self._s, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for a, b in zip(pts, pts[1:]):
            p.drawLine(a, b)

    def _target(self, p, tip):
        tg = self.arm.target
        th = math.radians(tg["base"])
        x, y, z = tg["reach"] * math.cos(th), tg["reach"] * math.sin(th), tg["z"] + Z0
        p.setPen(QPen(QColor("#6b7280"), 1, Qt.DotLine))
        p.drawLine(self.proj(x, y, 0)[0], self.proj(x, y, z)[0])
        g, _, s = self.proj(x, y, 0)
        p.setPen(QPen(QColor("#9ca3af"), 2)); p.setBrush(Qt.NoBrush)
        p.drawEllipse(g, 14 * s, 14 * s * self._se + 2)
        t, _, s2 = self.proj(x, y, z)
        p.setPen(QPen(ACCENT, 2))
        p.drawEllipse(t, 10 * s2, 10 * s2)

    # -- scene: backdrop, table, objects -------------------------------------------
    def _backdrop(self, p):
        """A wall behind the work area and a table top under it (only the sides that face us)."""
        wall_x = 440.0
        if self._facing((-1.0, 0.0, 0.0)):
            corners = [(wall_x, -420, 0), (wall_x, 420, 0), (wall_x, 420, 340), (wall_x, -420, 340)]
            pts = [self.proj(*q)[0] for q in corners]
            g = QLinearGradient(pts[0], pts[3])
            g.setColorAt(0, QColor("#59627a")); g.setColorAt(1, QColor("#7b86a2"))
            p.setPen(Qt.NoPen); p.setBrush(QBrush(g))
            p.drawPolygon(QPolygonF(pts))
        self._box(p, (170.0, 0.0, -14.0), ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                  (300.0, 345.0, 14.0), QColor("#8d7b66"))

    def _object_shadows(self, p):
        for i, o in enumerate(self.objects):
            if not o["on"]:
                continue
            r = o["size"] * (0.8 if o["kind"] == "cylinder" else 0.9)
            pts = [self.proj(o["x"] + (r + 4) * math.cos(a), o["y"] + (r + 4) * math.sin(a), 0.5)[0]
                   for a in [2 * math.pi * k / 24 for k in range(24)]]
            p.setPen(Qt.NoPen); p.setBrush(QColor(0, 0, 0, 80))
            p.drawPolygon(QPolygonF(pts))
            if i == self._hover or (self._grab and self._grab[0] == i):
                ring = [self.proj(o["x"] + (r + 14) * math.cos(a), o["y"] + (r + 14) * math.sin(a), 1.0)[0]
                        for a in [2 * math.pi * k / 36 for k in range(36)]]
                p.setPen(QPen(QColor("#facc15"), 2)); p.setBrush(Qt.NoBrush)
                p.drawPolygon(QPolygonF(ring))

    def _object_labels(self, p):
        f = QFont(); f.setPointSize(8); f.setBold(True); p.setFont(f)
        for i, o in enumerate(self.objects):
            if o["on"] and (i == self._hover or (self._grab and self._grab[0] == i)):
                c = self.proj(o["x"], o["y"], o["size"] + 14)[0]
                p.setPen(QColor("#facc15"))
                p.drawText(QRectF(c.x() - 60, c.y() - 16, 120, 16), Qt.AlignCenter,
                           f"{o['name']}  x{o['x']:.0f} y{o['y']:.0f}")

    # -- shaded solids ----------------------------------------------------------
    _LIGHT = (-0.35, -0.45, 0.82)

    def _facing(self, n):
        """True when a face with outward normal n looks toward the viewer."""
        g = (self._sa * self._ce, self._ca * self._ce, -self._se)   # direction of growing depth
        return n[0] * g[0] + n[1] * g[1] + n[2] * g[2] < 0

    def _shade(self, col, n):
        L = self._LIGHT
        ln = math.sqrt(sum(c * c for c in L))
        d = (n[0] * L[0] + n[1] * L[1] + n[2] * L[2]) / ln
        f = 0.55 + 0.5 * max(0.0, d)
        return QColor(min(255, int(col.red() * f)), min(255, int(col.green() * f)),
                      min(255, int(col.blue() * f)))

    def _poly(self, p, pts, col, n):
        p.setPen(QPen(col.darker(170), 1))
        p.setBrush(self._shade(col, n))
        p.drawPolygon(QPolygonF([self.proj(*q)[0] for q in pts]))

    def _box(self, p, c, ax, hs, col):
        """Box centred on c, axes ax (3 unit vectors), half sizes hs."""
        faces = []
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            for s in (-1, 1):
                n = tuple(s * v for v in ax[i])
                if not self._facing(n):
                    continue
                fc = tuple(c[m] + s * hs[i] * ax[i][m] for m in range(3))
                pts = [tuple(fc[m] + sj * hs[j] * ax[j][m] + sk * hs[k] * ax[k][m] for m in range(3))
                       for sj, sk in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
                faces.append((self.proj(*fc)[1], pts, n))
        for _d, pts, n in sorted(faces, key=lambda t: -t[0]):
            self._poly(p, pts, col, n)

    def _cyl(self, p, c, axis, u, v, r, half, col, seg=28):
        """Cylinder centred on c along `axis` (u, v span the circle), radius r."""
        def at(a, s):
            ca, sa = math.cos(a), math.sin(a)
            return tuple(c[m] + s * half * axis[m] + r * (ca * u[m] + sa * v[m]) for m in range(3))
        quads = []
        for i in range(seg):
            a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
            am = (a0 + a1) / 2
            n = tuple(math.cos(am) * u[m] + math.sin(am) * v[m] for m in range(3))
            if not self._facing(n):
                continue
            pts = [at(a0, -1), at(a1, -1), at(a1, 1), at(a0, 1)]
            quads.append((self.proj(*at(am, 0))[1], pts, n))
        for _d, pts, n in sorted(quads, key=lambda t: -t[0]):
            self._poly(p, pts, col, n)
        for s in (-1, 1):                                   # end caps
            n = tuple(s * m for m in axis)
            if self._facing(n):
                self._poly(p, [at(2 * math.pi * i / seg, s) for i in range(seg)], col, n)

    def _disc(self, p, x, y, z, r, col):
        pts = []
        for i in range(36):
            a = 2 * math.pi * i / 36
            pts.append(self.proj(x + r * math.cos(a), y + r * math.sin(a), z)[0])
        p.setPen(QPen(col.darker(160), 1)); p.setBrush(col)
        p.drawPolygon(QPolygonF(pts))

    def _line3(self, p, a, b, w, col, edge):
        pa, pb = self.proj(*a), self.proj(*b)
        w = w * (pa[2] + pb[2]) / 2
        p.setPen(QPen(edge, w + 2, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(pa[0], pb[0])
        p.setPen(QPen(col, w, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(pa[0], pb[0])

    def _tube(self, p, a, b, width, col):
        pa, pb = self.proj(*a), self.proj(*b)
        w = width * (pa[2] + pb[2]) / 2
        p.setPen(QPen(col.darker(190), w + 3, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(pa[0], pb[0])
        p.setPen(QPen(col.darker(125), w, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(pa[0], pb[0])
        # highlight: a thinner light line, shifted up-left
        d = pb[0] - pa[0]
        n = math.hypot(d.x(), d.y()) or 1.0
        off = QPointF(-d.y() / n, d.x() / n) * (-w * 0.2)
        if off.y() > 0:
            off = -off
        p.setPen(QPen(col.lighter(112), w * 0.45, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(pa[0] + off, pb[0] + off)

    def _ball(self, p, pt, r, col):
        c, _, s = self.proj(*pt)
        rad = r * s
        g = QRadialGradient(c - QPointF(rad * 0.3, rad * 0.35), rad * 1.1)
        g.setColorAt(0, col.lighter(210)); g.setColorAt(1, col.darker(140))
        p.setPen(QPen(col.darker(220), 1)); p.setBrush(QBrush(g))
        p.drawEllipse(c, rad, rad)

    def _hud(self, p):
        p.setPen(QColor("#8b94a3"))
        f = QFont(); f.setPointSize(8); p.setFont(f)
        p.drawText(10, 16, "3D view  -  drag: rotate   wheel: zoom   double-click: reset")
        if self.arm.live:
            p.setPen(QColor("#e5e7eb"))
            p.drawText(10, self.height() - 10,
                       "arm = the REAL robot's pose (live)    ring = target the app asked for")
