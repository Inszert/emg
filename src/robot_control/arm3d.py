"""arm3d.py -- a 3D view of the Magician (QPainter, no OpenGL needed).

Drag with the mouse to rotate, wheel to zoom, double-click to reset.
Geometry is approximate (see arm.py); it is a picture of the commanded pose.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QPainter, QPen, QPolygonF,
                           QRadialGradient, QLinearGradient)
from PySide6.QtWidgets import QWidget

from arm import ArmModel, Z0

PANEL = "#1c2027"
ORANGE = QColor("#e8e8ea")      # the Magician is white / light grey ...
DARK = QColor("#2b2f36")        # ... with dark joints
ACCENT = QColor("#f97316")


class Arm3DView(QWidget):
    def __init__(self, arm: ArmModel, rc):
        super().__init__()
        self.arm, self.rc = arm, rc
        self.az, self.el, self.zoom = 40.0, 28.0, 1.0
        self._drag = None
        self.frame = None            # QColor of the status frame (set by the window)
        self.setMinimumSize(460, 360)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("drag = rotate, wheel = zoom, double-click = reset")

    # -- mouse -------------------------------------------------------------
    def mousePressEvent(self, e):
        self._drag = (e.position(), self.az, self.el)
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._drag:
            p0, az0, el0 = self._drag
            d = e.position() - p0
            self.az = az0 - d.x() * 0.5
            self.el = max(4.0, min(88.0, el0 + d.y() * 0.4))
            self.update()

    def mouseReleaseEvent(self, e):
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
        bg.setColorAt(0, QColor("#232831")); bg.setColorAt(1, QColor("#171a20"))
        p.fillRect(self.rect(), QBrush(bg))
        self._floor(p)
        ch, f, (ct, st) = self._joints3d()
        tip = f(ch[5])
        self._shadow(p, ch, f)
        self._target(p, tip)

        prims = []            # (depth, draw function)
        add = lambda pt, fn: prims.append((self.proj(*pt)[1], fn))

        # base: stacked discs + column
        for k in range(0, 5):
            z = k * 6.0
            add((0, 0, z), lambda z=z: self._disc(p, 0, 0, z, 62, QColor("#3a3f48")))
        add((0, 0, 30), lambda: self._disc(p, 0, 0, 30, 62, QColor("#454b56")))
        # turntable marker pointing where the arm points
        add((0, 0, 31), lambda: self._line3(p, (0, 0, 31), (50 * ct, 50 * st, 31), 7, ACCENT, ACCENT.darker(150)))
        add((0, 0, 90), lambda: self._tube(p, (0, 0, 30), (0, 0, ch[1][1]), 60, QColor("#d9dadd")))
        # parallelogram rod (rear), offset sideways
        a, b = f(ch[1], 26), f(ch[2], 26)
        add(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2),
            lambda: self._tube(p, a, b, 9, QColor("#9aa0aa")))
        s_, e_, w_ = f(ch[1]), f(ch[2]), f(ch[3])
        add(((s_[0] + e_[0]) / 2, (s_[1] + e_[1]) / 2, (s_[2] + e_[2]) / 2),
            lambda: self._tube(p, s_, e_, 26, ORANGE))
        add(((e_[0] + w_[0]) / 2, (e_[1] + w_[1]) / 2, (e_[2] + w_[2]) / 2),
            lambda: self._tube(p, e_, w_, 22, ORANGE))
        kn, tp = f(ch[4]), f(ch[5])
        add(((w_[0] + kn[0]) / 2, (w_[1] + kn[1]) / 2, w_[2]),
            lambda: self._tube(p, w_, kn, 18, QColor("#cfd1d6")))
        add(((kn[0] + tp[0]) / 2, (kn[1] + tp[1]) / 2, (kn[2] + tp[2]) / 2),
            lambda: self._tube(p, kn, tp, 16, QColor("#cfd1d6")))
        for pt, r in ((s_, 24), (e_, 20), (w_, 16), (kn, 11)):
            add(pt, lambda pt=pt, r=r: self._ball(p, pt, r, DARK))
        # gripper fingers (spread across the arm's sideways direction)
        gap = 5.0 if self.arm.grip_shown else 20.0
        for sgn in (-1, 1):
            a2 = (tp[0] - sgn * gap * st, tp[1] + sgn * gap * ct, tp[2] + 14)
            b2 = (tp[0] - sgn * gap * st, tp[1] + sgn * gap * ct, tp[2] - 12)
            add(b2, lambda a2=a2, b2=b2: self._tube(p, a2, b2, 7,
                                                     QColor("#ef4444" if self.arm.grip_shown else "#22c55e")))
        for _d, fn in sorted(prims, key=lambda t: -t[0]):
            fn()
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
