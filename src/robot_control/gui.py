"""gui.py -- the window: decision + percent, probabilities, history, arm view."""
from __future__ import annotations

import math
import zlib
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QApplication, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QPlainTextEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget,
                               QHeaderView, QAbstractItemView, QSizePolicy)

from arm import ArmModel, Z0
from arm3d import Arm3DView
from dialogs import CalibDialog, ModelsDialog

BG, PANEL, TEXT, MUTED = "#14171c", "#1c2027", "#e6e9ee", "#8b94a3"
PALETTE = {"REST": "#6b7280", "FIST": "#ef4444", "OPEN": "#22c55e",
           "THUMB_UP": "#f59e0b", "WAVE_LEFT": "#3b82f6",
           "WAVE_RIGHT": "#a855f7", "UP": "#14b8a6",
           "DOWN": "#ec4899"}


def action_words(a):
    """What an action does, in words: 'forward', 'up', 'left', 'open / close' ..."""
    bits = []
    if a.get("base_deg"):
        bits.append("left" if a["base_deg"] > 0 else "right")
    if a.get("z_mm"):
        bits.append("up" if a["z_mm"] > 0 else "down")
    if a.get("reach_mm"):
        bits.append("forward" if a["reach_mm"] > 0 else "back")
    if a.get("grip"):
        bits.append({"toggle": "open / close"}.get(a["grip"], a["grip"]))
    if a.get("home"):
        bits.append("home")
    return " + ".join(bits)


def colour(label):
    if label in PALETTE:
        return QColor(PALETTE[label])
    c = zlib.crc32(label.encode("utf-8"))                # stable between runs (hash() is not)
    h = ((c ^ (c >> 11)) * 2654435761 % 2 ** 32) % 360   # mixed: similar names get different hues
    return QColor.fromHsv(h, 160, 220)


class Bars(QWidget):
    """Probability bars of the latest answer."""

    def __init__(self):
        super().__init__()
        self.labels, self.probs, self.top = [], [], ""
        self.setMinimumHeight(170)

    def set(self, labels, probs, top):
        self.labels, self.probs, self.top = labels, probs, top
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        n = max(1, len(self.labels))
        row = self.height() / n
        f = QFont(); f.setPointSize(10); p.setFont(f)
        for i, (lab, pr) in enumerate(zip(self.labels, self.probs)):
            y = i * row
            p.setPen(QColor(TEXT if lab == self.top else MUTED))
            p.drawText(QRectF(0, y, 110, row), Qt.AlignVCenter, lab)
            track = QRectF(115, y + row * 0.22, self.width() - 175, row * 0.56)
            p.setPen(Qt.NoPen); p.setBrush(QColor("#262b34"))
            p.drawRoundedRect(track, 4, 4)
            p.setBrush(colour(lab))
            p.drawRoundedRect(QRectF(track.x(), track.y(),
                                     track.width() * max(0.0, min(1.0, pr)),
                                     track.height()), 4, 4)
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(self.width() - 55, y, 55, row),
                       Qt.AlignVCenter | Qt.AlignRight, f"{pr * 100:.0f} %")


class Strip(QWidget):
    """Colour strip: one cell per recent answer; cells under the confidence bar are dimmed."""

    def __init__(self, rc):
        super().__init__()
        self.rc = rc
        self.items = []
        self.setFixedHeight(34)

    def set(self, items):
        self.items = list(items)
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        n = self.rc.STRIP_LENGTH
        w = self.width() / n
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#262b34")); p.drawRect(self.rect())
        for i, (lab, conf, eff) in enumerate(self.items):
            c = colour(lab)
            if conf < self.rc.MIN_CONFIDENCE:
                c.setAlpha(70)
            x = self.width() - (len(self.items) - i) * w
            p.setBrush(c)
            p.drawRect(QRectF(x, 2, max(1.0, w - 1), self.height() - 4))


class ArmView(QWidget):
    def __init__(self, arm: ArmModel, rc):
        super().__init__()
        self.arm, self.rc = arm, rc
        self.setMinimumSize(420, 330)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(PANEL))
        W, H = self.width(), self.height()
        half = W / 2
        self._top(p, QRectF(0, 0, half, H))
        self._side(p, QRectF(half, 0, half, H))

    # top view: base at the bottom centre, +x (reach) upwards, +y to the left
    def _top(self, p, r):
        lim = self.rc.LIMITS
        s = min(r.width() / 2.0, r.height()) / 330.0
        ox, oy = r.x() + r.width() / 2, r.y() + r.height() - 28
        P = lambda x, y: QPointF(ox - y * s, oy - x * s)
        p.setPen(QColor(MUTED)); p.drawText(QRectF(r.x(), 4, r.width(), 18),
                                            Qt.AlignHCenter, "TOP VIEW")
        # reachable wedge
        pen = QPen(QColor("#394150")); pen.setStyle(Qt.DashLine); p.setPen(pen)
        a0, a1 = lim["base_deg"]
        for rr in lim["reach_mm"]:
            pts = [P(rr * math.cos(math.radians(a)), rr * math.sin(math.radians(a)))
                   for a in range(int(a0), int(a1) + 1, 4)]
            for u, v in zip(pts, pts[1:]):
                p.drawLine(u, v)
        for a in (a0, a1):
            t = math.radians(a)
            p.drawLine(P(lim["reach_mm"][0] * math.cos(t), lim["reach_mm"][0] * math.sin(t)),
                       P(lim["reach_mm"][1] * math.cos(t), lim["reach_mm"][1] * math.sin(t)))
        # target ghost
        x, y, _ = self.arm.cartesian()
        p.setPen(QPen(QColor("#4b5563"), 2)); p.setBrush(Qt.NoBrush)
        p.drawEllipse(P(x, y), 9, 9)
        # shown arm
        sh = self.arm.shown
        t = math.radians(sh["base"])
        tip = P(sh["reach"] * math.cos(t), sh["reach"] * math.sin(t))
        p.setPen(QPen(QColor("#60a5fa"), 6, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(P(0, 0), tip)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#ef4444" if self.arm.grip_shown else "#22c55e"))
        p.drawEllipse(tip, 8, 8)
        p.setBrush(QColor("#9ca3af")); p.drawEllipse(P(0, 0), 12, 12)

    def _side(self, p, r):
        lim = self.rc.LIMITS
        s = min(r.width() / 340.0, r.height() / 330.0)
        ox, oy = r.x() + 28, r.y() + r.height() - 28
        P = lambda rr, z: QPointF(ox + rr * s, oy - z * s)
        p.setPen(QColor(MUTED)); p.drawText(QRectF(r.x(), 4, r.width(), 18),
                                            Qt.AlignHCenter, "SIDE VIEW")
        p.setPen(QPen(QColor("#394150"), 1)); p.drawLine(P(-10, 0), P(330, 0))
        pen = QPen(QColor("#394150")); pen.setStyle(Qt.DashLine); p.setPen(pen)
        z0, z1 = lim["z_mm"]; r0, r1 = lim["reach_mm"]
        rs = [r0 + (r1 - r0) * i / 20 for i in range(21)]
        top = [P(rr, self.arm.z_max(rr) + Z0) for rr in rs]     # real ceiling (joint limits)
        p.drawPolygon(QPolygonF(top + [P(r1, z0 + Z0), P(r0, z0 + Z0)]))
        sh = self.arm.shown
        pts = ArmModel.chain(sh["reach"], sh["z"])       # base .. shoulder .. wrist, knee, tip
        p.setPen(QPen(QColor("#60a5fa"), 7, Qt.SolidLine, Qt.RoundCap))
        for a, b in zip(pts, pts[1:]):
            p.drawLine(P(*a), P(*b))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#9ca3af"))
        for q in pts[1:4]:
            p.drawEllipse(P(*q), 6, 6)
        p.setBrush(QColor("#ef4444" if self.arm.grip_shown else "#22c55e"))
        p.drawEllipse(P(*pts[5]), 8, 8)
        # target
        tg = self.arm.target
        p.setPen(QPen(QColor("#4b5563"), 2)); p.setBrush(Qt.NoBrush)
        p.drawEllipse(P(tg["reach"], tg["z"] + Z0), 10, 10)


def _card(title):
    box = QFrame(); box.setStyleSheet(f"QFrame{{background:{PANEL};border-radius:8px;}}")
    lay = QVBoxLayout(box)
    t = QLabel(title); t.setStyleSheet(f"color:{MUTED};font-size:11px;background:none;")
    lay.addWidget(t)
    return box, lay


class MainWindow(QWidget):
    def __init__(self, ctl, rc):
        super().__init__()
        self.ctl, self.rc = ctl, rc
        self.setWindowTitle("Gesture -> Dobot Magician")
        self.setStyleSheet(f"QWidget{{background:{BG};color:{TEXT};}}"
                           f"QLabel{{background:none;}}"
                           f"QPushButton{{background:#2a303b;border:0;border-radius:6px;"
                           f"padding:8px 14px;}}QPushButton:hover{{background:#353d4b;}}")
        root = QVBoxLayout(self)

        # top bar
        bar = QHBoxLayout()
        self.lbl_src = QLabel(); self.lbl_model = QLabel(); self.lbl_link = QLabel()
        for l in (self.lbl_src, self.lbl_model, self.lbl_link):
            l.setStyleSheet(f"color:{MUTED};")
            l.setWordWrap(True)                      # a long status line must never widen
            l.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # the window
        col = QVBoxLayout()
        for l in (self.lbl_src, self.lbl_model, self.lbl_link):
            col.addWidget(l)
        bar.addLayout(col, 1)
        self.btn_en = QPushButton(); self.btn_en.setCheckable(True)
        self.btn_en.clicked.connect(self._toggle_actions)
        self.btn_cal = QPushButton("CALIBRATE")
        self.btn_cal.clicked.connect(self._open_calibration)
        self.btn_settings = QPushButton("SETTINGS")
        self.btn_settings.setToolTip("speed, limits, when a gesture counts, step sizes")
        self.btn_settings.clicked.connect(self._open_settings)
        self.btn_rec = QPushButton(); self.btn_rec.setCheckable(True)
        self.btn_rec.setToolTip("gesture recognition ON/OFF - the TEST buttons work either way")
        self.btn_rec.clicked.connect(lambda c: ctl.set_recognition(c))
        self.btn_full = QPushButton("NORMAL SIZE")
        self.btn_full.setToolTip("switch between full screen and a normal window (F11)")
        self.btn_full.clicked.connect(self._toggle_full)
        self.btn_rc_robot = QPushButton("RECONNECT ROBOT")
        self.btn_rc_robot.clicked.connect(ctl.reconnect_robot)
        self.btn_rc_myo = QPushButton("RECONNECT ARMBAND")
        self.btn_rc_myo.clicked.connect(ctl.reconnect_armband)
        for b in (self.btn_rc_robot, self.btn_rc_myo):
            b.setStyleSheet("background:#a16207;font-weight:bold;")
            b.hide()
        self.btn_models = QPushButton("MODELS")
        self.btn_models.clicked.connect(self._open_models)
        self.btn_dec = QPushButton()
        self.btn_dec.setToolTip("DECODER: how the model's answers become 'the gesture now'.\n"
                                "HMM (default) = sticky HMM filter, faster and fewer phantoms.\n"
                                "LEGACY = the old moving average of 5 answers.\n"
                                "Takes effect at once; the choice is remembered.")
        self.btn_dec.clicked.connect(self._toggle_decoder)
        self._refresh_decoder_button()
        self._dlg_cal = self._dlg_models = None
        self.btn_home = QPushButton("HOME"); self.btn_home.clicked.connect(ctl.home)
        self.btn_clear = QPushButton("CLEAR HISTORY")
        self.btn_clear.clicked.connect(ctl.history.clear)
        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setStyleSheet("background:#991b1b;font-weight:bold;")
        self.btn_stop.clicked.connect(ctl.stop_robot)
        self.btn_hr = QPushButton("HOME ROBOT")
        self.btn_hr.clicked.connect(self._home_robot)
        self.btn_alarm = QPushButton("CLEAR ALARM")
        self.btn_alarm.clicked.connect(ctl.clear_robot_alarms)
        self.btn_pose = QPushButton("READ POSE")
        self.btn_pose.setToolTip("re-read the robot's real pose into the target")
        self.btn_pose.clicked.connect(ctl.recheck_pose)
        row = [self.btn_rc_robot, self.btn_rc_myo, self.btn_rec, self.btn_en, self.btn_settings, self.btn_full, self.btn_models, self.btn_dec, self.btn_cal, self.btn_home, self.btn_clear]
        if ctl.use_robot:
            row = [self.btn_stop, self.btn_en, self.btn_hr, self.btn_pose, self.btn_alarm] + row
        for b in row:
            bar.addWidget(b)
        root.addLayout(bar)
        self.banner = QLabel(""); self.banner.setAlignment(Qt.AlignCenter)
        bf = QFont(); bf.setPointSize(20); bf.setBold(True); self.banner.setFont(bf)
        self.banner.setStyleSheet("background:#1d4ed8;border-radius:8px;padding:12px;")
        self.banner.hide(); root.addWidget(self.banner)

        body = QHBoxLayout(); root.addLayout(body, 1)

        # left: decision
        left = QVBoxLayout(); body.addLayout(left, 4)
        box, lay = _card("CLASSIFIER DECISION")
        self.lbl_family = QLabel(); self.lbl_family.setStyleSheet(f"color:{MUTED};")
        self.lbl_big = QLabel("-"); big = QFont(); big.setPointSize(30); big.setBold(True)
        self.lbl_big.setFont(big)
        self.lbl_pct = QLabel(""); self.lbl_pct.setStyleSheet(f"color:{MUTED};font-size:16px;")
        self.lbl_count = QLabel(); self.lbl_count.setStyleSheet(f"color:{MUTED};")
        lay.addWidget(self.lbl_family); lay.addWidget(self.lbl_big)
        lay.addWidget(self.lbl_pct); lay.addWidget(self.lbl_count)
        self.bars = Bars(); lay.addWidget(self.bars)
        left.addWidget(box)
        box, lay = _card("RECENT ANSWERS (dim = below the confidence limit)")
        self.strip = Strip(rc); lay.addWidget(self.strip)
        left.addWidget(box)

        box, lay = _card("TEST GESTURE  (runs the gesture's action - no armband needed)")
        grow = QGridLayout()
        n_btn = 0
        for g, a in rc.GESTURE_ACTIONS.items():
            if not a:
                continue
            b = QPushButton(f"{g}\n{action_words(a)}")
            b.setToolTip(f"{g}: {action_words(a)}  -  runs exactly what the armband would do")
            b.setMinimumHeight(46)
            b.setStyleSheet(f"background:{colour(g).darker(220).name()};")
            b.clicked.connect(lambda _c=False, g=g: ctl.trigger(g))
            grow.addWidget(b, n_btn // 5, n_btn % 5)
            n_btn += 1
        lay.addLayout(grow)
        left.addWidget(box)

        # middle: arm
        mid = QVBoxLayout(); body.addLayout(mid, 5)
        box, lay = _card("ARM " + ("(simulation)" if rc.TARGET == "simulation"
                                   else "(live pose of the real robot)"))
        self.lbl_state = QLabel("")
        self.lbl_state.setAlignment(Qt.AlignCenter)
        self.lbl_state.setWordWrap(True)
        sf = QFont(); sf.setPointSize(12); sf.setBold(True); self.lbl_state.setFont(sf)
        lay.addWidget(self.lbl_state)
        self.arm_view = ArmView(ctl.arm, rc)
        self.arm_3d = Arm3DView(ctl.arm, rc)
        self.btn_view = QPushButton("2D VIEW")
        self.btn_view.clicked.connect(self._toggle_view)
        if rc.SHOW_SIMULATION:
            lay.addWidget(self.arm_3d, 1)
            lay.addWidget(self.arm_view, 1)
            self.arm_view.hide()
            lay.addWidget(self.btn_view)
        self.lbl_pose = QLabel(); self.lbl_pose.setStyleSheet(f"color:{MUTED};")
        self.lbl_pose.setWordWrap(True)
        self.lbl_pose.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self.lbl_pose)
        mid.addWidget(box, 1)
        box, lay = _card("ACTION RULES")
        self.lbl_rules = QLabel(self._rules_text()); self.lbl_rules.setStyleSheet(f"color:{MUTED};")
        lay.addWidget(self.lbl_rules); mid.addWidget(box)

        # right: history + log
        right = QVBoxLayout(); body.addLayout(right, 4)
        box, lay = _card("GESTURE HISTORY")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["time", "gesture", "conf", "robot action"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setStyleSheet("QTableWidget{border:0;gridline-color:#262b34;}"
                                 "QHeaderView::section{background:#262b34;color:#8b94a3;border:0;padding:4px;}")
        lay.addWidget(self.table); right.addWidget(box, 3)
        box, lay = _card("LOG (armband / robot helper)")
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(200); self.log.setFixedHeight(130)
        lay.addWidget(self.log); right.addWidget(box)
        self._log_seen = {"src": 0, "link": 0}

        self.timer = QTimer(self); self.timer.timeout.connect(self._tick)
        self._t = time.perf_counter()
        self.timer.start(40)
        self.resize(1400, 780)
        from PySide6.QtGui import QShortcut, QKeySequence
        QShortcut(QKeySequence("F11"), self, activated=self._toggle_full)
        QShortcut(QKeySequence("Esc"), self, activated=self._leave_full)

    def start_fullscreen(self):
        self.showFullScreen()
        self.btn_full.setText("NORMAL SIZE")

    def _leave_full(self):
        if self.isFullScreen():
            self._toggle_full()

    def _toggle_full(self):
        if self.isFullScreen():
            self.showNormal()
            self.resize(1400, 780)
            self.btn_full.setText("FULL SCREEN")
        else:
            self.showFullScreen()
            self.btn_full.setText("NORMAL SIZE")

    def _home_robot(self):
        from PySide6.QtWidgets import QMessageBox
        r = QMessageBox.question(
            self, "Home the robot",
            "The arm will MOVE to its home position.\n\nIs the workspace clear "
            "(nothing under the arm, hand near the power switch)?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.ctl.home_robot()
            self.ctl.recheck_pose()

    def _toggle_view(self):
        three = self.arm_3d.isVisible()
        self.arm_3d.setVisible(not three)
        self.arm_view.setVisible(three)
        self.btn_view.setText("3D VIEW" if three else "2D VIEW")

    def _open_calibration(self):
        c = self.ctl
        if not c.calib.active:
            c.toggle_calibration()
        if c.calib.active:
            self._dlg_cal = CalibDialog(c, self)
            self._dlg_cal.show()

    def _refresh_decoder_button(self):
        hmm = getattr(self.rc, "DECODER", "hmm") == "hmm"
        self.btn_dec.setText("DECODER: HMM" if hmm else "DECODER: LEGACY")

    def _toggle_decoder(self):
        import robot_settings as RS
        self.rc.DECODER = "legacy" if getattr(self.rc, "DECODER", "hmm") == "hmm" else "hmm"
        self.ctl.decoder = type(self.ctl.decoder)(self.rc)      # fresh state, no stale posterior
        self.ctl.gate.to_rest(time.perf_counter())
        self._refresh_decoder_button()
        try:
            RS.save(self.rc)
        except OSError:
            pass

    def _toggle_actions(self, on):
        if self.ctl.set_enabled(on) is False:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "Actions cannot be switched on",
                                "The robot will not move yet: "
                                + (self.ctl.error or "unknown reason"))

    def _open_settings(self):
        from dialogs import SettingsDialog
        if getattr(self, '_dlg_settings', None) is None or not self._dlg_settings.isVisible():
            self._dlg_settings = SettingsDialog(self.ctl, self)
        self._dlg_settings.show(); self._dlg_settings.raise_()

    def _open_models(self):
        if self._dlg_models is None or not self._dlg_models.isVisible():
            self._dlg_models = ModelsDialog(self.ctl, self)
        self._dlg_models.show(); self._dlg_models.raise_()

    def _rules_text(self):
        rc = self.rc
        lines = []
        for g, a in rc.GESTURE_ACTIONS.items():
            if not a:
                continue
            bits = []
            if a.get("base_deg"): bits.append(f"base {a['base_deg']:+g}°")
            if a.get("reach_mm"): bits.append(f"reach {a['reach_mm']:+g} mm")
            if a.get("z_mm"): bits.append(f"z {a['z_mm']:+g} mm")
            if a.get("grip"): bits.append("gripper " + a["grip"])
            if a.get("home"): bits.append("home")
            lines.append(f"{g} ({action_words(a)}): " + ", ".join(bits)
                         + ("   (button only)" if g in getattr(rc, "BUTTON_ONLY", ()) else ""))
        rep = f"repeat every {rc.REPEAT_S:g} s" if rc.REPEAT_S else "once per gesture"
        lines.append(f"cooldown {rc.COOLDOWN_S:g} s, same gesture again after "
                     f"{getattr(rc, 'SAME_GESTURE_WAIT_S', 0):g} s, {rep}")
        lines.append(f"counts when conf >= {rc.MIN_CONFIDENCE:g} for "
                     f"{getattr(rc, 'CONFIRM_S', 0):g} s and {rc.STABLE_PREDICTIONS} answers in a row")
        return "\n".join(lines)

    def _tick(self):
        now = time.perf_counter()
        dt, self._t = now - self._t, now
        c = self.ctl
        c.tick(min(dt, 0.2))
        self._refresh()

    def _refresh(self):
        c, rc = self.ctl, self.rc
        self.lbl_src.setText(f"signal: {c.source.status}   |   status: {c.status}"
                             + (f"   |   {c.error}" if c.error else ""))
        self.lbl_model.setText(f"classifier: {'NONE' if rc.SOURCE == 'manual' else rc.CLASSIFIER.upper()}   "
                               f"{c.model_text}   ({c.rate:.1f} answers/s)")
        cal, cl = c.calib, c.classifier
        note = getattr(cl, "calibration_note", "")
        self.lbl_model.setText(self.lbl_model.text() + (f"   |   calibration: {note}" if note else ""))
        self.btn_cal.setEnabled(c.calib.active or c.can_calibrate)
        if c.calib.active and (self._dlg_cal is None or not self._dlg_cal.isVisible()):
            self._dlg_cal = CalibDialog(c, self); self._dlg_cal.show()
        cal_done = (not c.calib.active) and c.calib.result
        if cal_done and (self._dlg_cal is None or not self._dlg_cal.isVisible()):
            self.banner.setStyleSheet(f"background:{'#166534' if c.calib.result_ok else '#7f1d1d'};"
                                      "border-radius:8px;padding:12px;")
            self.banner.setText(c.calib.result)
            self.banner.show()
        else:
            self.banner.hide()
        self.lbl_link.setText(f"{c.link_text}   |   target: {rc.TARGET}")
        self.btn_en.blockSignals(True)
        self.btn_en.setChecked(c.enabled)
        self.btn_en.setText("ACTIONS: ON  (click to stop)" if c.enabled
                            else "ACTIONS: OFF (click to enable)")
        self.btn_en.setStyleSheet("background:#166534;" if c.enabled else "background:#7f1d1d;")
        self.btn_en.blockSignals(False)

        r = c.last
        if r is not None:
            self.lbl_family.setText(f"{r.family.upper()} answer")
            self.lbl_big.setText(r.label)
            self.lbl_big.setStyleSheet(f"color:{colour(r.label).name()};")
            self.lbl_pct.setText(f"{r.confidence * 100:.0f} %")
            self.bars.set(r.labels, r.probabilities, r.label)
        extra = getattr(c.source, "truth", None)
        self.lbl_count.setText(
            f"counts as: {c.effective}   |   stable: {c.gate.stable}   |   "
            f"cooldown {c.gate.cooldown_left(time.perf_counter()):.1f} s   |   "
            f"confirming {c.gate.confirming(time.perf_counter()):.2f}/{getattr(rc, 'CONFIRM_S', 0):g} s   |   "
            f"same-gesture wait {c.gate.wait_left(c.gate.stable, time.perf_counter()):.1f} s"
            + (f"   |   true gesture (replay): {extra}" if extra else ""))
        self.strip.set(c.strip)
        t = c.arm.target
        x, y, z = c.arm.cartesian()
        self.lbl_pose.setText(f"base {t['base']:.0f}°   reach {t['reach']:.0f} mm   "
                              f"z {t['z']:.0f} mm   {'suction' if rc.END_EFFECTOR == 'suction' else 'gripper'} "
                              f"{('ON' if c.arm.grip_closed else 'OFF') if rc.END_EFFECTOR == 'suction' else ('closed' if c.arm.grip_closed else 'open')}   "
                              f"→ x {x:.0f}  y {y:.0f}")
        kind, text = c.robot_state
        col = {"ok": "#15803d", "moving": "#1d4ed8", "homing": "#1d4ed8", "alarm": "#b91c1c",
               "stale": "#a16207", "off": "#374151"}[kind]
        self.lbl_state.setText(text)
        self.lbl_state.setStyleSheet(f"background:{col};color:white;border-radius:6px;padding:6px;")
        self.arm_3d.frame = QColor(col) if rc.TARGET != "simulation" else None
        self.btn_rec.blockSignals(True)
        self.btn_rec.setChecked(c.recognition)
        self.btn_rec.setText("RECOGNITION: ON" if c.recognition else "RECOGNITION: OFF")
        self.btn_rec.setStyleSheet("background:#166534;" if c.recognition else "background:#7f1d1d;")
        self.btn_rec.blockSignals(False)
        self.btn_rc_robot.setVisible(bool(c.use_robot and c.link.state != "connected"))
        self.btn_rc_robot.setText("RECONNECTING ..." if c._reconnecting["robot"] else "RECONNECT ROBOT")
        self.btn_rc_robot.setEnabled(not c._reconnecting["robot"])
        self.btn_rc_myo.setVisible(bool(c.armband_missing))
        self.btn_rc_myo.setText("RECONNECTING ..." if c._reconnecting["armband"] else "RECONNECT ARMBAND")
        self.btn_rc_myo.setEnabled(not c._reconnecting["armband"])
        self.arm_view.update(); self.arm_3d.update()
        self._fill_table()
        self._fill_log()

    def _fill_table(self):
        rows = list(self.ctl.history)[:60]
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            vals = [row["t"], row["label"],
                    f"{row['conf'] * 100:.0f} %" if row["conf"] else "", row["action"]]
            for j, v in enumerate(vals):
                it = self.table.item(i, j)
                if it is None:
                    it = QTableWidgetItem(); self.table.setItem(i, j, it)
                it.setText(v)
                if j == 1:
                    it.setForeground(colour(row["label"]))

    def _fill_log(self):
        for key, buf in (("src", self.ctl.source.log if hasattr(self.ctl.source, "log") else []),
                         ("link", self.ctl.link.log)):
            items = list(buf)
            for line in items[self._log_seen[key]:] if len(items) >= self._log_seen[key] else items:
                self.log.appendPlainText(("[myo] " if key == "src" else "[robot] ") + line)
            self._log_seen[key] = len(items)

    def closeEvent(self, e):
        self.timer.stop()
        self.ctl.stop()
        super().closeEvent(e)
