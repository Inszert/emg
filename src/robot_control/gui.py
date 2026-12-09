"""gui.py -- the window: decision + percent, probabilities, history, arm view."""
from __future__ import annotations

import math
import zlib
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFrame, QLineEdit,
                               QMessageBox, QGridLayout, QHBoxLayout, QLabel,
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
            if eff == "UNSURE":
                c = QColor("#6b7280")              # grey: the model was not sure (UNSURE layer)
            elif conf < self.rc.MIN_CONFIDENCE:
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


class StatusLabel(QLabel):
    """One-line status text that never changes the layout.

    A word-wrapped label in a squeezed column asks for a huge height (one word per
    line), which pushed the whole window apart whenever the armband or the robot was
    missing and the status line got long. This one is a fixed single line: long text
    is cut with an ellipsis and the full text is in the tooltip."""

    def __init__(self):
        super().__init__()
        self._full = ""
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setMinimumWidth(50)
        self.setFixedHeight(self.fontMetrics().height() + 4)

    def setText(self, text):
        if text == self._full:
            return
        self._full = text
        self.setToolTip(text)
        self._elide()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._elide()

    def _elide(self):
        shown = self.fontMetrics().elidedText(self._full.replace("\n", "  "),
                                              Qt.ElideRight, max(self.width(), 50))
        QLabel.setText(self, shown)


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
        self.lbl_src = StatusLabel(); self.lbl_model = StatusLabel(); self.lbl_link = StatusLabel()
        for l in (self.lbl_src, self.lbl_model, self.lbl_link):
            l.setStyleSheet(f"color:{MUTED};")       # one line each, elided, full text in tooltip
        col = QVBoxLayout(); col.setSpacing(0)       # status lines: own full-width rows
        for l in (self.lbl_src, self.lbl_model, self.lbl_link):
            col.addWidget(l)
        root.addLayout(col)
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
        self.btn_smooth = QPushButton(); self.btn_smooth.setCheckable(True)
        self.btn_smooth.setToolTip("SMOOTH mode ON: the arm moves continuously while a gesture is "
                                   "active (or a TEST button is held) and stops when it ends.\n"
                                   "OFF: the arm moves in steps (one step per gesture).\n"
                                   "Speed: SETTINGS -> SMOOTH MODE. The choice is remembered.")
        self.btn_smooth.clicked.connect(self._toggle_smooth)
        self.btn_unsure = QPushButton(); self.btn_unsure.setCheckable(True)
        self.btn_unsure.setToolTip("UNSURE ON: an answer is also UNSURE when the two best gestures are close or the "
                                   "model is smeared over several. UNSURE does nothing (like REST) and is shown as "
                                   "its own state. OFF: only 'confidence below the minimum' counts as REST.\n"
                                   "Thresholds: SETTINGS -> WHEN A GESTURE COUNTS. No retraining. The choice is remembered.")
        self.btn_unsure.clicked.connect(self._toggle_unsure)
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
        self.btn_exit = QPushButton("EXIT")
        self.btn_exit.setToolTip("close the application (the window has no title bar in full screen)")
        self.btn_exit.setStyleSheet("background:#7f1d1d;font-weight:bold;")
        self.btn_exit.clicked.connect(self.close)
        # TWO rows, so nothing runs off the right edge of a smaller screen:
        #   row 1 = the robot (left)  +  window size / EXIT (right, always visible)
        #   row 2 = the application: settings, models, decoder, smooth, calibrate, history
        row1 = [self.btn_rc_robot, self.btn_rc_myo, self.btn_rec, self.btn_en]
        if ctl.use_robot:
            row1 = [self.btn_stop, self.btn_en, self.btn_hr, self.btn_pose, self.btn_alarm,
                    self.btn_rc_robot, self.btn_rc_myo, self.btn_rec]
        for b in row1:
            bar.addWidget(b)
        bar.addStretch(1)
        bar.addWidget(self.btn_full)
        bar.addWidget(self.btn_exit)
        root.addLayout(bar)
        bar2 = QHBoxLayout()
        for b in (self.btn_settings, self.btn_models, self.btn_dec, self.btn_smooth, self.btn_unsure,
                  self.btn_cal, self.btn_home, self.btn_clear):
            bar2.addWidget(b)
        bar2.addStretch(1)
        root.addLayout(bar2)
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
            # steps: one click = one step.  SMOOTH mode: the arm moves while the button is held
            b.clicked.connect(lambda _c=False, g=g: None if ctl.smooth else ctl.trigger(g))
            b.pressed.connect(lambda g=g: ctl.hold_button(g) if ctl.smooth else None)
            b.released.connect(lambda: ctl.release_button())
            grow.addWidget(b, n_btn // 5, n_btn % 5)
            n_btn += 1
        lay.addLayout(grow)
        left.addWidget(box)

        # recordings: do the commands once, then PLAY repeats them in order
        box, lay = _card("RECORDINGS  (record the commands once - PLAY repeats them in order)")
        r1 = QHBoxLayout()
        self.btn_rec_go = QPushButton("RECORD")
        self.btn_rec_go.setToolTip("start recording: every command you give (armband gesture, "
                                   "TEST button, HOME) is stored in order")
        self.btn_rec_go.clicked.connect(self._rec_toggle)
        self.btn_rec_drop = QPushButton("DISCARD")
        self.btn_rec_drop.clicked.connect(lambda: ctl.discard_recording())
        self.ed_rec_name = QLineEdit(); self.ed_rec_name.setPlaceholderText("name (optional)")
        r1.addWidget(self.btn_rec_go); r1.addWidget(self.btn_rec_drop)
        r1.addWidget(self.ed_rec_name, 1)
        lay.addLayout(r1)
        r2 = QHBoxLayout()
        self.cmb_rec = QComboBox(); self.cmb_rec.setMinimumWidth(140)
        self.cmb_rec.currentIndexChanged.connect(lambda _i: self._refresh_rec_info())
        self.btn_play = QPushButton("PLAY"); self.btn_play.clicked.connect(self._rec_play)
        self.btn_play_stop = QPushButton("STOP"); self.btn_play_stop.clicked.connect(
            lambda: ctl.stop_play())
        self.chk_loop = QCheckBox("LOOP")
        self.btn_rec_del = QPushButton("DELETE"); self.btn_rec_del.clicked.connect(self._rec_delete)
        for w in (self.cmb_rec,):
            r2.addWidget(w, 1)
        for w in (self.btn_play, self.btn_play_stop, self.chk_loop, self.btn_rec_del):
            r2.addWidget(w)
        lay.addLayout(r2)
        self.lbl_recinfo = StatusLabel(); self.lbl_recinfo.setStyleSheet(f"color:{MUTED};")
        lay.addWidget(self.lbl_recinfo)
        left.addWidget(box)
        self._fill_rec_combo()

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
        # simulation scene: background + objects you can switch on / off and drag around
        self.scene_row = QWidget()
        svb = QVBoxLayout(self.scene_row); svb.setContentsMargins(0, 0, 0, 0); svb.setSpacing(4)
        orow = QHBoxLayout(); svb.addLayout(orow)         # row 1: the objects (on / off)
        srow = QHBoxLayout(); svb.addLayout(srow)         # row 2: background, add, reset, tool
        self.chk_bg = QCheckBox("BACKGROUND")
        self.chk_bg.setToolTip("table + wall behind the robot")
        self.chk_bg.setChecked(self.arm_3d.bg_on)
        self.chk_bg.toggled.connect(self.arm_3d.set_bg)
        srow.addWidget(self.chk_bg)
        lbl = QLabel("OBJECTS:"); lbl.setStyleSheet(f"color:{MUTED};")
        orow.addWidget(lbl)
        self.obj_box = QHBoxLayout(); orow.addLayout(self.obj_box)
        orow.addStretch(1)
        srow.addStretch(1)
        for text, kind in (("+ CUBE", "cube"), ("+ CYLINDER", "cylinder")):
            b = QPushButton(text); b.setToolTip("add a simulated object (max 6)")
            b.clicked.connect(lambda _c=False, k=kind: self.arm_3d.add_object(k))
            srow.addWidget(b)
        b = QPushButton("RESET OBJECTS"); b.setToolTip("back to the default objects and places")
        b.clicked.connect(self.arm_3d.reset_objects)
        srow.addWidget(b)
        self.btn_tool = QPushButton()
        self.btn_tool.setToolTip("simulation only: switch the tool between SUCTION and GRIPPER. "
                                 "With the tool ON next to an object it picks it up; OFF drops it.")
        self.btn_tool.clicked.connect(self._toggle_tool)
        srow.addWidget(self.btn_tool)
        self.arm_3d.on_scene_change = self._rebuild_objects
        self._rebuild_objects()
        if rc.SHOW_SIMULATION:
            lay.addWidget(self.arm_3d, 1)
            lay.addWidget(self.arm_view, 1)
            self.arm_view.hide()
            lay.addWidget(self.scene_row)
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
        c = self.ctl
        if not (c.use_robot and c.link.state == "connected"):
            c.home_robot()                  # nothing real can move: no question, just go home
            return
        r = QMessageBox.question(
            self, "Home the robot",
            "The arm will MOVE to its home position.\n\nIs the workspace clear "
            "(nothing under the arm, hand near the power switch)?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r == QMessageBox.Yes:
            self.ctl.home_robot()
            self.ctl.recheck_pose()

    # -- recordings --------------------------------------------------------------
    def _fill_rec_combo(self, select=None):
        cur = select or self.cmb_rec.currentText()
        self.cmb_rec.blockSignals(True)
        self.cmb_rec.clear()
        self.cmb_rec.addItems(self.ctl.recordings.names())
        if cur:
            i = self.cmb_rec.findText(cur)
            if i >= 0:
                self.cmb_rec.setCurrentIndex(i)
        self.cmb_rec.blockSignals(False)
        self._refresh_rec_info()

    def _rec_toggle(self):
        c = self.ctl
        if not c.rec_active:
            c.start_recording()
        else:
            saved = c.stop_recording(self.ed_rec_name.text())
            self.ed_rec_name.clear()
            self._fill_rec_combo(saved)

    def _rec_play(self):
        name, c = self.cmb_rec.currentText(), self.ctl
        if not name:
            return
        if c.plays_on_real_robot:                 # a simulated recording on the REAL arm
            if c.link.alarm:
                QMessageBox.warning(self, "Robot alarm", "The robot reports an ALARM - clear it first.")
                return
            d = c.start_distance(name)
            ans = QMessageBox.question(
                self, "Play on the REAL robot",
                f"Play '{name}' on the REAL robot?\n\n"
                f"The arm first moves to the recording's start pose "
                f"({d:.0f} mm from where it is now), then runs "
                f"{len(c.recordings.get(name)['steps'])} commands in order"
                f"{' (LOOP)' if self.chk_loop.isChecked() else ''}.\n"
                f"Keep the area clear. STOP aborts it.")
            if ans != QMessageBox.Yes:
                return
        elif c.use_robot and c.link.state == "connected" and not c.enabled:
            QMessageBox.information(self, "Simulation only",
                                    "The robot is connected but ACTIONS are OFF, so this plays in "
                                    "the simulation only. Click ACTIONS to run it on the real robot.")
        c.play(name, loop=self.chk_loop.isChecked())

    def _rec_delete(self):
        name = self.cmb_rec.currentText()
        if name and QMessageBox.question(self, "Delete recording",
                                         f"Delete the recording '{name}'?") == QMessageBox.Yes:
            self.ctl.recordings.delete(name)
            self._fill_rec_combo()

    def _refresh_rec_info(self):
        from recordings import steps_text
        c = self.ctl
        if c.rec_active:
            txt = f"RECORDING - {len(c.rec_steps)} commands: " + steps_text(c.rec_steps)
        elif c.play_state:
            ps = c.play_state
            txt = (f"PLAYING {'ON THE REAL ROBOT' if ps.get('real') else 'in simulation'}: "
                   f"'{ps['name']}' - command {min(max(ps['i'], 0), len(ps['steps']))}"
                   f"/{len(ps['steps'])}" + ("  (loop)" if ps["loop"] else ""))
        else:
            rec = c.recordings.get(self.cmb_rec.currentText())
            txt = (f"{len(rec['steps'])} commands: " + steps_text(rec["steps"])) if rec else \
                "no recording yet - press RECORD, give the commands, then STOP + SAVE"
        self.lbl_recinfo.setText(txt)
        busy_rec, busy_play = c.rec_active, bool(c.play_state)
        self.btn_rec_go.setText("STOP + SAVE" if busy_rec else "RECORD")
        self.btn_rec_go.setStyleSheet("background:#991b1b;font-weight:bold;" if busy_rec else "")
        self.btn_rec_go.setEnabled(not busy_play)
        self.btn_rec_drop.setVisible(busy_rec)
        has = bool(self.cmb_rec.count())
        self.btn_play.setEnabled(has and not busy_rec and not busy_play)
        self.btn_play.setText("PLAY ON ROBOT" if c.plays_on_real_robot else "PLAY")
        self.btn_play_stop.setEnabled(busy_play)
        self.btn_rec_del.setEnabled(has and not busy_rec and not busy_play)
        self.cmb_rec.setEnabled(not busy_rec and not busy_play)

    def _calibration_age_text(self):
        """The LAST saved calibration is used automatically at every start (nothing to press
        after a restart with the band still on). Say so, and how old it is."""
        now = time.time()
        if now - getattr(self, "_cal_age_t", 0.0) > 5.0:
            self._cal_age_t = now
            txt = " (last saved one - used automatically)"
            try:
                import datetime
                from emg_app import calibration as cal
                cfg = self.ctl.cfg
                rec = cal.load_calibration(cfg.DATA_FOLDER, cfg.PERSON_ID) or {}
                made = datetime.datetime.fromisoformat(str(rec.get("created_iso", "")))
                age_h = (datetime.datetime.now(made.tzinfo) - made).total_seconds() / 3600.0
                age = f"{age_h:.0f} h" if age_h < 48 else f"{age_h / 24:.0f} days"
                txt = f" (last saved one, {age} old - used automatically"
                txt += "; band put on again? press CALIBRATE)" if age_h > 8 else ")"
            except Exception:
                pass
            self._cal_age_txt = txt
        return getattr(self, "_cal_age_txt", "")

    def _toggle_tool(self):
        rc, c = self.rc, self.ctl
        if not c.sim_only:
            return
        rc.END_EFFECTOR = "gripper" if getattr(rc, "END_EFFECTOR", "gripper") == "suction" else "suction"
        c.arm.grip_closed = False
        self.arm_3d.held = None

    def _rebuild_objects(self):
        """One checkbox per simulated object (on = it is in the scene)."""
        while self.obj_box.count():
            w = self.obj_box.takeAt(0).widget()
            if w is not None:
                w.setParent(None); w.deleteLater()
        for i, o in enumerate(self.arm_3d.objects):
            cb = QCheckBox(o["name"])
            cb.setChecked(o["on"])
            cb.setStyleSheet(f"QCheckBox{{color:{o['color']};font-weight:bold;}}")
            cb.setToolTip("show / hide it. Drag it with the mouse in the 3D view to move it.")
            cb.toggled.connect(lambda on, i=i: self.arm_3d.set_object_on(i, on))
            self.obj_box.addWidget(cb)

    def _toggle_view(self):
        three = self.arm_3d.isVisible()
        self.scene_row.setVisible(not three)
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

    def _toggle_smooth(self, on):
        import robot_settings as RS
        self.ctl.set_smooth(on)
        try:
            RS.save(self.rc)
        except OSError:
            pass
        d = getattr(self, "_dlg_settings", None)
        if d is not None and d.isVisible():
            d._reload()                         # the open SETTINGS window shows the new mode's numbers

    def _toggle_unsure(self, on):
        import robot_settings as RS
        self.ctl.set_unsure(on)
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
        self.arm_3d.step(min(dt, 0.2))             # tool carries / drops simulated objects
        self._refresh()

    def _refresh(self):
        c, rc = self.ctl, self.rc
        self.lbl_src.setText(f"signal: {c.source.status}   |   status: {c.status}"
                             + (f"   |   {c.error}" if c.error else ""))
        self.lbl_model.setText(f"classifier: {'NONE' if rc.SOURCE == 'manual' else rc.CLASSIFIER.upper()}   "
                               f"{c.model_text}   ({c.rate:.1f} answers/s)")
        cal, cl = c.calib, c.classifier
        note = getattr(cl, "calibration_note", "")
        if note:
            note += self._calibration_age_text()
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
            f"counts as: {('UNSURE - ' + c.unsure) if c.unsure else c.effective}   |   stable: {c.gate.stable}   |   "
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
        self.btn_smooth.blockSignals(True)
        self.btn_smooth.setChecked(c.smooth)
        self.btn_smooth.setText("SMOOTH: ON" if c.smooth else "SMOOTH: OFF")
        self.btn_smooth.setStyleSheet("background:#166534;" if c.smooth else "")
        self.btn_smooth.blockSignals(False)
        self.btn_unsure.blockSignals(True)
        self.btn_unsure.setChecked(bool(getattr(rc, "UNSURE_ENABLED", False)))
        self.btn_unsure.setText("UNSURE: ON" if rc.UNSURE_ENABLED else "UNSURE: OFF")
        self.btn_unsure.setStyleSheet("background:#6b7280;" if rc.UNSURE_ENABLED else "")
        self.btn_unsure.blockSignals(False)
        suc = getattr(rc, "END_EFFECTOR", "gripper") == "suction"
        self.btn_tool.setText("TOOL: SUCTION" if suc else "TOOL: GRIPPER")
        self.btn_tool.setEnabled(bool(c.sim_only))
        self._refresh_rec_info()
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
