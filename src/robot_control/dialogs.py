"""dialogs.py -- the CALIBRATE window and the MODELS window."""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog,
                               QHBoxLayout, QHeaderView, QLabel, QListWidget,
                               QListWidgetItem, QProgressBar, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

BG, PANEL, TEXT, MUTED = "#14171c", "#1c2027", "#e6e9ee", "#8b94a3"
STYLE = (f"QDialog,QWidget{{background:{BG};color:{TEXT};}}"
         f"QLabel{{background:none;}}"
         f"QPushButton{{background:#2a303b;border:0;border-radius:6px;padding:8px 16px;}}"
         f"QPushButton:hover{{background:#353d4b;}}"
         f"QPushButton:disabled{{color:#4b5563;background:#1f242c;}}")


# =============================================================================
#  CALIBRATION
# =============================================================================
class ChannelBars(QLabel):
    """Live level of every channel; the REST limit is drawn while taking REST."""

    def __init__(self):
        super().__init__()
        self.levels, self.limit, self.hold = None, None, None
        self.setMinimumHeight(190)

    def set(self, levels, limit, hold=None):
        self.levels, self.limit, self.hold = levels, limit, hold
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(PANEL))
        lv = self.levels
        n = 8 if lv is None else len(lv)
        top = max(300.0, 1.15 * float(np.max(lv)) if lv is not None and len(lv) else 300.0,
                  1.3 * (self.limit or 0))
        W, H = self.width() - 20, self.height() - 34
        bw = W / n
        for k in range(n):
            v = 0.0 if lv is None else float(lv[k])
            x = 10 + k * bw
            h = H * min(1.0, v / top)
            over = self.limit is not None and v > self.limit
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#ef4444" if over else "#60a5fa"))
            p.drawRoundedRect(QRectF(x + 6, 10 + H - h, bw - 12, h), 3, 3)
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(x, 10 + H - h - 16, bw, 14), Qt.AlignHCenter, f"{v:.0f}")
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(x, self.height() - 22, bw, 16), Qt.AlignHCenter, f"CH{k + 1}")
        if self.limit:
            y = 10 + H - H * min(1.0, self.limit / top)
            pen = QPen(QColor("#f59e0b"), 1, Qt.DashLine)
            p.setPen(pen)
            p.drawLine(10, int(y), self.width() - 10, int(y))
            p.drawText(14, int(y) - 3, f"REST limit {self.limit:.0f}")


class CalibDialog(QDialog):
    V3_TEXT = "V3  patterns - V2 plus per-gesture templates and a MOVE AT REST check (needs a v3 model)"

    def __init__(self, ctl, parent=None):
        super().__init__(parent)
        self.ctl = ctl
        self.setWindowTitle("Calibrate the wearer")
        self.setStyleSheet(STYLE)
        self.resize(760, 640)
        lay = QVBoxLayout(self)
        self.title = QLabel(""); f = QFont(); f.setPointSize(18); f.setBold(True)
        self.title.setFont(f); self.title.setWordWrap(True)
        self.sub = QLabel(""); self.sub.setStyleSheet(f"color:{MUTED};"); self.sub.setWordWrap(True)
        self.big = QLabel(""); g = QFont(); g.setPointSize(13); self.big.setFont(g)
        self.big.setWordWrap(True)
        self.bars = ChannelBars()
        self.steps = QListWidget(); self.steps.setMaximumHeight(170)
        self.steps.setStyleSheet(f"QListWidget{{background:{PANEL};border:0;}}")
        self.steps.itemDoubleClicked.connect(self._goto)
        self.msg = QLabel(""); self.msg.setWordWrap(True)
        self.alert = QLabel(""); self.alert.setWordWrap(True)
        self.alert.setStyleSheet("background:#7f1d1d;color:#fff;font-size:15px;"
                                 "font-weight:bold;padding:8px;")
        self.alert.hide()
        # V1 / V2 chooser (only while no take has been made: a new plan throws the takes away)
        vrow = QHBoxLayout()
        self.ver = QComboBox()
        self.ver.addItem("V1  quick sweep - one hold per gesture by default", 1)
        self.ver.addItem("V2  supervised - several holds per gesture, optimised for the models", 2)
        if ctl.calib.v3_enabled:
            self.ver.addItem(self.V3_TEXT, 3)
        self.ver.setCurrentIndex(max(0, self.ver.findData(ctl.calib.version)))
        self.ver.setToolTip("V1: as before. V2: every gesture REPS times, then ~20-35 s of "
                            "optimisation against the classifier in use (checked on held-out "
                            "holds; V1's numbers are saved instead if V2 is not better).")
        self.ver.setMinimumHeight(34)
        self.ver.setStyleSheet("QComboBox{background:#262b34;color:#e6e9ee;font-size:14px;"
                               "border:1px solid #3a4150;border-radius:5px;padding:3px 10px;}"
                               "QComboBox:hover{border-color:#6b7586;}"
                               "QComboBox QAbstractItemView{background:#1c2027;color:#e6e9ee;"
                               "selection-background-color:#3a4150;}")
        vrow.addWidget(QLabel("CALIBRATION VERSION:"))
        self.reps = QSpinBox(); self.reps.setRange(ctl.calib.min_reps, ctl.calib.max_reps)
        self.reps.setValue(ctl.calib.reps)
        self.reps.setPrefix("repeats: ")
        self.reps.setToolTip("holds per gesture. V1: 1 = the quick sweep, more are pooled per "
                             "gesture; V2: at least 2 (one is held out to check the fit). "
                             "Each version remembers its own number.")
        self.ver.currentIndexChanged.connect(self._version_changed)
        self.reps.valueChanged.connect(self._configure)
        vrow.addWidget(self.ver, 1); vrow.addWidget(self.reps)
        self.opt_bar = QProgressBar(); self.opt_bar.setRange(0, 100); self.opt_bar.hide()
        self.opt_bar.setStyleSheet("QProgressBar{background:#1f242c;border:0;height:14px;}"
                                   "QProgressBar::chunk{background:#3b82f6;}")
        lay.addLayout(vrow)
        self.v3_box = QCheckBox("enable calibration V3 (experimental: stores per-gesture templates; "
                                "only a model trained on them - V5CALIBV3 / V6V3IN - uses them)")
        self.v3_box.setChecked(ctl.calib.v3_enabled)
        self.v3_box.setToolTip("Off (default): this window is exactly V1/V2. On: a third choice, V3, "
                               "appears. Remembered for the next start with SETTINGS -> APPLY + SAVE.")
        self.v3_box.toggled.connect(self._v3_toggled)
        lay.addWidget(self.v3_box)
        self.rec = QLabel(""); self.rec.setWordWrap(True)
        lay.addWidget(self.rec)
        self._recommend()
        lay.addWidget(self.opt_bar)
        for w in (self.title, self.alert, self.sub, self.big, self.bars,
                  QLabel("takes (double-click one to redo it):"), self.steps, self.msg):
            lay.addWidget(w)
        row = QHBoxLayout()
        self.b_take = QPushButton("TAKE"); self.b_take.clicked.connect(ctl.calib.take)
        self.b_next = QPushButton("NEXT >"); self.b_next.clicked.connect(ctl.calib.accept)
        self.b_save = QPushButton("SAVE CALIBRATION"); self.b_save.clicked.connect(self._save)
        self.b_cancel = QPushButton("CANCEL"); self.b_cancel.clicked.connect(self._cancel)
        for b in (self.b_take, self.b_next, self.b_save, self.b_cancel):
            row.addWidget(b)
        lay.addLayout(row)
        self.timer = QTimer(self); self.timer.timeout.connect(self.refresh)
        self.timer.start(60)

    def _recommend(self):
        """Say which version suits the model in use; preselect V3 when the model cannot run without it."""
        c = self.ctl.calib
        rec = getattr(self.ctl, "recommended_calibration", None)
        ver, why = rec() if rec else (2, "V2 (supervised, several holds)")
        if ver == 3 and not c.v3_enabled:
            c.set_v3_enabled(True)                  # the model cannot run without V3: offer it
            self.v3_box.blockSignals(True); self.v3_box.setChecked(True); self.v3_box.blockSignals(False)
            if self.ver.findData(3) < 0:
                self.ver.addItem(self.V3_TEXT, 3)
        if ver == 3 and not c.takes and c.version != ver and self.ver.findData(ver) >= 0:
            c.configure(version=ver)
            self.ver.blockSignals(True)
            self.ver.setCurrentIndex(self.ver.findData(ver))
            self.ver.blockSignals(False)
            self.reps.blockSignals(True)
            self.reps.setRange(c.min_reps, c.max_reps); self.reps.setValue(c.reps)
            self.reps.blockSignals(False)
        self.rec.setText(f"recommended for the model in use: V{ver} - {why}")
        self.rec.setStyleSheet("color:" + ("#fbbf24" if ver == 3 else "#9aa4b2") + ";")

    def _v3_toggled(self, on):
        """Show / hide the V3 choice. Hiding it while chosen falls back to V2."""
        c = self.ctl.calib
        c.set_v3_enabled(on)
        if on and not c.takes:
            c.configure(version=3)          # switching V3 on = you want to calibrate with it
        self.ver.blockSignals(True)
        i3 = self.ver.findData(3)
        if on and i3 < 0:
            self.ver.addItem(self.V3_TEXT, 3)
        elif not on and i3 >= 0:
            self.ver.removeItem(i3)
        self.ver.setCurrentIndex(max(0, self.ver.findData(c.version)))
        self.ver.blockSignals(False)
        self.reps.blockSignals(True)
        self.reps.setRange(c.min_reps, c.max_reps)
        self.reps.setValue(c.reps)
        self.reps.blockSignals(False)

    def _configure(self, *_a):
        """The repeats spinbox moved: applies to the version shown."""
        self.ctl.calib.configure(reps=self.reps.value())

    def _version_changed(self, *_a):
        """V1 <-> V2: switch version, then show THAT version's own number of repeats."""
        c = self.ctl.calib
        c.configure(version=self.ver.currentData())
        self.reps.blockSignals(True)
        self.reps.setRange(c.min_reps, c.max_reps)
        self.reps.setValue(c.reps)
        self.reps.blockSignals(False)

    def _goto(self, item):
        self.ctl.calib.goto(item.data(Qt.UserRole))

    def _save(self):
        self.ctl.calib.save()

    def _cancel(self):
        if self.ctl.calib.active:
            self.ctl.calib.cancel()
        self.close()

    def closeEvent(self, e):
        if self.ctl.calib.active:
            self.ctl.calib.cancel()
        self.timer.stop()
        super().closeEvent(e)

    def refresh(self):
        c = self.ctl.calib
        text = c.alert
        self.alert.setText(("⚠  " + text) if text else "")
        self.alert.setVisible(bool(text))
        if not c.active and c.state != "optimize":
            if c.result:
                self.msg.setText(c.result)
                self.msg.setStyleSheet(f"color:{'#22c55e' if c.result_ok else '#ef4444'};font-size:14px;")
                self.title.setText("Calibration saved" if c.result_ok else "Calibration stopped")
                self.b_take.setEnabled(False); self.b_next.setEnabled(False)
                self.b_save.setEnabled(False)
                self.b_cancel.setText("CLOSE")
            return
        st = c.state
        lab = c.label or "-"
        key = c.key or "-"
        busy = st in ("prepare", "capture", "optimize")
        self.ver.setEnabled(not busy and not c.takes)
        self.v3_box.setEnabled(not busy and not c.takes)
        self.reps.setEnabled(not busy and not c.takes)
        self.opt_bar.setVisible(st == "optimize")
        self.opt_bar.setValue(int(100 * c.progress))
        self.b_cancel.setText("CANCEL")
        self.title.setText(c.instruction())
        n = len(c.steps)
        self.sub.setText(f"V{c.version}   |   take {min(c.i + 1, n)} of {n}   |   "
                         f"each take lasts {c.seconds_for(key):.1f} s   |   "
                         f"rest limit {c.rest_limit:.0f} counts")
        limit = c.rest_limit if lab == "REST" and st != "finish" else None
        self.bars.set(c.live, limit)
        peak = ""
        if c.live is not None and len(c.live):
            k = int(np.argmax(c.live))
            peak = f"now: loudest CH{k + 1} at {c.live[k]:.0f} counts"
            if lab == "REST" and c.live[k] > c.rest_limit:
                peak += f"   -  ABOVE {c.rest_limit:.0f}: the hand may not be relaxed"
        if st == "idle":
            self.big.setText("Press TAKE when you are ready.   " + peak)
        elif st == "prepare":
            self.big.setText(f"get ready ... {c.seconds_left:.1f} s   " + peak)
        elif st == "capture":
            self.big.setText(f"HOLD   {c.seconds_left:.1f} s   " + peak)
        elif st == "optimize":
            self.big.setText(f"optimising ... {int(100 * c.progress)} %   (about "
                             f"{getattr(c.cfg, 'CALIBRATION_V2_SECONDS', 20):.0f}-35 s: levels from every hold, "
                             "checked against the classifier on held-out holds)")
        elif st == "review":
            t = c.takes.get(key, {})
            self.big.setText(("OK  " if t.get("ok") and not t.get("warn") else
                              "WARNING  " if t.get("ok") else "TOO WEAK  ")
                             + t.get("note", ""))
        else:
            self.big.setText("every take is done")
        self.b_take.setText("RETAKE" if st == "review" else "TAKE")
        self.b_take.setEnabled(st in ("idle", "review"))
        self.b_next.setEnabled(st == "review")
        self.b_save.setText("SAVE + OPTIMISE" if c.version >= 2 else "SAVE CALIBRATION")
        self.b_save.setEnabled("REST" in c.takes and st in ("idle", "review", "finish"))
        self.msg.setText(c.result if c.result and not c.active else "")
        # steps list
        rows = c.step_rows()
        if self.steps.count() != len(rows):
            self.steps.clear()
            for _ in rows:
                self.steps.addItem(QListWidgetItem())
        mark = {"ok": "✓", "warn": "!", "bad": "✗", "current": "▶", "todo": " "}
        col = {"ok": "#22c55e", "warn": "#f59e0b", "bad": "#ef4444",
               "current": "#60a5fa", "todo": MUTED}
        for r, it in zip(rows, [self.steps.item(i) for i in range(len(rows))]):
            it.setText(f"{mark[r['state']]}  {r['label']:12} {r['note']}")
            it.setForeground(QColor(col[r["state"]]))
            it.setData(Qt.UserRole, r["index"])


# =============================================================================
#  MODELS
# =============================================================================
class ModelsDialog(QDialog):
    COLS = ["use", "type", "model", "window acc", "macro F1", "vote acc",
            "on {w} (never saw)", "trained on", "calib / adapt", "best calibration", "ms", "size"]

    def __init__(self, ctl, parent=None):
        super().__init__(parent)
        self.ctl = ctl
        self.setWindowTitle("Models: choose what decides the gesture")
        self.setStyleSheet(STYLE)
        self.resize(1250, 640)
        lay = QVBoxLayout(self)
        self.head = QLabel(""); self.head.setStyleSheet(f"color:{MUTED};"); self.head.setWordWrap(True)
        lay.addWidget(self.head)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setStyleSheet("QTableWidget{border:0;gridline-color:#262b34;}"
                                 "QHeaderView::section{background:#262b34;color:#8b94a3;border:0;padding:4px;}")
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(7, QHeaderView.Stretch)
        lay.addWidget(self.table, 1)
        self.verdict = QLabel(""); self.verdict.setWordWrap(True)
        self.stats = QLabel(""); self.stats.setWordWrap(True); self.stats.setStyleSheet(f"color:{MUTED};")
        lay.addWidget(self.verdict); lay.addWidget(self.stats)
        row = QHBoxLayout()
        self.b_apply = QPushButton("APPLY NOW")
        self.b_save = QPushButton("APPLY + SAVE AS DEFAULT")
        self.b_refresh = QPushButton("REFRESH LIST")
        self.b_close = QPushButton("CLOSE")
        self.b_apply.clicked.connect(lambda: self._apply(False))
        self.b_save.clicked.connect(lambda: self._apply(True))
        self.b_refresh.clicked.connect(self.reload)
        self.b_close.clicked.connect(self.close)
        for b in (self.b_apply, self.b_save, self.b_refresh, self.b_close):
            row.addWidget(b)
        lay.addLayout(row)
        self.entries, self.boxes, self._sig = [], {}, None
        self.reload()
        self.watch = QTimer(self); self.watch.timeout.connect(self._watch)
        self.watch.start(3000)

    @staticmethod
    def _calib_text(e):
        from calibrator import recommended_version
        ver, _why = recommended_version(dict(e.meta, family=e.family))
        return f"V{ver} (required)" if ver == 3 else f"V{ver}"

    # -- list ------------------------------------------------------------
    @staticmethod
    def _signature():
        from emg_app import zoo
        sig = []
        root = zoo.zoo_root()
        if os.path.isdir(root):
            for n in sorted(os.listdir(root)):
                m = os.path.join(root, n, "meta.json")
                if os.path.isfile(m):
                    sig.append((n, os.path.getmtime(m)))
        return sig

    def _watch(self):
        try:
            if self._signature() != self._sig:
                self.reload()
        except OSError:
            pass

    def _selected_ids(self):
        return [e.id for e in self.entries if self.boxes.get(e.id) and self.boxes[e.id].isChecked()]

    def reload(self):
        from emg_app import zoo
        cfg = self.ctl.cfg
        keep = set(self._selected_ids()) or self._current_ids()
        self._sig = self._signature()
        self.entries = sorted(
            zoo.list_entries(),
            key=lambda e: (e.family, -(e.window_acc or 0.0)))
        wearer = cfg.PERSON_ID
        self.table.setHorizontalHeaderLabels([c.format(w=wearer) for c in self.COLS])
        self.table.setRowCount(len(self.entries))
        self.boxes = {}
        for r, e in enumerate(self.entries):
            sc = e.scores
            box = QCheckBox(); box.setChecked(e.id in keep and e.exists)
            box.setEnabled(e.exists)
            box.toggled.connect(lambda on, eid=e.id: self._toggled(eid, on))
            self.boxes[e.id] = box
            self.table.setCellWidget(r, 0, box)
            pp = sc.get("per_person") or {}
            ex = e.excluded
            people = [p for p in pp if p not in ex] or []
            trained = ", ".join(people) if people else "?"
            if ex:
                trained += f"   (WITHOUT {', '.join(ex)})"
            tw = e.trained_with
            on_w = pp.get(wearer)
            if on_w is None and wearer in (sc.get("excluded_held_out") or {}):
                on_w = sc["excluded_held_out"][wearer]
            pct = lambda v: "" if v is None else f"{float(v) * 100:.1f}%"
            vals = [e.family.upper(), e.name, pct(e.window_acc), pct(e.macro_f1),
                    pct(sc.get("vote_acc")), pct(on_w), trained,
                    f"{tw.get('calibration', '-')} / adapt {'yes' if tw.get('adapt') else 'no'}",
                    self._calib_text(e),
                    "" if e.meta.get("latency_ms") is None else f"{e.meta['latency_ms']:.0f}",
                    zoo.human_size(e.size_bytes) if e.size_bytes is not None else ""]
            for c, v in enumerate(vals, start=1):
                it = QTableWidgetItem(v)
                if not e.exists:
                    it.setForeground(QColor("#ef4444"))
                self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(7, QHeaderView.Stretch)
        self._summary()

    def _current_ids(self):
        cfg = self.ctl.cfg
        if not getattr(cfg, "MODEL_SELECTION_ENABLED", False):
            return set()
        fam = self.ctl.rc.CLASSIFIER
        return set(cfg.SELECTED_ML if fam == "ml" else cfg.SELECTED_NN)

    def _toggled(self, eid, on):
        if on:                                  # one family at a time
            fam = next(e.family for e in self.entries if e.id == eid)
            for e in self.entries:
                if e.family != fam and self.boxes[e.id].isChecked():
                    self.boxes[e.id].blockSignals(True)
                    self.boxes[e.id].setChecked(False)
                    self.boxes[e.id].blockSignals(False)
        self._summary()

    def _chosen(self):
        ids = self._selected_ids()
        by = {e.id: e for e in self.entries}
        return [by[i] for i in ids]

    def _summary(self):
        from emg_app import zoo
        ctl = self.ctl
        cur = ctl.classifier
        now = (zoo.describe_selection(ctl.rc.CLASSIFIER) or
               "the default model file (no zoo selection)")
        self.head.setText(
            f"running now: {ctl.rc.CLASSIFIER.upper()}  -  {now}.  "
            "Tick one model, or several of the SAME family for a soft vote. "
            "'on <wearer>' is the accuracy a model that never saw that person got on them; "
            "'trained on' lists who the shipped model was trained with.")
        chosen = self._chosen()
        if not chosen:
            self.verdict.setText("nothing ticked")
            self.verdict.setStyleSheet("color:#f59e0b;")
            self.stats.setText("")
            self.b_apply.setEnabled(False); self.b_save.setEnabled(False)
            return
        ok, why = zoo.check_vote(chosen)
        s = zoo.selection_summary(chosen)
        self.b_apply.setEnabled(ok); self.b_save.setEnabled(ok)
        fam = chosen[0].family.upper()
        if ok:
            kind = "single model" if len(chosen) == 1 else f"soft vote of {len(chosen)}"
            self.verdict.setText(f"{fam}: {kind} - " + ", ".join(s["names"]))
            self.verdict.setStyleSheet("color:#22c55e;")
        else:
            self.verdict.setText(f"cannot be used together: {why}")
            self.verdict.setStyleSheet("color:#ef4444;")
        txt = []
        if len(chosen) >= 2 and ok:
            try:
                vs = zoo.vote_stats(chosen)
            except Exception:
                vs = None
            if vs:
                pp = vs["subject_independent"]["per_subject"]
                txt.append(f"measured soft-vote score (leave-one-person-out): window accuracy "
                           f"{vs['window_accuracy'] * 100:.1f}% (+-{vs['window_accuracy_std'] * 100:.1f}), "
                           f"macro F1 {vs['window_macro_f1'] * 100:.1f}%, per person: "
                           + ", ".join(f"{k} {v * 100:.0f}%" for k, v in pp.items()))
            else:
                txt.append("no measured score for this combination (needs 2+ models of one family, "
                           "none trained without somebody, same dataset)")
        if s["size_known"]:
            from emg_app.zoo import human_size
            txt.append(f"total size {human_size(s['size_bytes'])}")
        self.stats.setText("   |   ".join(txt))

    def _apply(self, save):
        chosen = self._chosen()
        if not chosen:
            return
        self.ctl.apply_selection(chosen[0].family, [e.id for e in chosen], save=save)
        self._summary()
        self.verdict.setText(self.verdict.text() + ("   -> applied and saved as default"
                                                    if save else "   -> applied, loading ..."))

    def closeEvent(self, e):
        self.watch.stop()
        super().closeEvent(e)


# =============================================================================
#  SETTINGS  (speed, limits, when a gesture counts, step sizes)
# =============================================================================
class SettingsDialog(QDialog):
    def __init__(self, ctl, parent=None):
        super().__init__(parent)
        import robot_settings as RS
        from PySide6.QtWidgets import (QDoubleSpinBox, QFormLayout, QGroupBox,
                                       QScrollArea, QSpinBox, QWidget)
        self.RS, self.ctl, self.rc = RS, ctl, ctl.rc
        self.setWindowTitle("Settings - speed, limits, gestures")
        self.setStyleSheet(STYLE + "QSpinBox,QDoubleSpinBox{background:#262b34;border:0;"
                           "padding:4px;min-width:90px;}")
        self.resize(560, 720)
        outer = QVBoxLayout(self)
        outer.addWidget(self._muted(
            "Changes apply to the running app and to the robot at once (APPLY), and are "
            "remembered for the next start with APPLY + SAVE. The target limits can only be "
            "set inside what the helper and the Magician allow; anything outside is "
            "corrected and listed below."))
        self.mode_note = self._muted("")
        outer.addWidget(self.mode_note)
        body = QWidget(); lay = QVBoxLayout(body)
        self.spin = {}
        groups = {}
        gb_style = "QGroupBox{border:1px solid #2d343f;margin-top:10px;padding-top:8px;}"
        for (g, name, sub, label, kind, lo, hi, st, unit) in RS.FIELDS:
            if g not in groups:
                box = QGroupBox(g); box.setStyleSheet(gb_style)
                groups[g] = QFormLayout(box); lay.addWidget(box)
            w = QSpinBox() if kind == "int" else QDoubleSpinBox()
            w.setRange(lo, hi); w.setSingleStep(st)
            if kind == "float":
                w.setDecimals(2 if st < 0.1 else 1)
            if unit:
                w.setSuffix(" " + unit)
            w.setValue(RS.get_value(self.rc, name, sub))
            groups[g].addRow(label, w)
            self.spin[(name, sub)] = w
        box = QGroupBox("WHAT EACH GESTURE DOES (one step; 0 = not used)")
        box.setStyleSheet(gb_style)
        form = QFormLayout(box); lay.addWidget(box)
        self.step = {}
        for gname, act in self.rc.GESTURE_ACTIONS.items():
            if not act or not any(k in act for k, *_ in RS.STEP_KEYS):
                continue
            row = QHBoxLayout()
            for key, label, unit, lo, hi in RS.STEP_KEYS:
                w = QDoubleSpinBox(); w.setRange(lo, hi); w.setDecimals(1)
                w.setSuffix(" " + unit); w.setValue(float(act.get(key, 0.0)))
                row.addWidget(QLabel(label)); row.addWidget(w)
                self.step[(gname, key)] = w
            form.addRow(gname, row)
        from PySide6.QtWidgets import QCheckBox as _CB
        box = QGroupBox("CALIBRATION"); box.setStyleSheet(gb_style)
        cl = QVBoxLayout(box); lay.addWidget(box)
        self.v3_box = _CB("offer calibration V3 in the CALIBRATE window (experimental, default OFF)")
        self.v3_box.setChecked(bool(getattr(self.rc, "CALIBRATION_V3", False)))
        self.v3_box.setToolTip("V3 = V2 + per-gesture templates + a MOVE AT REST check. Only a model "
                               "trained with the 'v3' feature family uses the templates. Off: nothing "
                               "changes anywhere.")
        cl.addWidget(self.v3_box)
        lay.addStretch(1)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        self.speed_note = self._muted("")
        outer.addWidget(self.speed_note)
        self.msg = self._muted("")
        outer.addWidget(self.msg)
        row = QHBoxLayout()
        for text, fn in (("APPLY", self.on_apply), ("APPLY + SAVE", self.on_save),
                         ("DEFAULTS", self.on_defaults), ("CLOSE", self.close)):
            b = QPushButton(text); b.clicked.connect(fn); row.addWidget(b)
        outer.addLayout(row)
        self.spin[("BRIDGE_SPEED_PERCENT", None)].valueChanged.connect(self._speed_hint)
        self._speed_hint()
        self._mode_text()

    def _mode_text(self):
        sm = bool(getattr(self.rc, "SMOOTH_MODE", False))
        self.mode_note.setText(
            ("MODE: SMOOTH - the 'when a gesture counts' numbers below are SMOOTH's own "
             "(no pauses between gestures; stops on REST / not sure). " if sm else
             "MODE: STEPS - the 'when a gesture counts' numbers below are the step mode's. ")
            + "The SMOOTH button swaps them; edit either set here, APPLY + SAVE keeps it per mode; "
              "DEFAULTS restores the built-in numbers.")
        self.mode_note.setStyleSheet("color:" + ("#86efac" if sm else MUTED) + ";")

    @staticmethod
    def _muted(text):
        l = QLabel(text); l.setWordWrap(True); l.setStyleSheet("color:" + MUTED + ";")
        return l

    def _speed_hint(self, *_):
        v = self.spin[("BRIDGE_SPEED_PERCENT", None)].value()
        self.speed_note.setText(
            "Robot speed: " + ("slow - fine for first tests." if v <= 20 else
                               "MEDIUM - keep your hand at the power switch." if v <= 50 else
                               "FAST - the arm crosses the workspace in about a second; "
                               "clear the area."))

    def _collect(self):
        return ({k: w.value() for k, w in self.spin.items()},
                {k: w.value() for k, w in self.step.items()})

    def _push(self, notes):
        c, rc = self.ctl, self.rc
        if c.use_robot and c.link.state == "connected":
            c.link.set_speed(rc.BRIDGE_SPEED_PERCENT)
        bad = c.arm.outside_limits()
        text = ""
        if notes:
            text += "Corrected: " + "; ".join(notes) + "\n"
        if bad:
            text += ("The current target is outside the new limits: " + "; ".join(bad)
                     + " - moves further out are refused until it is back inside.")
        self.msg.setText(text or "Applied.")
        p = self.parent()
        if p is not None and hasattr(p, "lbl_rules"):
            p.lbl_rules.setText(p._rules_text())

    def on_apply(self):
        vals, steps = self._collect()
        calib = getattr(self.ctl, "calib", None)
        if calib is not None:
            calib.set_v3_enabled(self.v3_box.isChecked())
        else:
            self.rc.CALIBRATION_V3 = self.v3_box.isChecked()
        self._push(self.RS.apply(self.rc, vals, steps))
        self._reload()

    def on_save(self):
        self.on_apply()
        try:
            self.RS.save(self.rc)
            self.msg.setText(self.msg.text() + "\nSaved to robot_settings.json.")
        except OSError as exc:
            self.msg.setText(self.msg.text() + "\nCould not save: " + str(exc))

    def on_defaults(self):
        self.RS.reset_defaults(self.rc)
        self._reload()
        self._push([])
        self.msg.setText("Back to the values in robot_config.py (not saved until APPLY + SAVE).")

    def _reload(self):
        self._mode_text()
        self.v3_box.setChecked(bool(getattr(self.rc, "CALIBRATION_V3", False)))
        for (name, sub), w in self.spin.items():
            w.setValue(self.RS.get_value(self.rc, name, sub))
        for (g, key), w in self.step.items():
            w.setValue(float(self.rc.GESTURE_ACTIONS[g].get(key, 0.0)))
