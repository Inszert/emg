"""make_robot_screens.py -- screenshots of the robot-control application for the docs.

    cd <EMG>\\src
    python tools\\make_robot_screens.py

Drives the real window in pure simulation (SOURCE = "manual", no armband, no robot) and
writes ../doc/images/robot_main.png, robot_sim_pick.png, robot_sim_stack.png, robot_sim_gripper.png and the three
dialogs robot_settings.png, robot_models.png, robot_calibrate.png.
Nothing of yours is touched: the scene, the settings and the recordings go to a temporary
folder, so your saved objects / robot_settings.json / recordings.json stay as they are.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
OUT = os.path.join(os.path.dirname(SRC), "doc", "images")
for p in (os.path.join(SRC, "robot_control"), SRC):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(SRC)

TMP = tempfile.mkdtemp(prefix="robot_screens_")

import robot_config as rc                                           # noqa: E402
import arm3d                                                        # noqa: E402
import robot_settings                                               # noqa: E402

arm3d.SCENE_FILE = os.path.join(TMP, "scene.json")
robot_settings.PATH = os.path.join(TMP, "settings.json")
rc.SOURCE = "manual"
rc.TARGET = "simulation"
rc.SMOOTH_MODE = False
rc.GRIP_MIN_INTERVAL_S = 0.0        # pure simulation: no real valve to protect

from controller import Controller                                   # noqa: E402
from recordings import RecordingStore                               # noqa: E402
from PySide6.QtTest import QTest                                    # noqa: E402
from PySide6.QtWidgets import QApplication                          # noqa: E402
from gui import MainWindow                                          # noqa: E402
from arm import Z0                                                  # noqa: E402


def wait_settled(ctl, limit=8.0):
    """Let the drawn arm (and the objects) catch up with the target."""
    t = 0.0
    while t < limit:
        QTest.qWait(50)
        t += 0.05
        if ctl.arm.settled():
            break
    QTest.qWait(400)


def go(ctl, x, y, tip_z):
    """Move the tool tip to (x, y) and a tip height above the table (mm)."""
    ctl.arm.target.update(base=math.degrees(math.atan2(y, x)), reach=math.hypot(x, y),
                          z=tip_z - Z0)
    wait_settled(ctl)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    ctl = Controller(rc)
    ctl.recordings = RecordingStore(os.path.join(TMP, "recordings.json"))
    ctl.recordings.data = {}
    ctl.start()
    app = QApplication([])
    win = MainWindow(ctl, rc)
    win.resize(1500, 900)
    win.show()
    QTest.qWait(800)
    arm = ctl.arm
    view = win.arm_3d

    # a recording, made the way a user makes one: RECORD, give commands, STOP + SAVE
    ctl.start_recording()
    for g in ("WAVE_LEFT", "FIST", "UP", "OPEN", "DOWN", "OPEN"):
        ctl.trigger(g)
        wait_settled(ctl, 3.0)
    ctl.stop_recording("PICK AND PLACE")
    win._fill_rec_combo("PICK AND PLACE")
    ctl.home()
    wait_settled(ctl)

    # pick CUBE 1 with the suction, lift it
    cube1 = view.objects[0]
    go(ctl, cube1["x"], cube1["y"], 34)
    arm.apply({"grip": "close"})
    wait_settled(ctl)
    go(ctl, cube1["x"], cube1["y"], 110)
    go(ctl, 200, 0, 110)
    view.grab().save(os.path.join(OUT, "robot_sim_pick.png"))

    # put it on CUBE 2: it stacks and stays
    cube2 = view.objects[1]
    go(ctl, cube2["x"], cube2["y"], 62)
    arm.apply({"grip": "open"})
    wait_settled(ctl)
    go(ctl, 200, 0, 110)
    QTest.qWait(600)
    view.grab().save(os.path.join(OUT, "robot_sim_stack.png"))

    # the whole window, with some history
    ctl.home()
    for g in ("WAVE_LEFT", "FIST", "UP"):
        ctl.trigger(g)
        wait_settled(ctl, 3.0)
    QTest.qWait(500)
    win.grab().save(os.path.join(OUT, "robot_main.png"))
    # the same pick-up with the GRIPPER instead of the suction cup (TOOL button), zoomed in
    view.reset_objects()
    rc.END_EFFECTOR = "gripper"
    arm.grip_closed = False
    view.zoom = 1.8
    go(ctl, 200, 0, 70)
    cube1 = view.objects[0]
    go(ctl, cube1["x"], cube1["y"], 24)
    arm.apply({"grip": "close"})
    wait_settled(ctl)
    go(ctl, cube1["x"], cube1["y"], 90)
    view.grab().save(os.path.join(OUT, "robot_sim_gripper.png"))
    arm.apply({"grip": "open"})
    wait_settled(ctl)
    rc.END_EFFECTOR = "suction"
    view.zoom = 1.0
    view.reset_objects()
    ctl.home()
    wait_settled(ctl)

    # the three dialogs (all non-modal, so they can be grabbed while the window is up)
    from dialogs import CalibDialog
    rc.GRIP_MIN_INTERVAL_S = 5.0       # the real default, so SETTINGS shows what a user sees
    win._open_settings()
    win._dlg_settings.resize(620, 1750)  # tall enough that every group is visible
    QTest.qWait(700)
    win._dlg_settings.grab().save(os.path.join(OUT, "robot_settings.png"))
    win._dlg_settings.close()
    win._open_models()
    QTest.qWait(900)
    from PySide6.QtWidgets import QTableWidget
    tbl = win._dlg_models.findChildren(QTableWidget)[0]
    rows = [r for r in range(tbl.rowCount())          # the robot models, scroll to the last one
            if any("ROB_CONTROL_V4" in (tbl.item(r, c).text() if tbl.item(r, c) else "")
                   for c in range(tbl.columnCount()))]
    if rows:
        tbl.scrollToItem(tbl.item(rows[-1], 2) or tbl.item(rows[-1], 0),
                         QTableWidget.PositionAtBottom)
    QTest.qWait(300)
    win._dlg_models.grab().save(os.path.join(OUT, "robot_models.png"))
    win._dlg_models.close()
    ctl.calib.start()                  # the button needs a real armband; the dialog does not
    dlg = CalibDialog(ctl, win)
    dlg.resize(760, 780)
    dlg.show()
    QTest.qWait(700)
    dlg.grab().save(os.path.join(OUT, "robot_calibrate.png"))
    dlg.close()
    ctl.calib.cancel()
    print("wrote robot_main, robot_sim_pick, robot_sim_stack, robot_sim_gripper, robot_settings, robot_models, "
          "robot_calibrate (.png) to", OUT)
    ctl.stop()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
