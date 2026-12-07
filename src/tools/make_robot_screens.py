"""make_robot_screens.py -- screenshots of the robot-control application for the docs.

    cd <EMG>\\src
    python tools\\make_robot_screens.py

Drives the real window in pure simulation (SOURCE = "manual", no armband, no robot) and
writes ../doc/images/robot_main.png, robot_sim_pick.png and robot_sim_stack.png.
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
    print("wrote robot_main.png, robot_sim_pick.png, robot_sim_stack.png to", OUT)
    ctl.stop()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
