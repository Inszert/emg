"""
run_robot_control.py -- start gesture -> robot control.

    cd <EMG>\\src
    python robot_control\\run_robot_control.py              (settings: robot_config.py)
    python robot_control\\run_robot_control.py --list-models
    python robot_control\\run_robot_control.py --source replay --classifier ml
    python robot_control\\run_robot_control.py --target both --classifier nn
    python robot_control\\run_robot_control.py --no-gui --duration 20   (text only)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
for p in (HERE, SRC):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(SRC)

import robot_config as rc                                   # noqa: E402
import robot_settings                                       # noqa: E402

for _note in robot_settings.load(rc):                       # robot_settings.json on top
    print('settings:', _note)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["myo", "replay", "manual"])
    ap.add_argument("--classifier", choices=["ml", "nn"])
    ap.add_argument("--target", choices=["auto", "simulation", "real", "both"])
    ap.add_argument("--person")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="stop after N seconds (0 = until closed)")
    ap.add_argument("--grab", help="save a screenshot of the window to this PNG "
                                   "after --duration seconds (testing)")
    a = ap.parse_args(argv)
    if a.source: rc.SOURCE = a.source
    if a.classifier:
        rc.CLASSIFIER = a.classifier
        rc.USE_SAVED_SELECTION = False
    if a.target: rc.TARGET = a.target
    if a.person: rc.PERSON_ID = a.person

    from engine import init_emg_app, list_models
    if a.list_models:
        cfg = init_emg_app(rc)
        print(f"{'fam':4} {'id':28} {'acc':>7}  in-app-selection")
        for fam, mid, name, acc, sel, ok in list_models():
            print(f"{fam:4} {mid:28} {acc:>7}  {'YES' if sel else ''}"
                  f"{'' if ok else '  (file missing)'}")
        print("\nUse these ids in ML_MODELS / NN_MODELS in robot_config.py.")
        return 0

    from controller import Controller
    ctl = Controller(rc)
    print(f"source={rc.SOURCE} classifier={rc.CLASSIFIER} target={rc.TARGET} "
          f"wearer={ctl.cfg.PERSON_ID}")
    saved = getattr(ctl, "saved_selection", None)
    if saved:
        print(f"NOTE: the saved selection in robot_control\\selection.json decides the "
              f"models: {saved[0].upper()} {saved[1]}. robot_config.py CLASSIFIER is "
              f"ignored. Use the MODELS button to change it, or set "
              f"USE_SAVED_SELECTION = False.")
    started = ctl.start()
    if not started and rc.SOURCE != "manual":
        # armband mode could not start (no model / no calibration ...): buttons only
        print("ARMBAND MODE NOT AVAILABLE:", ctl.error)
        print("-> falling back to manual mode: use the TEST GESTURE buttons.")
        try:
            ctl.stop()
        except Exception:
            pass
        rc.SOURCE = "manual"
        ctl = Controller(rc)
        started = ctl.start()
    if not started:
        print("START FAILED:", ctl.error)
        return 1

    if a.no_gui:
        t_end = time.time() + (a.duration or 1e9)
        last = time.perf_counter(); shown = 0
        try:
            while time.time() < t_end:
                now = time.perf_counter(); ctl.tick(now - last); last = now
                while len(ctl.history) > shown and False:
                    pass
                time.sleep(0.03)
        except KeyboardInterrupt:
            pass
        for row in reversed(ctl.history):
            print(f"{row['t']}  {row['label']:11} {row['conf']*100:3.0f}%  {row['action']}")
        ctl.stop()
        return 0

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from gui import MainWindow
    app = QApplication(sys.argv[:1])
    win = MainWindow(ctl, rc)
    win.show()
    if not a.grab:
        win.start_fullscreen()          # opens full screen (F11 / NORMAL SIZE button)
    if a.duration:
        def end():
            if a.grab:
                win.grab().save(a.grab)
            win.close(); app.quit()
        QTimer.singleShot(int(a.duration * 1000), end)
    code = app.exec()
    try:
        ctl.stop()
    except Exception:
        pass
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)                 # skip interpreter teardown (Qt + threads can crash there)


if __name__ == "__main__":
    sys.exit(main())
