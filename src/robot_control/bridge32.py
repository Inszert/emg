#!/usr/bin/env python
"""
bridge32.py -- the small robot-side process for the REAL Dobot Magician.

WHY A SEPARATE PROGRAM
  Dobot's DobotDll.dll is 32-bit, so it needs a 32-bit Python. The neural net
  (PyTorch) needs 64-bit Python. They cannot live in one process, so:

      run_robot_control.py (64-bit: Myo + ML/NN)  --localhost TCP-->  this file (32-bit)
                                                                  |
                                                       DobotDllType -> robot

  This file only receives target poses as JSON lines, e.g.
      {"x": 250, "y": 0, "z": 60, "r": 0, "grip": false}
  and drives the arm with the documented command queue (queue one move, wait
  until it has run, queue the newest target).

RUN IT (32-bit Python, DobotStudio / DobotLab / DobotLink CLOSED):
      py -3-32 bridge32.py --sdk-dir "C:\\path\\to\\DobotDemo" --home
  Test without any robot or DLL (works with any Python):
      python bridge32.py --simulate

SAFETY (all of it is conservative on purpose; edit LIMITS if you must):
  * every target is clamped into LIMITS before it is sent;
  * speed ratio defaults to 10 % (--speed);
  * if no message arrives for --silence seconds, no further moves are sent
    (the arm simply holds its last pose);
  * on exit the queue is stopped and cleared and the port is released.
  * Nothing here has been run on a real arm yet. First run: hand near the
    power switch, nothing in the workspace, no object in the gripper.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import socket
import struct
import sys
import time

#  mm / degrees. Deliberately narrower than the arm's real envelope.
LIMITS = {"x": (150.0, 300.0), "y": (-150.0, 150.0),
          "z": (20.0, 130.0), "r": (-90.0, 90.0)}
MIN_STEP_MM = 2.0          # do not re-send a target closer than this


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class SimDriver:
    """No robot: prints what would be sent. For testing the plumbing."""
    name = "SIMULATE (no robot, no DLL)"

    def __init__(self, *_a, **_k):
        self._busy_until = 0.0

    def home(self):
        print("[bridge] HOME")

    def move(self, x, y, z, r):
        print(f"[bridge] MOVE x={x:6.1f} y={y:6.1f} z={z:6.1f} r={r:5.1f}")
        self._busy_until = time.perf_counter() + 0.3

    def grip(self, on):
        print(f"[bridge] GRIPPER {'ON' if on else 'OFF'}")

    def busy(self):
        return time.perf_counter() < self._busy_until

    def close(self):
        print("[bridge] closed")


class DllDriver:
    """The real arm through Dobot's DobotDllType (queue pattern from the guide)."""
    name = "REAL ROBOT (DobotDllType)"

    def __init__(self, sdk_dir, port, speed, do_home):
        if struct.calcsize("P") * 8 != 32:
            print("WARNING: this Python is 64-bit; the 32-bit DobotDll.dll will "
                  "fail with 'not a valid Win32 application'. Use: py -3-32")
        sdk_dir = os.path.abspath(sdk_dir)
        if not os.path.exists(os.path.join(sdk_dir, "DobotDllType.py")):
            raise RuntimeError(f"DobotDllType.py not found in {sdk_dir}")
        sys.path.insert(0, sdk_dir)
        os.chdir(sdk_dir)               # load() opens ./DobotDll.dll
        import DobotDllType as dType
        self.d = dType
        self.api = dType.load()
        res = dType.ConnectDobot(self.api, port or "", 115200)[0]
        names = {0: "OK", 1: "not found", 2: "port occupied (close DobotStudio/"
                 "DobotLab/DobotLink)"}
        if res != 0:
            raise RuntimeError(f"ConnectDobot failed: {names.get(res, res)}")
        self.last_idx = None
        dType.SetQueuedCmdClear(self.api)
        dType.SetPTPCommonParams(self.api, speed, speed, isQueued=1)
        dType.SetQueuedCmdStartExec(self.api)
        if do_home:
            self.home()

    def home(self):
        d = self.d
        print("[bridge] homing -- keep the workspace clear")
        idx = d.SetHOMECmd(self.api, 0, isQueued=1)[0]
        t_end = time.perf_counter() + 60
        while idx > d.GetQueuedCmdCurrentIndex(self.api)[0]:
            if time.perf_counter() > t_end:
                raise RuntimeError("homing did not finish within 60 s")
            d.dSleep(100)
        print("[bridge] home done")

    def move(self, x, y, z, r):
        d = self.d
        self.last_idx = d.SetPTPCmd(self.api, d.PTPMode.PTPMOVLXYZMode,
                                    x, y, z, r, isQueued=1)[0]

    def grip(self, on):
        self.d.SetEndEffectorGripper(self.api, 1, 1 if on else 0, isQueued=1)

    def busy(self):
        if self.last_idx is None:
            return False
        return self.last_idx > self.d.GetQueuedCmdCurrentIndex(self.api)[0]

    def close(self):
        d = self.d
        try:
            d.SetQueuedCmdStopExec(self.api)
            d.SetQueuedCmdClear(self.api)
        finally:
            d.DisconnectDobot(self.api)


def serve(driver, port, silence):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    srv.settimeout(0.5)
    print(f"[bridge] {driver.name}; waiting for run_robot_control.py on 127.0.0.1:{port}")
    conn = None
    while conn is None:
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            continue
    print("[bridge] client connected")
    buf, target, grip = "", None, None
    sent_pos, sent_grip = None, None
    last_msg = time.perf_counter()
    while True:
        ready, _, _ = select.select([conn], [], [], 0.05)
        if ready:
            data = conn.recv(4096)
            if not data:
                print("[bridge] client closed the connection")
                return
            buf += data.decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("cmd") == "quit":
                    return
                try:
                    target = tuple(clamp(float(msg[k]), *LIMITS[k])
                                   for k in ("x", "y", "z", "r"))
                    grip = bool(msg.get("grip", False))
                    last_msg = time.perf_counter()
                except (KeyError, TypeError, ValueError):
                    continue
        if target is None or time.perf_counter() - last_msg > silence:
            continue                       # no fresh target: hold still
        if not driver.busy():
            far = sent_pos is None or max(
                abs(a - b) for a, b in zip(target, sent_pos)) >= MIN_STEP_MM
            if far:
                driver.move(*target)
                sent_pos = target
        if grip != sent_grip:
            driver.grip(grip)
            sent_grip = grip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--simulate", action="store_true",
                    help="no robot, no DLL: just print the commands")
    ap.add_argument("--sdk-dir", help="folder with DobotDllType.py + DLLs")
    ap.add_argument("--serial", default="", help="COM port ('' = first robot)")
    ap.add_argument("--speed", type=int, default=10, help="speed ratio, 1-100")
    ap.add_argument("--home", action="store_true",
                    help="run the homing routine at start (moves the arm!)")
    ap.add_argument("--port", type=int, default=9760, help="TCP port")
    ap.add_argument("--silence", type=float, default=1.5)
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    speed = int(clamp(args.speed, 1, 100))
    if args.simulate:
        driver = SimDriver()
    else:
        if not args.sdk_dir:
            print("--sdk-dir is required for the real robot (or use --simulate)")
            return 2
        driver = DllDriver(args.sdk_dir, args.serial, speed, args.home)
    try:
        serve(driver, args.port, args.silence)
    except KeyboardInterrupt:
        pass
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
