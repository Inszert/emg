#!/usr/bin/env python
"""
bridge32.py -- the small robot-side process for the REAL Dobot Magician.

WHY A SEPARATE PROGRAM
  Dobot's DobotDll.dll is 32-bit, so it needs a 32-bit Python. The classifier
  side (Myo, scikit-learn / PyTorch, Qt) runs in 64-bit Python. So:

      run_robot_control.py (64-bit)  --localhost TCP-->  this file (32-bit)
                                                              |
                                                   DobotDllType -> robot

  Only the standard library is used here, so any 32-bit Python 3 works.

PROTOCOL (JSON lines, newline separated)
  to the robot   {"x": 250, "y": 0, "z": 60, "r": 0, "grip": false}   target pose
                 {"cmd": "home"}            run the homing routine (the arm moves!)
                 {"cmd": "clear_alarms"}
                 {"cmd": "stop"}            abort the queue now, hold still
                 {"cmd": "quit"}
  from the robot {"status": {"pose": [x,y,z,r], "alarm": false, "busy": false,
                             "homed": true, "effector": "suction", "grip": false}}
                 about 4 times per second; the 64-bit side shows it.

RUN BY HAND (32-bit Python, DobotStudio / DobotLab / DobotLink CLOSED):
      python bridge32.py --sdk-dir "C:\\...\\example_files\\example_files"
  Test without any robot or DLL (works with any Python):
      python bridge32.py --simulate

SAFETY (conservative on purpose)
  * every target is clamped into --limits before it is sent;
  * speed ratio defaults to 10 % (--speed);
  * if no message arrives for --silence seconds no further moves are sent;
  * an alarm stops all moves until cleared;
  * the arm is NOT homed unless asked (--home or {"cmd": "home"});
  * on exit the queue is stopped and cleared, the end effector is switched
    off and the port is released.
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

DEFAULT_LIMITS = {"x": (150.0, 300.0), "y": (-150.0, 150.0),
                  "z": (20.0, 130.0), "r": (-90.0, 90.0)}
MIN_STEP_MM = 2.0          # do not re-send a target closer than this


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class SimDriver:
    """No robot: prints what would be sent. For testing the plumbing."""
    name = "SIMULATE (no robot, no DLL)"
    effector = "suction"

    def __init__(self, *_a, **_k):
        self._busy_until = 0.0
        self.pose = [230.0, 0.0, 60.0, 0.0]
        self.on = False
        self.homed = False

    def home(self):
        print("[bridge] HOME")
        self.homed = True

    def home_start(self):
        print("[bridge] HOME (simulated, 3 s)")
        self._home_until = time.perf_counter() + 3.0
        self._home_from = list(self.pose)

    def homing(self):
        u = getattr(self, "_home_until", 0.0)
        if time.perf_counter() < u:
            k = 1.0 - (u - time.perf_counter()) / 3.0
            a, b = self._home_from, [200.0, 0.0, 0.0, 0.0]
            self.pose = [p + (q - p) * k for p, q in zip(a, b)]
            return True
        if u:
            self._home_until = 0.0
            self.pose, self.homed = [200.0, 0.0, 0.0, 0.0], True
        return False

    def get_joints(self):
        return [0.0, 0.0, 0.0, 0.0]

    def set_speed(self, percent):
        print(f"[bridge] speed {percent} %")

    def move(self, x, y, z, r, mode="j"):
        print(f"[bridge] MOVE x={x:6.1f} y={y:6.1f} z={z:6.1f} r={r:5.1f}")
        self.pose = [x, y, z, r]
        self._busy_until = time.perf_counter() + 0.3

    def grip(self, on):
        self.on = bool(on)
        print(f"[bridge] {self.effector.upper()} {'ON' if on else 'OFF'}")

    def busy(self):
        return time.perf_counter() < self._busy_until

    def get_pose(self):
        return list(self.pose)

    def alarm(self):
        return False

    def clear_alarms(self):
        print("[bridge] alarms cleared")

    def stop(self):
        self._home_until = 0.0
        print("[bridge] STOP")

    def close(self):
        print("[bridge] closed")


class DllDriver:
    """The real arm through Dobot's DobotDllType (queue pattern from the guide)."""
    name = "REAL ROBOT (DobotDllType)"

    def __init__(self, sdk_dir, port, speed, do_home, effector):
        if struct.calcsize("P") * 8 != 32:
            print("WARNING: this Python is 64-bit; the 32-bit DobotDll.dll will "
                  "fail with 'not a valid Win32 application'. Use a 32-bit Python.")
        sdk_dir = os.path.abspath(sdk_dir)
        if not os.path.exists(os.path.join(sdk_dir, "DobotDllType.py")):
            raise RuntimeError(f"DobotDllType.py not found in {sdk_dir}")
        sys.path.insert(0, sdk_dir)
        os.chdir(sdk_dir)               # load() opens ./DobotDll.dll
        import DobotDllType as dType
        self.d = dType
        self.effector = effector
        self.api = dType.load()
        names = {0: "OK", 1: "not found (cable / power / driver?)",
                 2: "port occupied (close DobotStudio / DobotLab / DobotLink)"}
        # The COM number changes with the USB socket / driver, so never rely on one: try the
        # configured port first (if any), then the SDK's own "first robot" search (""), then
        # every COM port SearchDobot reports.
        cands = [port] if port else []
        cands.append("")
        try:
            import re
            for s in dType.SearchDobot(self.api, 1000) or []:
                m = re.search(r"COM\d+", str(s), re.I)
                if m:
                    cands.append(m.group(0).upper())
        except Exception as exc:
            print(f"[bridge] port search failed: {exc}")
        seen, results = set(), []
        for c in cands:
            if c in seen:
                continue
            seen.add(c)
            res = dType.ConnectDobot(self.api, c, 115200)[0]
            if res == 0:
                print(f"[bridge] connected to the Dobot on {c or 'the first port found'}")
                break
            results.append(f"{c or 'auto'}: {names.get(res, res)}")
        else:
            raise RuntimeError("ConnectDobot failed - " + "; ".join(results))
        self.last_idx = None
        self.on = False
        self.homed = False
        dType.SetQueuedCmdClear(self.api)
        dType.SetPTPCommonParams(self.api, speed, speed, isQueued=1)
        dType.SetQueuedCmdStartExec(self.api)
        if effector == "suction":
            dType.SetEndEffectorSuctionCup(self.api, 1, 0, isQueued=1)   # enabled, pump off
        if do_home:
            self.home()

    def home(self):
        d = self.d
        print("[bridge] homing -- keep the workspace clear")
        idx = d.SetHOMECmd(self.api, 0, isQueued=1)[0]
        t_end = time.perf_counter() + 90
        while idx > d.GetQueuedCmdCurrentIndex(self.api)[0]:
            if time.perf_counter() > t_end:
                raise RuntimeError("homing did not finish within 90 s")
            d.dSleep(100)
        self.homed = True
        print("[bridge] home done")

    def home_start(self):
        """Queue the homing and return at once; homing() says when it is over."""
        d = self.d
        print("[bridge] homing -- keep the workspace clear")
        self._home_idx = d.SetHOMECmd(self.api, 0, isQueued=1)[0]
        self._home_deadline = time.perf_counter() + 90

    def homing(self):
        idx = getattr(self, "_home_idx", None)
        if idx is None:
            return False
        if idx > self.d.GetQueuedCmdCurrentIndex(self.api)[0]                 and time.perf_counter() < self._home_deadline:
            return True
        self._home_idx = None
        self.homed = True
        print("[bridge] home done")
        return False

    def get_joints(self):
        p = self.d.GetPose(self.api)
        return [float(v) for v in p[4:8]]

    def set_speed(self, percent):
        percent = int(clamp(percent, 1, 100))
        self.d.SetPTPCommonParams(self.api, percent, percent, isQueued=1)
        print(f"[bridge] speed {percent} %")

    def move(self, x, y, z, r, mode="j"):
        d = self.d
        # MOVJ (joint-space) on purpose: the allowed joint region is convex in joint space,
        # so a joint move between two allowed poses can never leave it - a straight line
        # (MOVL) can, and alarmed when it cut through a forbidden corner (2026-12-02).
        ptp = d.PTPMode.PTPMOVLXYZMode if mode == "l" else d.PTPMode.PTPMOVJXYZMode
        self.last_idx = d.SetPTPCmd(self.api, ptp, x, y, z, r, isQueued=1)[0]

    def grip(self, on):
        d = self.d
        self.on = bool(on)
        if self.effector == "suction":
            self.last_idx = d.SetEndEffectorSuctionCup(
                self.api, 1, 1 if on else 0, isQueued=1)[0]
        elif self.effector == "gripper":
            self.last_idx = d.SetEndEffectorGripper(
                self.api, 1, 1 if on else 0, isQueued=1)[0]
        print(f"[bridge] {self.effector.upper()} {'ON' if on else 'OFF'}")

    def busy(self):
        if self.last_idx is None:
            return False
        return self.last_idx > self.d.GetQueuedCmdCurrentIndex(self.api)[0]

    def get_pose(self):
        p = self.d.GetPose(self.api)
        return [float(p[0]), float(p[1]), float(p[2]), float(p[3])]

    def alarm(self):
        raw, n = self.d.GetAlarmsState(self.api, 100)
        return any(b != 0 for b in raw[:max(0, min(int(n), len(raw)))])

    def clear_alarms(self):
        self.d.ClearAllAlarmsState(self.api)
        print("[bridge] alarms cleared")

    def stop(self):
        d = self.d
        d.SetQueuedCmdForceStopExec(self.api)
        d.SetQueuedCmdClear(self.api)
        d.SetQueuedCmdStartExec(self.api)
        self.last_idx = None
        self._home_idx = None            # a STOP also ends a homing in progress
        print("[bridge] STOP (queue cleared)")

    def close(self):
        d = self.d
        try:
            d.SetQueuedCmdStopExec(self.api)
            d.SetQueuedCmdClear(self.api)
            if self.effector == "suction":
                d.SetEndEffectorSuctionCup(self.api, 0, 0, isQueued=0)
        finally:
            d.DisconnectDobot(self.api)
            print("[bridge] disconnected")


def status_line(driver, alarm, homing=False):
    try:
        pose = driver.get_pose()
    except Exception:
        pose = None
    try:
        joints = driver.get_joints()
    except Exception:
        joints = None
    return json.dumps({"status": {
        "pose": pose, "alarm": bool(alarm), "busy": bool(driver.busy()),
        "homing": bool(homing), "joints": joints,
        "homed": bool(getattr(driver, "homed", False)),
        "effector": driver.effector, "grip": bool(getattr(driver, "on", False))}}) + "\n"


def serve(driver, port, silence, limits):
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
    print("[bridge] client connected; limits " +
          ", ".join(f"{k} {v[0]:g}..{v[1]:g}" for k, v in limits.items()))
    buf, target, grip, tmode = "", None, None, "j"
    sent_pos, sent_grip = None, None
    last_msg = time.perf_counter()
    last_status, alarm = 0.0, False
    last_alarm_check = 0.0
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
                cmd = msg.get("cmd")
                if cmd == "quit":
                    return
                if cmd == "home":
                    try:
                        driver.home_start()           # does not block: status keeps flowing
                    except Exception as exc:
                        print(f"[bridge] HOME FAILED: {exc}")
                    target, sent_pos = None, None     # never resume an old target after homing
                    continue
                if cmd == "speed":
                    try:
                        driver.set_speed(int(msg.get("percent", 10)))
                    except Exception as exc:
                        print(f"[bridge] speed failed: {exc}")
                    continue
                if cmd == "limits":
                    for k, v in (msg.get("limits") or {}).items():
                        if k in limits:
                            limits[k] = (float(v[0]), float(v[1]))
                    print("[bridge] limits " + ", ".join(
                        f"{k} {v[0]:g}..{v[1]:g}" for k, v in limits.items()))
                    continue
                if cmd == "clear_alarms":
                    driver.clear_alarms(); alarm = False
                    continue
                if cmd == "stop":
                    driver.stop(); target = None; sent_pos = None
                    continue
                try:
                    target = tuple(clamp(float(msg[k]), *limits[k])
                                   for k in ("x", "y", "z", "r"))
                    grip = bool(msg.get("grip", False))
                    tmode = "l" if msg.get("mode") == "l" else "j"
                    last_msg = time.perf_counter()
                except (KeyError, TypeError, ValueError):
                    continue
        now = time.perf_counter()
        if now - last_alarm_check > 0.5:
            last_alarm_check = now
            try:
                was = alarm
                alarm = driver.alarm()
                if alarm and not was:
                    print("[bridge] ALARM from the robot: moves stopped. Fix the cause, "
                          "then clear alarms.")
            except Exception:
                pass
        try:
            homing = bool(driver.homing())
        except Exception:
            homing = False
        if now - last_status > 0.1:
            last_status = now
            try:
                conn.sendall(status_line(driver, alarm, homing).encode())
            except OSError:
                print("[bridge] client closed the connection")
                return
        if alarm or homing or target is None or now - last_msg > silence:
            continue                       # nothing to do: hold still (and never during homing)
        if not driver.busy():
            far = sent_pos is None or max(
                abs(a - b) for a, b in zip(target, sent_pos)) >= MIN_STEP_MM
            if far:
                driver.move(*target, mode=tmode)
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
    ap.add_argument("--effector", choices=["suction", "gripper", "none"],
                    default="suction")
    ap.add_argument("--limits-json", help='{"x":[150,300],"y":[-150,150],"z":[20,130],"r":[-90,90]}')
    ap.add_argument("--port", type=int, default=9760, help="TCP port")
    ap.add_argument("--silence", type=float, default=1.5)
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    limits = dict(DEFAULT_LIMITS)
    if args.limits_json:
        for k, v in json.loads(args.limits_json).items():
            limits[k] = (float(v[0]), float(v[1]))
    speed = int(clamp(args.speed, 1, 100))
    try:
        if args.simulate:
            driver = SimDriver()
            driver.effector = args.effector
        else:
            if not args.sdk_dir:
                print("--sdk-dir is required for the real robot (or use --simulate)")
                return 2
            driver = DllDriver(args.sdk_dir, args.serial, speed, args.home,
                               args.effector)
    except Exception as exc:
        print(f"[bridge] START FAILED: {exc}")
        return 1
    try:
        serve(driver, args.port, args.silence, limits)
    except KeyboardInterrupt:
        pass
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
