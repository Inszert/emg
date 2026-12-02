#!/usr/bin/env python
"""
robot_check.py -- step-by-step check of the REAL Dobot Magician, before any
gesture control. Run it with a 32-bit Python (it needs no packages):

    "C:\\Users\\danie\\AppData\\Local\\Programs\\Python\\Python313-32\\python.exe" ^
        robot_check.py --sdk-dir "C:\\Users\\danie\\OneDrive\\Po\u010d\u00edta\u010d\\example_files\\example_files"

Close DobotStudio / DobotLab / DobotLink first. Every stage that can MOVE the
arm asks you first. Nothing here moves faster than 10 % speed. Answer q at any
prompt to stop (the queue is cleared and the port released). A text report is
written to robot_check_report.txt next to this file - paste it to Claude.
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "robot_check_report.txt")
LINES = []
RESULTS = []


def say(*a):
    text = " ".join(str(x) for x in a)
    print(text, flush=True)
    LINES.append(text)


def ask(prompt):
    say(prompt)
    ans = input("   > ").strip().lower()
    LINES.append(f"   > {ans}")
    if ans == "q":
        raise KeyboardInterrupt
    return ans


def ok(name, good, detail=""):
    RESULTS.append((name, good, detail))
    say(f"   [{'PASS' if good else 'FAIL'}] {name} {detail}")
    return good


def call(fn, *args, timeout=8.0, what=""):
    """The Dobot wrapper retries forever when the robot does not answer; do not hang."""
    box = {}

    def run():
        try:
            box["v"] = fn(*args)
        except Exception as exc:                          # noqa: BLE001
            box["e"] = exc
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        say(f"   !! the robot did not answer within {timeout:g} s ({what or fn.__name__}).")
        say("      Check: USB cable, power switch, driver, and that DobotStudio/DobotLab/DobotLink are CLOSED.")
        raise TimeoutError(what or fn.__name__)
    if "e" in box:
        raise box["e"]
    return box["v"]


def wait_idx(d, api, idx, limit=40.0):
    t_end = time.time() + limit
    while idx > call(d.GetQueuedCmdCurrentIndex, api, what="queue index")[0]:
        if time.time() > t_end:
            return False
        d.dSleep(100)
    return True


def alarms(d, api):
    raw, n = call(d.GetAlarmsState, api, 100, what="alarms")
    return any(b != 0 for b in raw[:max(0, min(int(n), len(raw)))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk-dir", required=True,
                    help="folder with DobotDllType.py and DobotDll.dll")
    ap.add_argument("--port", default="", help="COM port, '' = first Dobot")
    ap.add_argument("--step", type=float, default=10.0, help="test move size, mm")
    a = ap.parse_args()
    api = d = None
    try:
        # ---------------------------------------------------------------- 0
        say("=== STAGE 0: environment (no robot needed) ===")
        bits = struct.calcsize("P") * 8
        ok("Python is 32-bit", bits == 32, f"({bits}-bit, {sys.version.split()[0]}, {sys.executable})")
        sdk = os.path.abspath(a.sdk_dir)
        need = ["DobotDllType.py", "DobotDll.dll", "Qt5Core.dll", "Qt5Network.dll",
                "Qt5SerialPort.dll", "msvcp120.dll", "msvcr120.dll"]
        missing = [f for f in need if not os.path.exists(os.path.join(sdk, f))]
        ok("SDK files present", not missing, f"(missing: {missing})" if missing else f"({sdk})")
        if bits != 32 or missing:
            say("Fix the FAILs above first.")
            return 1
        sys.path.insert(0, sdk)
        os.chdir(sdk)
        import DobotDllType as d
        api = d.load()
        ok("DobotDll.dll loads", True)
        try:
            sys.path.insert(0, HERE)
            import robot_config as rc
        except Exception as exc:
            rc = None
            say(f"   (robot_config.py not importable here: {exc})")

        # ---------------------------------------------------------------- 1
        say("\n=== STAGE 1: connect (NO movement) ===")
        say("Robot powered on, USB connected, DobotStudio/DobotLab/DobotLink closed.")
        ask("Press Enter to connect (q = quit).")
        found = call(d.SearchDobot, api, what="SearchDobot")
        say(f"   ports found: {found or 'none'}")
        res = call(d.ConnectDobot, api, a.port, 115200, timeout=15, what="ConnectDobot")
        names = {0: "OK", 1: "NOT FOUND", 2: "OCCUPIED (another program holds the port)"}
        if not ok("ConnectDobot", res[0] == 0, names.get(res[0], res[0])):
            return 1
        say(f"   firmware: {res[3]} {res[4]}")
        try:
            say(f"   name: {call(d.GetDeviceName, api, what='name')[0]!r}   "
                f"serial: {call(d.GetDeviceSN, api, what='serial')[0]!r}")
        except Exception as exc:
            say(f"   (device info unavailable: {exc})")
        call(d.SetQueuedCmdClear, api)
        call(d.SetQueuedCmdStartExec, api)
        call(d.SetPTPCommonParams, api, 10, 10, 1)
        pose = call(d.GetPose, api, what="GetPose")
        x, y, z, r = pose[:4]
        say(f"   pose now: x={x:.1f} y={y:.1f} z={z:.1f} r={r:.1f}   joints={[round(v, 1) for v in pose[4:]]}")
        ok("pose is readable", all(math.isfinite(v) for v in pose))
        al = alarms(d, api)
        ok("no alarms", not al, "(clear them in DobotStudio / power-cycle, then rerun)" if al else "")
        if al:
            if ask("Alarm present. Try to clear it? (y/n)") == "y":
                call(d.ClearAllAlarmsState, api)
                ok("no alarms after clearing", not alarms(d, api))

        # ---------------------------------------------------------------- 2
        say("\n=== STAGE 2: is the arm inside the robot_config.py limits? ===")
        base = math.degrees(math.atan2(y, x)); reach = math.hypot(x, y)
        say(f"   base {base:.1f} deg, reach {reach:.1f} mm, z {z:.1f} mm")
        if rc is not None:
            L = rc.LIMITS
            inside = (L["base_deg"][0] <= base <= L["base_deg"][1]
                      and L["reach_mm"][0] <= reach <= L["reach_mm"][1]
                      and L["z_mm"][0] <= z <= L["z_mm"][1])
            ok("start pose inside LIMITS", inside,
               "" if inside else f"(LIMITS base {L['base_deg']}, reach {L['reach_mm']}, z {L['z_mm']}: "
                                 "move the arm by hand / home it / widen LIMITS)")
            B = rc.BRIDGE_LIMITS
            ok("start pose inside BRIDGE_LIMITS",
               B["x"][0] <= x <= B["x"][1] and B["y"][0] <= y <= B["y"][1] and B["z"][0] <= z <= B["z"][1])

        # ---------------------------------------------------------------- 3
        say("\n=== STAGE 3: suction cup (the pump runs 2 s) ===")
        if ask("Test the suction pump now? (y/n/q)") == "y":
            call(d.SetEndEffectorSuctionCup, api, 1, 1, 1)
            time.sleep(2.0)
            call(d.SetEndEffectorSuctionCup, api, 1, 0, 1)
            time.sleep(0.5)
            ok("suction on/off (you heard / felt the pump)", ask("Did the pump run? (y/n)") == "y")

        # ---------------------------------------------------------------- 4
        say("\n=== STAGE 4: homing (the arm MOVES to its home position) ===")
        say("   After power-on the Magician should be homed once. Workspace clear? Hand near the power switch?")
        if ask("Run homing now? (y/n/q)") == "y":
            idx = call(d.SetHOMECmd, api, 0, 1)[0]
            done = wait_idx(d, api, idx, 90)
            ok("homing finished", done)
            pose = call(d.GetPose, api)
            x, y, z, r = pose[:4]
            say(f"   pose after homing: x={x:.1f} y={y:.1f} z={z:.1f} r={r:.1f}")
            ok("no alarms after homing", not alarms(d, api))

        # ---------------------------------------------------------------- 5
        say(f"\n=== STAGE 5: small test moves (+-{a.step:g} mm, 10 % speed) ===")
        say("   Clear the space around the arm and keep a hand near the power switch.")
        if ask("Run the test moves? (y/n/q)") == "y":
            pose = call(d.GetPose, api)
            x0, y0, z0, r0 = pose[:4]
            s = a.step
            tests = [("+X", (x0 + s, y0, z0)), ("-X back", (x0, y0, z0)),
                     ("+Y", (x0, y0 + s, z0)), ("-Y back", (x0, y0, z0)),
                     ("+Z", (x0, y0, z0 + s)), ("-Z back", (x0, y0, z0))]
            for name, (tx, ty, tz) in tests:
                idx = call(d.SetPTPCmd, api, d.PTPMode.PTPMOVLXYZMode, tx, ty, tz, r0, 1)[0]
                fin = wait_idx(d, api, idx, 30)
                time.sleep(0.3)
                p = call(d.GetPose, api)
                err = math.dist((p[0], p[1], p[2]), (tx, ty, tz))
                ok(f"move {name}", fin and err < 3.0 and not alarms(d, api),
                   f"(target {tx:.1f},{ty:.1f},{tz:.1f}  reached {p[0]:.1f},{p[1]:.1f},{p[2]:.1f}  error {err:.1f} mm)")
            ok("the arm moved the right way (you watched it)", ask("Did +X go forward, +Y to the left, +Z up? (y/n)") == "y")
        say("\nDone.")
        return 0
    except KeyboardInterrupt:
        say("\nStopped by you.")
        return 1
    except TimeoutError:
        return 2
    finally:
        try:
            if d is not None and api is not None:
                try:
                    d.SetQueuedCmdStopExec(api)
                    d.SetQueuedCmdClear(api)
                    d.SetEndEffectorSuctionCup(api, 0, 0, 0)
                except Exception:
                    pass
                d.DisconnectDobot(api)
        except Exception:
            pass
        say("\n=== SUMMARY ===")
        for name, good, detail in RESULTS:
            say(f"  {'PASS' if good else 'FAIL'}  {name} {detail}")
        try:
            with open(REPORT, "w", encoding="utf-8") as fh:
                fh.write("\n".join(LINES) + "\n")
            print(f"\nReport written to {REPORT}")
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
