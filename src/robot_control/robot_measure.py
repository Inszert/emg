"""robot_measure.py -- move the real Dobot to a few safe points and record
pose (x,y,z,r) next to the joint angles, to calibrate the drawn arm (arm.py).
Run with the 32-bit Python:  python robot_measure.py --sdk-dir <dir> --port COM21
10 % speed, linear moves, points inside robot_config.LIMITS. Writes robot_measure.json.
"""
import argparse, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
POINTS = [(200, 0, 0), (200, 0, 60), (230, 0, 60), (230, 0, 0), (260, 0, 0), (260, 0, 80),
          (230, 0, 80), (230, 0, -10), (200, 0, -10), (230, 100, 40), (230, 0, 40),
          (230, -100, 40), (230, 0, 40), (200, 0, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk-dir", required=True)
    ap.add_argument("--port", default="")
    a = ap.parse_args()
    sdk = os.path.abspath(a.sdk_dir)
    sys.path.insert(0, sdk)
    os.chdir(sdk)
    import DobotDllType as d
    api = d.load()
    res = d.ConnectDobot(api, a.port, 115200)
    if res[0] != 0:
        print("connect failed", res)
        return 1
    out = []
    try:
        d.SetQueuedCmdClear(api)
        d.SetQueuedCmdStartExec(api)
        d.SetPTPCommonParams(api, 10, 10, 1)
        p0 = d.GetPose(api)
        print("start", [round(v, 1) for v in p0])
        r0 = p0[3]
        out.append({"name": "start", "pose": list(p0[:4]), "joints": list(p0[4:])})
        for (x, y, z) in POINTS:
            idx = d.SetPTPCmd(api, d.PTPMode.PTPMOVLXYZMode, x, y, z, r0, 1)[0]
            t_end = time.time() + 60
            while idx > d.GetQueuedCmdCurrentIndex(api)[0] and time.time() < t_end:
                d.dSleep(100)
            time.sleep(0.5)
            p = d.GetPose(api)
            out.append({"name": f"{x},{y},{z}", "pose": list(p[:4]), "joints": list(p[4:])})
            print(f"target {x},{y},{z} -> pose {[round(v, 1) for v in p[:4]]} joints {[round(v, 1) for v in p[4:]]}", flush=True)
    finally:
        try:
            d.SetQueuedCmdStopExec(api)
            d.SetQueuedCmdClear(api)
        except Exception:
            pass
        d.DisconnectDobot(api)
        with open(os.path.join(HERE, "robot_measure.json"), "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
