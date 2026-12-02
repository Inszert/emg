"""robot_record_limits.py -- READ-ONLY. Move the arm BY HAND (hold the unlock button on
the arm) to every extreme position while this runs; it records the pose and joint
angles and keeps the min / max of each. Nothing is ever sent to the robot except
"read pose", so it cannot move. Writes robot_limits_recorded.json.

  python robot_record_limits.py --sdk-dir <dir> --port COM21 --seconds 150
"""
import argparse, json, math, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk-dir", required=True)
    ap.add_argument("--port", default="")
    ap.add_argument("--seconds", type=float, default=150.0)
    a = ap.parse_args()
    sdk = os.path.abspath(a.sdk_dir)
    sys.path.insert(0, sdk)
    os.chdir(sdk)
    import DobotDllType as d
    api = d.load()
    if d.ConnectDobot(api, a.port, 115200)[0] != 0:
        print("connect failed (is the app closed?)")
        return 1
    names = ["x", "y", "z", "r", "j1", "j2", "j3", "j4", "reach", "base"]
    lo = {n: (1e9, None) for n in names}
    hi = {n: (-1e9, None) for n in names}
    samples = []
    t_end = time.time() + a.seconds
    print(f"Recording {a.seconds:.0f} s. Hold the unlock button and move the arm to every "
          "extreme: highest, lowest, furthest out, closest in, full left, full right ...",
          flush=True)
    try:
        while time.time() < t_end:
            p = d.GetPose(api)
            x, y, z, r, j1, j2, j3, j4 = [float(v) for v in p[:8]]
            vals = dict(x=x, y=y, z=z, r=r, j1=j1, j2=j2, j3=j3, j4=j4,
                        reach=math.hypot(x, y), base=math.degrees(math.atan2(y, x)))
            for n, v in vals.items():
                if v < lo[n][0]:
                    lo[n] = (v, [round(vals[k], 1) for k in ("x", "y", "z", "j1", "j2", "j3")])
                if v > hi[n][0]:
                    hi[n] = (v, [round(vals[k], 1) for k in ("x", "y", "z", "j1", "j2", "j3")])
            samples.append([round(vals[k], 2) for k in ("x", "y", "z", "j1", "j2", "j3")])
            print(f"\r{t_end - time.time():5.0f}s  x{x:6.1f} y{y:6.1f} z{z:6.1f}  "
                  f"J1 {j1:6.1f} J2 {j2:5.1f} J3 {j3:6.1f}", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        d.DisconnectDobot(api)
        out = {"min": {n: lo[n] for n in names}, "max": {n: hi[n] for n in names},
               "n": len(samples), "samples": samples[::3]}
        with open(os.path.join(HERE, "robot_limits_recorded.json"), "w") as fh:
            json.dump(out, fh)
        print("\nsaved robot_limits_recorded.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
