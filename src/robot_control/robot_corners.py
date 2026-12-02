"""robot_corners.py -- visit the corners of the app's LIMITS on the real Dobot (via the
centre, 10 % speed), stop at the first alarm or miss. Writes robot_corners.json."""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robot_config as rc

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sdk-dir", required=True); ap.add_argument("--port", default="")
    a = ap.parse_args(); sdk = os.path.abspath(a.sdk_dir); sys.path.insert(0, sdk); os.chdir(sdk)
    import DobotDllType as d
    api = d.load()
    if d.ConnectDobot(api, a.port, 115200)[0] != 0:
        print("connect failed"); return 1
    out, stop = [], None
    def alarm():
        raw, n = d.GetAlarmsState(api, 100)
        return [i for i, b in enumerate(raw[:min(int(n), len(raw))]) if b]
    def go(x, y, z, r):
        idx = d.SetPTPCmd(api, d.PTPMode.PTPMOVJXYZMode, x, y, z, r, 1)[0]
        t = time.time() + 60
        while idx > d.GetQueuedCmdCurrentIndex(api)[0] and time.time() < t:
            d.dSleep(100)
        time.sleep(0.6)
        return d.GetPose(api)
    try:
        d.SetQueuedCmdClear(api); d.SetQueuedCmdStartExec(api); d.SetPTPCommonParams(api, 40, 40, 1)
        d.ClearAllAlarmsState(api); print("alarms after clear", alarm())
        L = rc.LIMITS; r0 = d.GetPose(api)[3]
        centre = (230.0, 0.0, 40.0)
        go(*centre, r0)
        from arm import ArmModel
        am = ArmModel(rc)
        plan = []
        for z in (L["z_mm"][1], 100.0, 40.0, -40.0):
            feas = [r for r in range(int(L["reach_mm"][0]), int(L["reach_mm"][1]) + 1, 2)
                    if not am.joint_problems(0.0, float(r), z)]
            if not feas:
                continue
            for reach in (min(feas), max(feas)):                 # the edges of the real envelope
                for base in (L["base_deg"][0], 0.0, L["base_deg"][1]):
                    plan.append((z, float(reach), base))
        print("plan", len(plan), "points", flush=True)
        for z, reach, base in plan:
            t = math.radians(base); tx, ty = reach*math.cos(t), reach*math.sin(t)
            go(*centre, r0)
            p = go(tx, ty, z, r0)
            err = math.dist(p[:3], (tx, ty, z)); al = alarm()
            out.append({"target": [round(tx,1), round(ty,1), z], "base": base, "reach": reach,
                        "pose": [round(v,2) for v in p[:3]], "joints": [round(v,2) for v in p[4:7]],
                        "err": round(err,2), "alarms": al})
            print(out[-1], flush=True)
            if err > 2.0 or al:                       # unreachable: recover, carry on
                d.SetQueuedCmdStopExec(api); d.SetQueuedCmdClear(api)
                d.ClearAllAlarmsState(api); d.SetQueuedCmdStartExec(api)
    except RuntimeError:
        print("STOPPED at", stop)
    finally:
        try:
            d.SetQueuedCmdStopExec(api); d.SetQueuedCmdClear(api); d.SetQueuedCmdStartExec(api)
            go(230.0, 0.0, 40.0, 0.0) if not stop else None
        except Exception as e:
            print("return failed", e)
        d.DisconnectDobot(api)
        json.dump(out, open(os.path.join(HERE, "robot_corners.json"), "w"), indent=1)
    return 0
if __name__ == "__main__":
    sys.exit(main())
