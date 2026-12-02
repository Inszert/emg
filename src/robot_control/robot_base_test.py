"""robot_base_test.py -- turn the base to +-90/120/135 deg at reach 230, z 40 (MOVJ, 20 %),
stop at the first alarm. Writes robot_base_test.json."""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--sdk-dir", required=True); ap.add_argument("--port", default="")
a = ap.parse_args(); sdk = os.path.abspath(a.sdk_dir); sys.path.insert(0, sdk); os.chdir(sdk)
import DobotDllType as d
api = d.load()
assert d.ConnectDobot(api, a.port, 115200)[0] == 0, "connect failed"
out = []
def alarm():
    raw, n = d.GetAlarmsState(api, 100)
    return [i for i, b in enumerate(raw[:min(int(n), len(raw))]) if b]
def go(x, y, z):
    idx = d.SetPTPCmd(api, d.PTPMode.PTPMOVJXYZMode, x, y, z, 0.0, 1)[0]
    t = time.time() + 40
    while idx > d.GetQueuedCmdCurrentIndex(api)[0] and time.time() < t:
        d.dSleep(100)
    time.sleep(0.5)
    return d.GetPose(api)
try:
    d.SetQueuedCmdClear(api); d.SetQueuedCmdStartExec(api); d.SetPTPCommonParams(api, 20, 20, 1)
    d.ClearAllAlarmsState(api)
    go(230.0, 0.0, 40.0)
    stop = False
    for sign in (1, -1):
        for base in (90, 120, 135):
            if stop: break
            b = sign * base; t = math.radians(b)
            tx, ty = 230 * math.cos(t), 230 * math.sin(t)
            p = go(tx, ty, 40.0); err = math.dist(p[:3], (tx, ty, 40.0)); al = alarm()
            out.append({"base": b, "pose": [round(v, 1) for v in p[:3]], "J1": round(p[4], 1), "err": round(err, 1), "alarms": al})
            print(out[-1], flush=True)
            if err > 2 or al:
                stop = True
                d.SetQueuedCmdStopExec(api); d.SetQueuedCmdClear(api); d.ClearAllAlarmsState(api); d.SetQueuedCmdStartExec(api)
        go(230.0, 0.0, 40.0); stop = False
finally:
    d.SetQueuedCmdStopExec(api); d.SetQueuedCmdClear(api); d.DisconnectDobot(api)
    json.dump(out, open(os.path.join(HERE, "robot_base_test.json"), "w"), indent=1)
