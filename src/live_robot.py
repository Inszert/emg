#!/usr/bin/env python
"""
live_robot.py -- Myo armband -> the DEPLOYED neural net -> a moving robot arm.

No training, no GUI of the recorder. It reuses the project's own pieces:

    MyoAcquisition   (emg_app/acquisition.py)  reads the armband
    NeuralEngine     (emg_app/neural.py)       runs models/gesture_nn.pt in the
                                               torch worker, with the SAME
                                               resampling / calibration the
                                               recorder uses
    latest_model_window                        the newest window of signal

Run from this folder (src/), with the recorder CLOSED (it holds the COM port):

    python live_robot.py                      # Myo -> NN -> simulated arm
    python live_robot.py --source fake        # no Myo, no NN: cycles gestures
    python live_robot.py --backend print      # no window, just prints actions
    python live_robot.py --person Dano        # whose calibration.json to use

The picture is a SIMPLE approximate stick-figure of a Dobot Magician (link
lengths are rounded catalogue values). It is NOT DobotLab's own simulator.

THE GESTURE -> MOTION TABLE is GESTURE_ACTIONS below. It is only a starting
point; edit it freely. The net knows exactly these six labels:
FIST, OPEN, REST, THUMB_UP, WAVE_LEFT, WAVE_RIGHT.

SAFETY RULES (they matter more once a real arm replaces the picture):
  * a prediction below --min-conf is treated as REST;
  * a gesture must repeat --stable times in a row before it counts;
  * no fresh prediction for --timeout seconds -> REST (arm holds still).
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)          # the project resolves models/ and datasets/ from here

# ----------------------------------------------------------------------------
#  GESTURE -> MOTION.  Speeds are per SECOND while the gesture is held.
#  "toggle_grip" fires once, when the gesture starts.
# ----------------------------------------------------------------------------
GESTURE_ACTIONS = {
    "REST":       {},                                   # hold still
    "WAVE_LEFT":  {"base_deg": +40.0},                  # turn left
    "WAVE_RIGHT": {"base_deg": -40.0},                  # turn right
    "THUMB_UP":   {"z_mm": +70.0},                      # arm up
    "FIST":       {"z_mm": -70.0},                      # arm down
    "OPEN":       {"toggle_grip": True},                # gripper open/close
}

# --- approximate Dobot Magician geometry (mm) --------------------------------
BASE_H, L_REAR, L_FORE = 138.0, 135.0, 147.0
R_MIN, R_MAX = 150.0, 300.0
Z_MIN, Z_MAX = -40.0, 190.0
BASE_LIMIT = 95.0


class ArmState:
    """Cylindrical target of the gripper: base angle, reach, height, gripper."""

    def __init__(self):
        self.base = 0.0        # degrees, + = left
        self.r = 220.0
        self.z = 60.0
        self.grip_closed = False

    def step(self, action: dict, dt: float):
        self.base = _clamp(self.base + action.get("base_deg", 0.0) * dt,
                           -BASE_LIMIT, BASE_LIMIT)
        self.z = _clamp(self.z + action.get("z_mm", 0.0) * dt, Z_MIN, Z_MAX)
        self.r = _clamp(self.r + action.get("r_mm", 0.0) * dt, R_MIN, R_MAX)

    def points(self):
        """Joint positions (x, y, z) of base, shoulder, elbow, wrist."""
        dz = self.z - BASE_H
        d = math.hypot(self.r, dz)
        d = _clamp(d, abs(L_REAR - L_FORE) + 1.0, L_REAR + L_FORE - 1.0)
        # two-link IK in the (r, z) plane, elbow up
        ang_t = math.atan2(dz, self.r)
        cos_a = _clamp((L_REAR ** 2 + d ** 2 - L_FORE ** 2) / (2 * L_REAR * d),
                       -1.0, 1.0)
        a = ang_t + math.acos(cos_a)
        er, ez = L_REAR * math.cos(a), BASE_H + L_REAR * math.sin(a)
        wr = d * math.cos(ang_t)
        wz = BASE_H + d * math.sin(ang_t)
        th = math.radians(self.base)
        c, s = math.cos(th), math.sin(th)
        return [(0, 0, 0), (0, 0, BASE_H),
                (er * c, er * s, ez), (wr * c, wr * s, wz)]


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ----------------------------------------------------------------------------
#  Gesture gate: confidence + stability + timeout
# ----------------------------------------------------------------------------
class GestureGate:
    def __init__(self, min_conf, stable, timeout):
        self.min_conf, self.stable, self.timeout = min_conf, stable, timeout
        self.accepted = "REST"
        self._cand, self._count = None, 0
        self._last_update = time.perf_counter()

    def feed(self, label: str, confidence: float):
        self._last_update = time.perf_counter()
        if confidence < self.min_conf:
            label = "REST"
        if label == self._cand:
            self._count += 1
        else:
            self._cand, self._count = label, 1
        if self._count >= self.stable:
            self.accepted = label

    def current(self) -> str:
        if time.perf_counter() - self._last_update > self.timeout:
            return "REST"                      # no fresh answer: hold still
        return self.accepted


# ----------------------------------------------------------------------------
#  Prediction sources
# ----------------------------------------------------------------------------
class FakeSource:
    """Cycles through the gestures; for testing the arm without Myo or NN."""
    sequence = ["REST", "WAVE_LEFT", "WAVE_RIGHT", "THUMB_UP", "FIST",
                "OPEN", "REST"]
    period = 2.0

    def __init__(self):
        self.t0 = time.perf_counter()
        self.info = "fake source (no Myo, no neural net)"

    def start(self):
        return True

    def poll(self):
        k = int((time.perf_counter() - self.t0) / self.period)
        return [(self.sequence[k % len(self.sequence)], 0.95)]

    def stop(self):
        pass


class MyoNNSource:
    """The real thing: Myo thread + the project's NeuralEngine."""

    def __init__(self, port, person):
        from emg_app import config as cfg
        from emg_app.acquisition import MyoAcquisition
        from emg_app.neural import NeuralEngine
        from emg_app.prediction import latest_model_window
        self._cfg = cfg
        self._window = latest_model_window
        if person:
            cfg.PERSON_ID = person
        self.acq = MyoAcquisition(
            port=port, on_state=self._on_state,
            on_log=lambda text: print("  [myo]", text))
        self.engine = NeuralEngine()
        self._next = 0.0
        self.info = ""

    @staticmethod
    def _on_state(state, message):
        print(f"  [myo] {state} {message}".rstrip())

    def start(self) -> bool:
        cfg = self._cfg
        print(f"Wearer: {cfg.PERSON_ID}   net: {self.engine.model_path}")
        if not self.engine.start():
            print("NEURAL NET NOT STARTED:", self.engine.status)
            return False
        self.acq.start()
        t_end = time.perf_counter() + cfg.NN_START_TIMEOUT_S
        while not self.engine.ready:
            self.engine.poll()
            if self.engine.state in ("error", "stopped"):
                print("NEURAL NET FAILED:", self.engine.status)
                return False
            if time.perf_counter() > t_end:
                print("NEURAL NET TIMEOUT:", self.engine.status)
                return False
            time.sleep(0.1)
        e = self.engine
        self.info = (f"net ready: labels={e.labels} window={e.window_s:.2f}s "
                     f"calibration={e.calibration_note or e.calibration_mode} "
                     f"device={e.device_badge()[0] if e.device_badge() else '?'}")
        return True

    def poll(self):
        cfg = self._cfg
        now = time.perf_counter()
        if self.acq.connected and now >= self._next:
            self._next = now + cfg.NN_INTERVAL_MS / 1000.0
            emg, t = self._window(self.acq, self.engine.window_s)
            self.engine.submit(emg, t)
        out = []
        for p in self.engine.poll():
            if getattr(p, "answered", True):
                out.append((p.label, float(p.confidence)))
        if self.engine.state == "error":
            raise RuntimeError("neural net worker failed: " + self.engine.status)
        return out

    def stop(self):
        try:
            self.engine.stop()
        finally:
            self.acq.stop()


# ----------------------------------------------------------------------------
#  Backends (what "moving" means)
# ----------------------------------------------------------------------------
class PrintBackend:
    def __init__(self):
        self.last = None

    def update(self, state: ArmState, gesture: str, conf_text: str):
        if gesture != self.last:
            print(f"gesture -> {gesture:<10}  base={state.base:6.1f} deg "
                  f"z={state.z:6.1f} mm grip={'closed' if state.grip_closed else 'open'}")
            self.last = gesture
        return True

    def close(self):
        pass


class SimBackend:
    """Matplotlib 3-D stick figure. update() returns False when closed.

    The artists are created ONCE and only their data is moved afterwards;
    redrawing at most ~20 times a second keeps the window responsive (a
    window that is redrawn from scratch in a tight loop stays white).
    """
    FRAME_S = 0.05

    def __init__(self):
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.ion()
        self.fig = plt.figure("Magician (approximate) -- live gestures",
                              figsize=(7, 6))
        ax = self.ax = self.fig.add_subplot(111, projection="3d")
        ax.set_xlim(-320, 320)
        ax.set_ylim(-320, 320)
        ax.set_zlim(0, 320)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        self.arm, = ax.plot([0, 0], [0, 0], [0, 0], "-o", color="#1f6feb",
                            lw=4, ms=7)
        self.tip, = ax.plot([0], [0], [0], "o", ms=14, color="#2da44e")
        self.ray, = ax.plot([0, 0], [0, 0], [0, 0], ":", color="gray")
        self.title = ax.set_title("starting...")
        self._open = True
        self._last = 0.0
        self.fig.canvas.mpl_connect("close_event", self._on_close)
        plt.show(block=False)
        self.fig.canvas.draw()
        plt.pause(0.1)

    def _on_close(self, _evt):
        self._open = False

    def update(self, state: ArmState, gesture: str, conf_text: str):
        if not self._open:
            return False
        now = time.perf_counter()
        if now - self._last < self.FRAME_S:
            time.sleep(0.005)               # do not spin; let the GUI breathe
            return True
        self._last = now
        pts = state.points()
        xs, ys, zs = zip(*pts)
        self.arm.set_data_3d(xs, ys, zs)
        self.tip.set_data_3d([xs[-1]], [ys[-1]], [zs[-1]])
        self.tip.set_color("#d1242f" if state.grip_closed else "#2da44e")
        th = math.radians(state.base)
        self.ray.set_data_3d([0, 320 * math.cos(th)], [0, 320 * math.sin(th)],
                             [0, 0])
        self.title.set_text(
            f"gesture: {gesture}  {conf_text}\n"
            f"base {state.base:.0f} deg   height {state.z:.0f} mm   "
            f"gripper {'CLOSED' if state.grip_closed else 'open'}")
        try:
            self.fig.canvas.draw_idle()
            self.plt.pause(0.02)
        except Exception:
            self._open = False
        return self._open

    def close(self):
        try:
            self.plt.close(self.fig)
        except Exception:
            pass


class DobotClient:
    """
    Mirrors the arm's target pose to the REAL robot, through the small
    32-bit helper `dobot_bridge32.py` (Dobot's DLL needs 32-bit Python; this
    program needs 64-bit for torch). Start the bridge first.

    Cylindrical target (base angle, reach, height) -> x, y, z in mm.
    Sends at most ~10 pose messages per second; the bridge clamps everything
    into its own conservative limits and holds still if messages stop.
    """

    def __init__(self, port=9760):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=3)
        self._last = 0.0

    def send(self, state: ArmState):
        now = time.perf_counter()
        if now - self._last < 0.1:
            return
        self._last = now
        th = math.radians(state.base)
        msg = {"x": state.r * math.cos(th), "y": state.r * math.sin(th),
               "z": state.z, "r": 0.0, "grip": state.grip_closed}
        try:
            self.sock.sendall((json.dumps(msg) + "\n").encode())
        except OSError:
            raise RuntimeError("lost the connection to dobot_bridge32.py")

    def close(self):
        try:
            self.sock.sendall(b'{"cmd": "quit"}\n')
            self.sock.close()
        except OSError:
            pass


# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", choices=["myo", "fake"], default="myo")
    ap.add_argument("--backend", choices=["sim", "print"], default="sim")
    ap.add_argument("--port", default=None, help="Myo dongle COM port "
                    "(default: auto-detect)")
    ap.add_argument("--person", default=None, help="wearer id (calibration)")
    ap.add_argument("--min-conf", type=float, default=0.55)
    ap.add_argument("--stable", type=int, default=3,
                    help="same gesture this many predictions in a row")
    ap.add_argument("--timeout", type=float, default=1.0,
                    help="seconds without a prediction -> REST")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="stop after N seconds (0 = until closed / Ctrl+C)")
    ap.add_argument("--dobot", action="store_true",
                    help="ALSO drive the real robot via dobot_bridge32.py "
                         "(start the bridge first)")
    ap.add_argument("--dobot-port", type=int, default=9760)
    args = ap.parse_args(argv)

    source = FakeSource() if args.source == "fake" else \
        MyoNNSource(args.port, args.person)
    if not source.start():
        source.stop()
        return 2
    if source.info:
        print(source.info)

    backend = SimBackend() if args.backend == "sim" else PrintBackend()
    bridge = None
    if args.dobot:
        try:
            bridge = DobotClient(args.dobot_port)
        except OSError as exc:
            print(f"Cannot reach dobot_bridge32.py on port {args.dobot_port}: "
                  f"{exc}\nStart it first (see its header).")
            backend.close()
            source.stop()
            return 3
        print("Real robot link is ON. Keep a hand near the power switch.")
    state = ArmState()
    gate = GestureGate(args.min_conf, args.stable, args.timeout)
    prev_gesture, conf_text = "REST", ""
    t_prev = time.perf_counter()
    t_start = t_prev
    print("Running. Close the window or press Ctrl+C to stop.")
    try:
        while True:
            for label, conf in source.poll():
                gate.feed(label, conf)
                conf_text = f"({label} {conf * 100:.0f} %)"
            gesture = gate.current()
            now = time.perf_counter()
            dt, t_prev = min(now - t_prev, 0.2), now

            action = GESTURE_ACTIONS.get(gesture, {})
            state.step(action, dt)
            if gesture != prev_gesture and action.get("toggle_grip"):
                state.grip_closed = not state.grip_closed
            prev_gesture = gesture
            if bridge is not None:
                bridge.send(state)

            if not backend.update(state, gesture, conf_text):
                break
            if args.backend == "print":
                time.sleep(0.03)
            if args.duration and now - t_start >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if bridge is not None:
            bridge.close()
        backend.close()
        source.stop()
    print("Stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
