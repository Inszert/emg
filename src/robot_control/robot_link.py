"""
robot_link.py -- the 64-bit program's side of the link to the real robot.

Starts (optionally) bridge32.py with the 32-bit Python from robot_config, then
sends the arm's target pose to it as JSON lines over localhost TCP and reads
its status lines (real pose, alarm, busy, homed) back.
"""
from __future__ import annotations

import collections
import json
import os
import socket
import subprocess
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


class RobotLink:
    def __init__(self, rc):
        self.rc = rc
        self.sock = None
        self.proc = None
        self.log = collections.deque(maxlen=120)
        self.state = "off"           # off | starting | connected | error
        self.message = ""
        self.pose = None             # [x, y, z, r] reported by the robot
        self.alarm = False
        self.busy = False
        self.homed = False
        self.homing = False          # the arm is running its homing routine right now
        self.joints = None           # [J1..J4] degrees reported by the robot
        self.last_status = 0.0
        self._last_send = 0.0
        self._last_msg = None
        self._lock = threading.Lock()

    # -- start -----------------------------------------------------------
    def connect(self):
        rc = self.rc
        self.state = "starting"
        if rc.BRIDGE_AUTOSTART:
            py = rc.BRIDGE_PYTHON32
            if not py or not os.path.exists(py):
                return self._fail("BRIDGE_PYTHON32 is not set or the file does not "
                                  "exist (robot_config.py section 6)")
            if not rc.DOBOT_SDK_DIR or not os.path.isfile(
                    os.path.join(rc.DOBOT_SDK_DIR, "DobotDllType.py")):
                return self._fail("DOBOT_SDK_DIR must be the folder that contains "
                                  "DobotDllType.py (robot_config.py section 6)")
            lim = {"x": rc.BRIDGE_LIMITS["x"], "y": rc.BRIDGE_LIMITS["y"],
                   "z": rc.BRIDGE_LIMITS["z"], "r": rc.BRIDGE_LIMITS.get("r", (-90, 90))}
            cmd = [py, "-u", os.path.join(HERE, "bridge32.py"),
                   "--sdk-dir", rc.DOBOT_SDK_DIR, "--port", str(rc.BRIDGE_PORT),
                   "--speed", str(int(rc.BRIDGE_SPEED_PERCENT)),
                   "--effector", rc.END_EFFECTOR,
                   "--limits-json", json.dumps(lim)]
            if getattr(rc, "BRIDGE_SERIAL", ""):
                cmd += ["--serial", rc.BRIDGE_SERIAL]
            if rc.BRIDGE_HOME_AT_START:
                cmd.append("--home")
            try:
                # The Dobot SDK prints Chinese text; through a pipe Python would use cp1252
                # and the helper crashed on its first print. Force UTF-8 on both ends.
                env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
                self.proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, encoding="utf-8", errors="replace",
                    env=env)
            except OSError as exc:
                return self._fail(f"cannot start the 32-bit helper: {exc}")
            threading.Thread(target=self._pump, daemon=True).start()
        deadline = time.time() + (30 if rc.BRIDGE_AUTOSTART else 3)
        while time.time() < deadline:
            try:
                self.sock = socket.create_connection(
                    (rc.BRIDGE_HOST, rc.BRIDGE_PORT), timeout=2)
                self.state = "connected"
                self.message = "connected to the 32-bit helper"
                threading.Thread(target=self._read, daemon=True).start()
                return True
            except OSError:
                if self.proc and self.proc.poll() is not None:
                    return self._fail("the 32-bit helper exited - see the robot log "
                                      "(robot not found / port occupied / 64-bit Python?)")
                time.sleep(0.4)
        return self._fail("could not connect to the helper on "
                          f"{rc.BRIDGE_HOST}:{rc.BRIDGE_PORT}")

    def _fail(self, msg):
        self.state, self.message = "error", msg
        self.log.append(msg)
        return False

    def _pump(self):
        for line in self.proc.stdout:
            self.log.append(line.rstrip())

    def _read(self):
        buf = ""
        while self.sock is not None and self.state == "connected":
            try:
                data = self.sock.recv(4096)
            except OSError:
                break
            if not data:
                break
            buf += data.decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                try:
                    st = json.loads(line).get("status")
                except ValueError:
                    continue
                if st:
                    self.pose = st.get("pose")
                    self.alarm = bool(st.get("alarm"))
                    self.busy = bool(st.get("busy"))
                    self.homed = bool(st.get("homed"))
                    self.homing = bool(st.get("homing"))
                    self.joints = st.get("joints")
                    self.last_status = time.time()
        if self.state == "connected":
            self._fail("lost the connection to the 32-bit helper")

    # -- send ------------------------------------------------------------
    def _send(self, obj):
        if self.state != "connected":
            return False
        try:
            with self._lock:
                self.sock.sendall((json.dumps(obj) + "\n").encode())
            return True
        except OSError:
            self._fail("lost the connection to the 32-bit helper")
            return False

    def command(self, name):
        """home | clear_alarms | stop"""
        return self._send({"cmd": name})

    def set_speed(self, percent):
        """Robot speed / acceleration ratio, 1-100 (takes effect on the next move)."""
        return self._send({"cmd": "speed", "percent": int(percent)})

    def set_limits(self, limits):
        """{"x": (lo, hi), ...} - the helper's last line of defence."""
        return self._send({"cmd": "limits", "limits": {k: list(v) for k, v in limits.items()}})

    @property
    def fresh(self):
        """True while status lines keep arriving (the pose is live)."""
        return self.state == "connected" and self.pose is not None             and time.time() - self.last_status < 1.5

    def send_pose(self, arm, force=False):
        if self.state != "connected":
            return
        now = time.perf_counter()
        x, y, z = arm.cartesian()
        closed = arm.grip_closed
        on = closed if self.rc.GRIPPER_ON_MEANS_CLOSED else not closed
        # straight line when it is provably inside the joint limits, else a joint-space arc
        p = self.pose
        start = (p[0], p[1], p[2]) if p else arm.cartesian()
        mode = "l" if arm.line_ok(start, (x, y, z)) else "j"
        msg = {"x": round(x, 1), "y": round(y, 1), "z": round(z, 1), "r": 0.0,
               "grip": bool(on), "mode": mode}
        if not force and msg == self._last_msg and now - self._last_send < 0.4:
            return                                   # heartbeat only
        if now - self._last_send < 0.1 and not force:
            return
        self._last_send, self._last_msg = now, msg
        self._send(msg)

    def close(self):
        try:
            if self.sock:
                self._send({"cmd": "quit"})
                self.sock.close()
        except OSError:
            pass
        self.sock = None
        if self.proc:
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.terminate()
        self.state = "off"
