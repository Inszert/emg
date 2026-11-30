"""
robot_link.py -- the 64-bit program's side of the link to the real robot.

Starts (optionally) bridge32.py with the 32-bit Python from robot_config, then
sends the arm's target pose to it as JSON lines over localhost TCP.
"""
from __future__ import annotations

import collections
import json
import math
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
        self.log = collections.deque(maxlen=80)
        self.state = "off"           # off | starting | connected | error
        self.message = ""
        self._last_send = 0.0
        self._last_msg = None

    # -- start -----------------------------------------------------------
    def connect(self):
        rc = self.rc
        self.state = "starting"
        if rc.BRIDGE_AUTOSTART:
            py = rc.BRIDGE_PYTHON32
            if not py or not os.path.exists(py):
                return self._fail("BRIDGE_PYTHON32 is not set or does not exist "
                                  "(see robot_config.py section 6)")
            if not rc.DOBOT_SDK_DIR or not os.path.isdir(rc.DOBOT_SDK_DIR):
                return self._fail("DOBOT_SDK_DIR is not set or not a folder "
                                  "(see robot_config.py section 6)")
            cmd = [py, "-u", os.path.join(HERE, "bridge32.py"),
                   "--sdk-dir", rc.DOBOT_SDK_DIR, "--port", str(rc.BRIDGE_PORT),
                   "--speed", str(int(rc.BRIDGE_SPEED_PERCENT))]
            if rc.BRIDGE_HOME_AT_START:
                cmd.append("--home")
            try:
                self.proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1)
            except OSError as exc:
                return self._fail(f"cannot start the 32-bit helper: {exc}")
            threading.Thread(target=self._pump, daemon=True).start()
        deadline = time.time() + (20 if rc.BRIDGE_AUTOSTART else 3)
        while time.time() < deadline:
            try:
                self.sock = socket.create_connection(
                    (rc.BRIDGE_HOST, rc.BRIDGE_PORT), timeout=2)
                self.state = "connected"
                self.message = "connected to the 32-bit helper"
                return True
            except OSError:
                if self.proc and self.proc.poll() is not None:
                    return self._fail("the 32-bit helper exited (see its log)")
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

    # -- send ------------------------------------------------------------
    def send_pose(self, arm, force=False):
        if self.state != "connected":
            return
        now = time.perf_counter()
        x, y, z = arm.cartesian()
        closed = arm.grip_closed
        on = closed if self.rc.GRIPPER_ON_MEANS_CLOSED else not closed
        msg = {"x": round(x, 1), "y": round(y, 1), "z": round(z, 1), "r": 0.0,
               "grip": bool(on)}
        if not force and msg == self._last_msg and now - self._last_send < 0.4:
            return                                   # heartbeat only
        if now - self._last_send < 0.1 and not force:
            return
        self._last_send, self._last_msg = now, msg
        try:
            self.sock.sendall((json.dumps(msg) + "\n").encode())
        except OSError:
            self._fail("lost the connection to the 32-bit helper")

    def close(self):
        try:
            if self.sock:
                self.sock.sendall(b'{"cmd": "quit"}\n')
                self.sock.close()
        except OSError:
            pass
        if self.proc:
            try:
                self.proc.wait(timeout=4)
            except Exception:
                self.proc.terminate()
        self.state = "off"
