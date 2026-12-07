"""recordings.py -- saved command sequences ("recordings").

A recording is the list of commands you gave the robot (gestures from the armband or
the TEST buttons, HOME), in order, plus the pose it started from. PLAY runs them again,
one after another, each starting when the arm has stopped moving.

    {"NAME": {"start": {"base": .., "reach": .., "z": ..},
              "steps": [{"gesture": "UP"}, {"gesture": "OPEN"}, {"home": true}, ...],
              "created": "2026-12-07 11:30:00"}}

Stored in robot_control/recordings.json.
"""
from __future__ import annotations

import json
import os
import time

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings.json")


class RecordingStore:
    def __init__(self, path: str = FILE):
        self.path = path
        self.data: dict = {}
        self.load()

    def load(self):
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
            self.data = {str(k): v for k, v in d.items()
                         if isinstance(v, dict) and isinstance(v.get("steps"), list)}
        except (OSError, ValueError, AttributeError):
            self.data = {}

    def _write(self):
        try:
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh, indent=1)
        except OSError:
            pass

    def names(self):
        return list(self.data)

    def get(self, name):
        return self.data.get(name)

    def save(self, name, steps, start=None) -> str:
        name = (name or "").strip() or self._auto_name()
        base, n = name, 2
        while name in self.data:               # never overwrite another recording
            name, n = f"{base} ({n})", n + 1
        self.data[name] = {"start": dict(start) if start else None,
                           "steps": [dict(s) for s in steps],
                           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._write()
        return name

    def delete(self, name):
        if self.data.pop(name, None) is not None:
            self._write()

    def _auto_name(self):
        n = 1
        while f"REC {n}" in self.data:
            n += 1
        return f"REC {n}"


def step_text(step) -> str:
    if step.get("home"):
        return "HOME"
    g = str(step.get("gesture", "?"))
    return f"{g} {step['hold']:g}s" if step.get("hold") else g


def steps_text(steps, limit=40) -> str:
    items = [step_text(s) for s in steps]
    more = f" ... (+{len(items) - limit})" if len(items) > limit else ""
    return ", ".join(items[:limit]) + more
