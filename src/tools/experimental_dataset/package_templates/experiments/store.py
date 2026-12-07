"""Results store: one JSON line per finished run in <out>/results.jsonl (append-only, fsync'd).  Resume = skip the ids found here."""
from __future__ import annotations

import json
import os
import time


class Store:
    def __init__(self, out_dir: str, create: bool = True):
        self.out = out_dir
        if create:
            os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "results.jsonl")

    def records(self):
        recs = []
        if not os.path.exists(self.path):
            return recs
        with open(self.path, encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    # a half-written last line after a kill: ignore it, the run will simply be repeated
                    continue
        return recs

    def finished_ids(self, retry_failed: bool = False):
        done = set()
        for r in self.records():
            if r.get("status") in ("ok", "skipped") or (r.get("status") == "failed" and not retry_failed):
                done.add(r["id"])
        return done

    def append(self, rec: dict):
        rec = dict(rec)
        rec.setdefault("written_iso", time.strftime("%Y-%m-%dT%H:%M:%S"))
        line = json.dumps(rec, default=_default, allow_nan=True)
        prefix = ""
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            with open(self.path, "rb") as fr:
                fr.seek(-1, os.SEEK_END)
                if fr.read(1) != b"\n":          # a kill left a half-written last line: start a fresh line
                    prefix = "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(prefix + line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def run_dir(self, run_id: str) -> str:
        d = os.path.join(self.out, "runs", run_id)
        os.makedirs(d, exist_ok=True)
        return d

    @property
    def probs_dir(self):
        d = os.path.join(self.out, "probs")
        os.makedirs(d, exist_ok=True)
        return d

    def ok_records(self):
        return [r for r in self.records() if r.get("status") == "ok"]


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    return str(o)
