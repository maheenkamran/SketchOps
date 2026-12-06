"""Canary rollout + auto-rollback of prompt versions.
State lives in data/canary_state.json.   CLI:
  python -m ops.canary set-candidate v2     # start sending ~10% of builds to v2
  python -m ops.canary status
"""
import json
import os
import random
import sys
import threading
from pathlib import Path

from shared import config

PATH = Path(os.getenv("CANARY_STATE", "data/canary_state.json"))
_lock = threading.Lock()


def _default():
    return {"stable": config.STABLE_PROMPT_VERSION, "candidate": None, "fraction": 0.10,
            "min_samples": 10, "tolerance": 0.10, "promote_samples": 50, "stats": {}, "log": []}


def _load():
    if PATH.exists():
        return json.loads(PATH.read_text())
    return _default()


def _save(s):
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(s, indent=2))


def _rate(s, v):
    st = s["stats"].get(v, {"n": 0, "ok": 0})
    return (st["ok"] / st["n"]) if st["n"] else None, st["n"]


def pick_prompt_version() -> str:
    with _lock:
        s = _load()
    if s["candidate"] and random.random() < s["fraction"]:
        return s["candidate"]
    return s["stable"]


def _evaluate(s):
    c = s["candidate"]
    if not c:
        return
    c_rate, c_n = _rate(s, c)
    b_rate, b_n = _rate(s, s["stable"])
    if c_n >= s["min_samples"] and b_rate is not None and c_rate < b_rate - s["tolerance"]:
        s["log"].append(f"ROLLBACK {c}: success {c_rate:.2f} vs stable {b_rate:.2f}")
        s["candidate"] = None
    elif c_n >= s["promote_samples"] and b_rate is not None and c_rate >= b_rate:
        s["log"].append(f"PROMOTE {c}: success {c_rate:.2f} vs stable {b_rate:.2f}")
        s["stable"], s["candidate"] = c, None


def record_result(version: str, success: bool):
    with _lock:
        s = _load()
        st = s["stats"].setdefault(version, {"n": 0, "ok": 0})
        st["n"] += 1
        st["ok"] += int(success)
        _evaluate(s)
        _save(s)


def set_candidate(version: str, fraction: float = 0.10):
    with _lock:
        s = _load()
        s["candidate"], s["fraction"] = version, fraction
        s["stats"].pop(version, None)
        _save(s)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "set-candidate":
        set_candidate(sys.argv[2])
    print(json.dumps(_load(), indent=2))
