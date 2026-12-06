import os
import random
import sys
from pathlib import Path

STATE = Path(__file__).resolve().parent.parent / "data" / "canary_demo.json"
os.environ["CANARY_STATE"] = str(STATE)  
os.environ["STABLE_PROMPT_VERSION"] = "v1"  
STATE.unlink(missing_ok=True)

from ops import canary  # noqa: E402

STABLE_RATE = 0.80                         
CANDIDATE_RATE = {"rollback": 0.30, "promote": 0.90}


def main(mode: str):
    random.seed(7)
    canary.set_candidate("v2", fraction=0.30)  
    sent = {"v1": 0, "v2": 0}
    for _ in range(2000):
        if canary._load()["candidate"] is None: 
            break
        version = canary.pick_prompt_version()
        ok = random.random() < (CANDIDATE_RATE[mode] if version == "v2" else STABLE_RATE)
        sent[version] += 1
        canary.record_result(version, ok)
    s = canary._load()
    print(f"builds sent: v1={sent['v1']}  v2={sent['v2']}")
    for v, st in s["stats"].items():
        print(f"  {v}: {st['ok']}/{st['n']} succeeded ({st['ok'] / st['n']:.0%})")
    print("decision log:", *s["log"], sep="\n  ")
    print(f"now: stable={s['stable']}  candidate={s['candidate']}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CANDIDATE_RATE:
        raise SystemExit("usage: python -m ops.canary_demo rollback|promote")
    main(sys.argv[1])