"""CI gate: compare eval/results/latest.json with eval/baseline.json. Exit 1 if worse.
   python -m eval.gate                 # check
   python -m eval.gate --update-baseline
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent
LATEST, BASE = ROOT / "results" / "latest.json", ROOT / "baseline.json"

MAX_SUCCESS_DROP = 0.05      # absolute
MAX_ROUNDS_RISE = 0.15       # relative
MAX_API_CALLS_RISE = 0.20    # relative (cost proxy)


def check(new: dict, old: dict):
    problems = []
    if new["success_rate"] < old["success_rate"] - MAX_SUCCESS_DROP:
        problems.append(f"success_rate {old['success_rate']:.2f} -> {new['success_rate']:.2f}")
    if new["avg_rounds"] > old["avg_rounds"] * (1 + MAX_ROUNDS_RISE):
        problems.append(f"avg_rounds {old['avg_rounds']:.2f} -> {new['avg_rounds']:.2f}")
    if new["avg_api_calls"] > old["avg_api_calls"] * (1 + MAX_API_CALLS_RISE):
        problems.append(f"avg_api_calls {old['avg_api_calls']:.2f} -> {new['avg_api_calls']:.2f}")
    return problems


def main():
    if "--update-baseline" in sys.argv:
        shutil.copy(LATEST, BASE)
        print("baseline updated")
        return 0
    if not BASE.exists():
        print("No baseline yet -> passing. Run with --update-baseline and commit eval/baseline.json")
        return 0
    new = json.load(open(LATEST))["metrics"]
    old = json.load(open(BASE))["metrics"]
    problems = check(new, old)
    if problems:
        print("EVAL GATE FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("Eval gate passed:", json.dumps(new))
    return 0


if __name__ == "__main__":
    sys.exit(main())
