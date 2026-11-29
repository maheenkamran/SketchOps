"""Model gate: is the retrained candidate at least as good as production on the fixed test split?

    python -m eval.model_gate                     # check; exit 1 if the candidate is worse
    python -m eval.model_gate --update-benchmark  # after a model was promoted: save its numbers as the new benchmark

Reads   reports/evaluate.json        (written by `dvc repro`: the candidate's result on the fixed test split)
and     eval/model_benchmark.json    (committed: the numbers of the model currently in production)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CANDIDATE = ROOT / "reports" / "evaluate.json"
BENCH = Path(__file__).resolve().parent / "model_benchmark.json"

# The test split has ~112 pairs, so one flipped prediction moves balanced accuracy by about 0.01.
MAX_BAL_ACC_DROP = 0.02   # absolute
MAX_AUC_DROP = 0.03       # absolute


def check(new: dict, old: dict, gate_passed: bool = True) -> list:
    """new / old = {"balanced_accuracy": .., "roc_auc": ..}. Returns a list of problems (empty = OK)."""
    problems = []
    if not gate_passed:
        problems.append("candidate does not beat the baselines (pipeline.evaluate gate failed)")
    if new["balanced_accuracy"] < old["balanced_accuracy"] - MAX_BAL_ACC_DROP:
        problems.append(f"test balanced_accuracy {old['balanced_accuracy']:.4f} -> {new['balanced_accuracy']:.4f}")
    if new["roc_auc"] < old["roc_auc"] - MAX_AUC_DROP:
        problems.append(f"test roc_auc {old['roc_auc']:.4f} -> {new['roc_auc']:.4f}")
    return problems


def main() -> int:
    cand = json.loads(CANDIDATE.read_text())
    if "--update-benchmark" in sys.argv:
        BENCH.write_text(json.dumps(dict(model_version=cand.get("registered_version"), model=cand["champion"],
                                         test=cand["champion_test"]), indent=2))
        print("benchmark updated")
        return 0
    bench = json.loads(BENCH.read_text())
    problems = check(cand["champion_test"], bench["test"], cand.get("gate_passed", True))
    if problems:
        print("MODEL GATE FAILED:\n  " + "\n  ".join(problems))
        return 1
    print(f"Model gate passed: candidate {cand['champion']} test bal_acc "
          f"{cand['champion_test']['balanced_accuracy']:.4f} vs production {bench['test']['balanced_accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
