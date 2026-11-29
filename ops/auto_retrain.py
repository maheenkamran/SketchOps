"""The closed loop: watch the drift monitor of the running API; on drift -> retrain -> compare -> promote or reject -> reload.
    python -m ops.auto_retrain --once            check once; if drift is detected run the whole loop
    python -m ops.auto_retrain --once --force    run the loop even without a drift alarm (for a demo)
    python -m ops.auto_retrain --interval 60     keep watching (check every 60 s)
    add --bad to see a deliberately bad challenger being rejected"""
import xgboost  # noqa: F401, I001  (load before MLflow pulls in PyTorch; see pipeline/train.py)

import argparse
import os
import time

import requests

from ops import promote, retrain


def close_loop(api: str, bad: bool = False) -> dict:
    print("\n[1/3] retraining a challenger on clean data + drifted data ...")
    res = retrain.run_retrain(bad=bad)
    print("\n[2/3] comparing challenger and champion on fixed holdouts ...")
    out = promote.decide_and_apply(res, api=None)
    if out["decision"] == "promoted":
        print("\n[3/3] the new champion's normal traffic becomes the monitor's reference, then the API reloads ...")
        from monitoring import make_reference
        make_reference.main_build(True)
        promote.reload_api(api)
    else:
        print("\n[3/3] nothing changes: the API keeps serving the champion.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default=os.getenv("API_URL", "http://localhost:8000"))
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--bad", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args()
    while True:
        d = requests.get(f"{a.api}/drift", timeout=10).json()
        drifted = [k for k, v in d["variables"].items() if v["drift"]]
        if d["detected"] or a.force:
            print(f"DRIFT DETECTED in: {', '.join(drifted) or '(forced run)'}")
            close_loop(a.api, a.bad)
        else:
            print("no drift detected")
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
