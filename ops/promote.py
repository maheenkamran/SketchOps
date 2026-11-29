"""Closed loop, step 3: promote the challenger, reject it, or roll back.
    python -m ops.promote [--api URL]      compare reports/retrain.json -> move @champion to the challenger, or keep it
    python -m ops.promote rollback [--to N] point @champion back (default: the version it replaced)
    python -m ops.promote status           show which version is @champion / @challenger
Rule (both must hold): on drifted test pairs the challenger beats the champion by >= MIN_DRIFT_GAIN balanced
accuracy, and on clean test pairs it is at most MAX_CLEAN_DROP worse. Every decision is written to the model
version's tags in the registry and to reports/promotion.json. After a change the running API is told to reload."""
import xgboost  # noqa: F401, I001  (load before MLflow pulls in PyTorch; see pipeline/train.py)

import argparse
import json
import os

import requests

from pipeline import train
from shared import config
from shared.tracking import setup_mlflow

MODEL = "sketchops-scorer"
REPORT = config.ROOT / "reports" / "promotion.json"
RETRAIN = config.ROOT / "reports" / "retrain.json"
MIN_DRIFT_GAIN = 0.02
MAX_CLEAN_DROP = 0.03


def decide(champ: dict, chal: dict):
    """-> (promote?, reasons it was rejected, the two numbers behind the decision)"""
    gain = chal["drift_test"]["balanced_accuracy"] - champ["drift_test"]["balanced_accuracy"]
    drop = champ["clean_test"]["balanced_accuracy"] - chal["clean_test"]["balanced_accuracy"]
    reasons = []
    if gain < MIN_DRIFT_GAIN:
        reasons.append(f"on drifted data it is only {gain:+.3f} better than the champion (needs >= {MIN_DRIFT_GAIN})")
    if drop > MAX_CLEAN_DROP:
        reasons.append(f"on clean data it is {drop:.3f} worse than the champion (allowed {MAX_CLEAN_DROP})")
    return not reasons, reasons, dict(drift_gain=round(gain, 4), clean_drop=round(drop, 4))


def reload_api(api):
    try:
        r = requests.post(f"{api}/admin/reload", headers={"X-Admin-Token": os.getenv("ADMIN_TOKEN", "")}, timeout=60)
        print(f"API reloaded: {r.json()}")
    except Exception as e:
        print(f"(could not reach the API at {api} to reload it: {e})")


def decide_and_apply(res: dict, api: str = None) -> dict:
    mlflow = setup_mlflow(train.EXPERIMENT)
    client = mlflow.MlflowClient()
    champ, chal = res["champion"], res["challenger"]
    ok, reasons, numbers = decide(champ, chal)
    v = str(chal["version"])
    if ok:
        client.set_model_version_tag(MODEL, v, "previous_champion", str(champ["version"]))
        client.set_model_version_tag(MODEL, v, "decision", "promoted")
        client.set_registered_model_alias(MODEL, "champion", v)
        print(f"PROMOTED: v{v} is now @champion (v{champ['version']} stays in the registry for rollback). {numbers}")
    else:
        client.set_model_version_tag(MODEL, v, "decision", "rejected")
        client.set_model_version_tag(MODEL, v, "rejected_because", "; ".join(reasons))
        print(f"REJECTED: v{v} not promoted; @champion stays v{champ['version']}. " + " ".join(reasons))
    out = dict(decision="promoted" if ok else "rejected", challenger=chal["version"], champion_before=champ["version"],
               reasons=reasons, **numbers)
    with mlflow.start_run(run_name="promotion_decision"):
        mlflow.set_tags(dict(model_type="promotion", decision=out["decision"]))
        mlflow.log_params(dict(challenger=chal["version"], champion_before=champ["version"]))
        mlflow.log_metrics(numbers)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(out, indent=2))
    if ok and api:
        reload_api(api)
    return out


def rollback(to: int = None, api: str = None) -> int:
    client = setup_mlflow(train.EXPERIMENT).MlflowClient()
    cur = client.get_model_version_by_alias(MODEL, "champion")
    target = to or cur.tags.get("previous_champion")
    if not target:
        raise SystemExit("no previous version recorded on the current champion; use --to N")
    client.set_registered_model_alias(MODEL, "champion", str(target))
    client.set_model_version_tag(MODEL, cur.version, "decision", "rolled_back")
    print(f"ROLLED BACK: @champion v{cur.version} -> v{target}")
    if api:
        reload_api(api)
    return int(target)


def status():
    client = setup_mlflow(train.EXPERIMENT).MlflowClient()
    for alias in ("champion", "challenger"):
        try:
            mv = client.get_model_version_by_alias(MODEL, alias)
            t = mv.tags
            print(f"@{alias:10s} v{mv.version}  {t.get('model')}  threshold={t.get('threshold')}  "
                  f"trained_on={t.get('trained_on', 'clean')}  decision={t.get('decision', '-')}")
        except Exception:
            print(f"@{alias:10s} (none)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", nargs="?", default="decide", choices=["decide", "rollback", "status"])
    ap.add_argument("--to", type=int)
    ap.add_argument("--api", default=os.getenv("API_URL", "http://localhost:8000"))
    a = ap.parse_args()
    if a.action == "rollback":
        rollback(a.to, a.api)
    elif a.action == "status":
        status()
    else:
        decide_and_apply(json.loads(RETRAIN.read_text()), a.api)
