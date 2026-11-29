"""Closed loop, step 2: retrain a CHALLENGER on clean data + the drift training batch and compare it with the CHAMPION.
    python -m ops.retrain               # train + register the challenger (alias @challenger), write reports/retrain.json
    python -m ops.retrain --eval-only   # only show how the current champion does on clean vs drifted test pairs
    python -m ops.retrain --bad         # demo: a deliberately bad challenger (shuffled labels), to see it rejected
The challenger is the same model type and settings as the champion (params.yaml), trained on train+val plus the
drift_train rows. Both are judged on two fixed holdouts that neither saw in training:
  clean_test  the original test split          drift_test  the same test pairs with a bad-photo sketch
The champion alias is NOT touched here; ops/promote.py decides."""
import xgboost  # noqa: F401, I001  (load before MLflow pulls in PyTorch; see pipeline/train.py)

import argparse
import json

import numpy as np
import pandas as pd
import yaml

from pipeline import train
from pipeline.metrics import classify, file_md5, flat, tune_threshold
from shared import config
from shared.tracking import git_commit, setup_mlflow

DRIFT = config.ROOT / "data" / "drift"
REPORT = config.ROOT / "reports" / "retrain.json"
MODEL = "sketchops-scorer"


def load_drift():
    df = pd.read_csv(DRIFT / "drift_features.csv", dtype={"webpage_id": str})
    e = np.load(DRIFT / "drift_embeddings.npz", allow_pickle=True)
    assert (e["pair_id"] == df["pair_id"].to_numpy()).all(), "drift embeddings are not in the same order"
    return df, e["sketch"], e["render"]


def champion_info(mlflow):
    """The registered @champion: its model, threshold and settings (read from the version tags)."""
    mv = mlflow.MlflowClient().get_model_version_by_alias(MODEL, "champion")
    name = mv.tags["model"]
    flavor = mlflow.xgboost if name == "xgboost" else mlflow.sklearn
    return dict(version=int(mv.version), name=name, threshold=float(mv.tags["threshold"]),
                uses_embeddings=mv.tags.get("uses_embeddings") == "True",
                model=flavor.load_model(f"models:/{MODEL}/{mv.version}"))


def score_set(model, df, s, r, with_emb, mask, thr):
    X = train.build_X(df[mask], s[mask], r[mask], with_emb)
    return classify(df["label"].to_numpy()[mask], model.predict_proba(X)[:, 1], thr)


def run(orig, drift, champ, params, mlflow, eval_only=False, bad=False) -> dict:
    df, s, r = orig
    ddf, ds, dr = drift
    dev = df["split"].isin(["train", "val"]).to_numpy()
    test = (df["split"] == "test").to_numpy()
    dtrain = (ddf["drift_split"] == "drift_train").to_numpy()
    dtest = (ddf["drift_split"] == "drift_test").to_numpy()

    def both(model, thr, emb):
        return dict(clean_test=score_set(model, df, s, r, emb, test, thr),
                    drift_test=score_set(model, ddf, ds, dr, emb, dtest, thr))

    out = dict(champion=dict(version=champ["version"], model=champ["name"], threshold=champ["threshold"],
                             **both(champ["model"], champ["threshold"], champ["uses_embeddings"])))
    if eval_only:
        return out

    name, seed = champ["name"], params["seed"]
    model, emb = train.make_model(name, params[name], seed)
    X = np.vstack([train.build_X(df[dev], s[dev], r[dev], emb), train.build_X(ddf[dtrain], ds[dtrain], dr[dtrain], emb)])
    y = np.concatenate([df["label"].to_numpy()[dev], ddf["label"].to_numpy()[dtrain]])
    groups = np.concatenate([df["webpage_id"].to_numpy()[dev], ddf["webpage_id"].to_numpy()[dtrain]])
    if bad:
        y = np.random.default_rng(seed).permutation(y)  # sabotage: labels no longer match the pairs
    # a page and its bad-photo copy share a webpage_id, so they land in the same CV fold (no leakage)
    oof = train.out_of_fold(model, X, y, groups, params["cv_folds"], seed)
    thr = round(tune_threshold(y, oof), 4)
    model.fit(X, y)
    chal = dict(model=name, threshold=thr, uses_embeddings=emb, n_train_clean=int(dev.sum()),
                n_train_drift=int(dtrain.sum()), cv=classify(y, oof, thr), **both(model, thr, emb))

    client = mlflow.MlflowClient()
    with mlflow.start_run(run_name=f"retrain_{name}{'_BAD' if bad else ''}") as run:
        mlflow.set_tags(dict(model_type="challenger", git_commit=git_commit(), sabotaged=str(bad)))
        mlflow.log_params(dict(model=name, threshold=thr, uses_embeddings=emb, n_train_clean=chal["n_train_clean"],
                               n_train_drift=chal["n_train_drift"], champion_version=champ["version"], **params[name]))
        mlflow.log_metrics(flat(dict(clean_test=chal["clean_test"], drift_test=chal["drift_test"], cv=chal["cv"])))
        uri = train.log_model(mlflow, name, model, X[:2])
    mv = mlflow.register_model(uri, MODEL)
    client.set_registered_model_alias(MODEL, "challenger", mv.version)
    tags = dict(model=name, threshold=thr, uses_embeddings=emb, train_run_id=run.info.run_id,
                git_commit=git_commit(), features_md5=file_md5(train.DATA / "features.csv") if (train.DATA / "features.csv").exists() else "n/a",
                cv_bal_acc=chal["cv"]["balanced_accuracy"], test_bal_acc=chal["clean_test"]["balanced_accuracy"],
                drift_test_bal_acc=chal["drift_test"]["balanced_accuracy"], trained_on="clean+drift",
                champion_at_training=champ["version"], decision="pending")
    for k, v in tags.items():
        client.set_model_version_tag(MODEL, mv.version, k, str(v))
    client.update_model_version(MODEL, mv.version, description=(
        f"Challenger: {name} retrained on clean data + drifted sketches. Predict pass when predict_proba >= {thr}."))

    # safe promotion needs a trustworthy artefact: load it back through the alias and compare
    back = (mlflow.xgboost if name == "xgboost" else mlflow.sklearn).load_model(f"models:/{MODEL}@challenger")
    again = score_set(back, ddf, ds, dr, emb, dtest, thr)
    assert again == chal["drift_test"], "registered challenger gives different results from the trained one"
    chal["version"] = int(mv.version)
    out["challenger"] = chal
    return out


def run_retrain(eval_only=False, bad=False) -> dict:
    params = yaml.safe_load((config.ROOT / "params.yaml").read_text())["train"]
    mlflow = setup_mlflow(train.EXPERIMENT)
    res = run(train.load(), load_drift(), champion_info(mlflow), params, mlflow, eval_only, bad)
    if not eval_only:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(res, indent=2))
    show(res)
    return res


def show(res):
    rows = []
    for who in ("champion", "challenger"):
        if who in res:
            r = res[who]
            rows.append(dict(model=who, version=r["version"], clean_test_bal_acc=r["clean_test"]["balanced_accuracy"],
                             drift_test_bal_acc=r["drift_test"]["balanced_accuracy"]))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--bad", action="store_true")
    a = ap.parse_args()
    run_retrain(a.eval_only, a.bad)
