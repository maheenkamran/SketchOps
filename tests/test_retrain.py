"""Phase 4 tests: retrain a challenger on drifted data, then promote, reject and roll back (synthetic data,
MLflow in a temporary folder)."""
import xgboost  # noqa: F401, I001  (load before MLflow; see pipeline/train.py)

import numpy as np
import pandas as pd
import pytest

from pipeline import train
from pipeline.featurize import FEATURES

PARAMS = dict(seed=42, cv_folds=3, xgboost=dict(n_estimators=40, max_depth=3, learning_rate=0.2, subsample=0.8))


def _data(n=240):
    rng = np.random.default_rng(0)
    X = rng.random((n, len(FEATURES)))
    y = (X[:, 0] + X[:, 1] > 1).astype(int)
    split = np.array(["train"] * int(n * .6) + ["val"] * int(n * .2) + ["test"] * (n - int(n * .6) - int(n * .2)))
    base = pd.DataFrame(X, columns=FEATURES).assign(
        label=y, webpage_id=[str(i // 2) for i in range(n)], kind="agent", split=split)
    emb = np.zeros((n, 4), dtype=np.float32)
    drifted = base.copy()
    drifted["ssim"] = drifted["ssim"] * 0.3          # the bad photo: every measurement drops ...
    drifted["siglip_sim"] = drifted["siglip_sim"] * 0.3
    drifted["grid_corr"] = drifted["grid_corr"] + 0.8  # ... and one gives the new look away
    drifted["drift_split"] = np.where(split == "test", "drift_test", "drift_train")
    return (base, emb, emb), (drifted, emb, emb)


def _register_champion(mlflow, orig):
    df, s, r = orig
    dev = df["split"].isin(["train", "val"]).to_numpy()
    model, emb = train.make_model("xgboost", PARAMS["xgboost"], 42)
    X = train.build_X(df[dev], s[dev], r[dev], emb)
    model.fit(X, df["label"].to_numpy()[dev])
    with mlflow.start_run():
        uri = train.log_model(mlflow, "xgboost", model, X[:2])
    mv = mlflow.register_model(uri, "sketchops-scorer")
    client = mlflow.MlflowClient()
    client.set_registered_model_alias("sketchops-scorer", "champion", mv.version)
    for k, v in dict(model="xgboost", threshold=0.5, uses_embeddings=False).items():
        client.set_model_version_tag("sketchops-scorer", mv.version, k, str(v))
    return client


def test_decision_rule():
    from ops.promote import decide

    ok = lambda drift, clean: dict(drift_test=dict(balanced_accuracy=drift), clean_test=dict(balanced_accuracy=clean))
    assert decide(ok(0.6, 0.85), ok(0.8, 0.84))[0]                 # much better on drift, same on clean
    assert not decide(ok(0.6, 0.85), ok(0.61, 0.85))[0]            # not better on drift
    assert not decide(ok(0.6, 0.85), ok(0.9, 0.70))[0]             # better on drift but breaks the clean case


def test_retrain_promote_reject_and_rollback(isolated_mlflow, monkeypatch):
    from ops import promote, retrain
    from shared.tracking import setup_mlflow

    monkeypatch.setattr(promote, "REPORT", isolated_mlflow / "promotion.json")
    orig, drift = _data()
    mlflow = setup_mlflow(train.EXPERIMENT)
    client = _register_champion(mlflow, orig)

    res = retrain.run(orig, drift, retrain.champion_info(mlflow), PARAMS, mlflow)
    champ, chal = res["champion"], res["challenger"]
    assert champ["clean_test"]["balanced_accuracy"] > 0.85
    assert champ["drift_test"]["balanced_accuracy"] < 0.75                      # the drift really hurts the champion
    assert chal["drift_test"]["balanced_accuracy"] > champ["drift_test"]["balanced_accuracy"] + 0.1
    assert int(client.get_model_version_by_alias("sketchops-scorer", "champion").version) == 1  # not touched yet

    out = promote.decide_and_apply(res)
    assert out["decision"] == "promoted"
    cur = client.get_model_version_by_alias("sketchops-scorer", "champion")
    assert int(cur.version) == chal["version"] and cur.tags["previous_champion"] == "1"

    assert promote.rollback() == 1                                              # safe rollback
    assert int(client.get_model_version_by_alias("sketchops-scorer", "champion").version) == 1

    bad = retrain.run(orig, drift, retrain.champion_info(mlflow), PARAMS, mlflow, bad=True)  # shuffled labels
    out = promote.decide_and_apply(bad)
    assert out["decision"] == "rejected" and out["reasons"]
    assert int(client.get_model_version_by_alias("sketchops-scorer", "champion").version) == 1
    assert client.get_model_version(
        "sketchops-scorer", str(bad["challenger"]["version"])).tags["decision"] == "rejected"


def test_drift_batch_makes_bad_photos(tmp_path):
    from PIL import Image, ImageDraw

    from monitoring.drift import sketch_stats
    from ops.make_drift_batch import distort

    im = Image.new("RGB", (300, 450), "white")
    d = ImageDraw.Draw(im)
    for y in range(40, 420, 60):
        d.rectangle([30, y, 270, y + 30], outline="black", width=3)

    def stats(sev):
        out = distort(im, np.random.default_rng(3), sev)
        p = tmp_path / f"s{sev}.png"
        out.save(p)
        return sketch_stats(p.read_bytes())

    clean, mild, bad = stats(0.0), stats(1.0), stats(2.0)
    assert clean["sk_brightness"] > mild["sk_brightness"] > bad["sk_brightness"]
    assert clean["sk_contrast"] > mild["sk_contrast"] > bad["sk_contrast"]
    assert distort(im, np.random.default_rng(3), 1.0).size != (0, 0)
    a = np.asarray(distort(im, np.random.default_rng(3), 1.0))
    assert np.array_equal(a, np.asarray(distort(im, np.random.default_rng(3), 1.0)))  # same seed -> same photo


def test_make_drift_batch_end_to_end(tmp_path, monkeypatch):
    """Full run on 4 tiny fake pairs with a fake SigLIP: files, columns, splits and labels come out right."""
    from PIL import Image, ImageDraw

    from ops import make_drift_batch as mdb

    class Vecs:  # stands in for the torch tensor that SigLIP returns
        def __init__(self, n):
            self.n = n

        def numpy(self):
            return np.ones((self.n, 8), np.float32)

    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    rows = []
    for i, split in enumerate(["train", "train", "test", "test"]):
        for name in (f"raw/s{i}.png", f"raw/r{i}.png"):
            im = Image.new("RGB", (200, 300), "white")
            ImageDraw.Draw(im).rectangle([20, 20 + 30 * i, 180, 60 + 30 * i], outline="black", width=3)
            im.save(data / name)
        rows.append(dict(pair_id=f"s{i}__agent__r1", webpage_id=str(i), sketch_id=f"s{i}", sketch_path=f"raw/s{i}.png",
                         render_path=f"raw/r{i}.png", kind="agent", label=i % 2, split=split))
    df = pd.DataFrame(rows)
    (data / "features").mkdir()
    df.to_csv(data / "features" / "features.csv", index=False)
    np.savez(data / "features" / "embeddings.npz", pair_id=df["pair_id"].to_numpy(),
             sketch=np.ones((4, 8), np.float32), render=np.ones((4, 8), np.float32))
    for name in ("DATA",):
        monkeypatch.setattr(mdb, name, data)
    monkeypatch.setattr(mdb, "OUT", data / "features" / "features.csv")
    monkeypatch.setattr(mdb, "EMB", data / "features" / "embeddings.npz")
    monkeypatch.setattr(mdb, "DRIFT", data / "drift")

    mdb.main(1.0, 7, embed_fn=lambda blobs: Vecs(len(blobs)))
    out = pd.read_csv(data / "drift" / "drift_features.csv")
    assert list(out["drift_split"]) == ["drift_train", "drift_train", "drift_test", "drift_test"]
    assert list(out["label"]) == [0, 1, 0, 1] and out["pair_id"].str.startswith("drift__").all()
    assert set(FEATURES) <= set(out.columns) and "sk_brightness" in out.columns
    assert (data / out.loc[0, "sketch_path"]).exists()
    assert np.load(data / "drift" / "drift_embeddings.npz", allow_pickle=True)["sketch"].shape == (4, 8)
