"""split / make_pairs / featurize: no leakage between splits, and features that behave sensibly."""
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from pipeline import featurize, make_pairs, split
from shared import config


# ---- split ----
def test_split_is_by_webpage_and_repeatable():
    pages = [str(i) for i in range(100)]
    a = split.assign(pages, 42, 0.15, 0.15)
    assert a == split.assign(pages, 42, 0.15, 0.15)  # same seed -> same split
    counts = pd.Series(a).value_counts()
    assert counts["train"] == 70 and counts["val"] == 15 and counts["test"] == 15


def test_split_leakage_check_fails_on_shared_page():
    m = pd.DataFrame(dict(webpage_id=["1", "1"], sketch_md5=["a", "b"], split=["train", "test"]))
    with pytest.raises(AssertionError, match="several splits"):
        split.check_no_leakage(m)


# ---- pairs ----
def test_mismatch_partner_comes_from_same_split():
    m = pd.DataFrame(dict(
        webpage_id=["1", "2", "3", "4"], sketch_id=["1_0", "2_0", "3_0", "4_0"],
        sketch_path=[f"s/{i}.png" for i in "1234"], reference_png=[f"w/{i}.png" for i in "1234"],
        source="sketch2code", split=["train", "train", "test", "test"]))
    rows = pd.DataFrame(make_pairs.auto_pairs(m, seed=0, n_mismatch=1))
    assert len(rows) == 8 and set(rows.groupby("kind")["label"].first()) == {0, 1}
    mis = rows[rows["kind"] == "mismatch"].set_index("sketch_id")["render_path"]
    assert mis["1_0"] == "raw/w/2.png" and mis["3_0"] == "raw/w/4.png"  # only possible same-split partners


# ---- features ----
def _page(path, boxes, size=(600, 900)):
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle(b, outline="black", width=4)
    im.save(path)
    return path


P = dict(side=128, bins=32, grid=8)


def test_identical_images_score_perfectly(tmp_path):
    a = _page(tmp_path / "a.png", [(20, 20, 580, 100), (20, 150, 580, 500)])
    f = featurize.layout_features(a, a, P)
    assert f["ssim"] == pytest.approx(1.0) and f["aspect_diff"] == pytest.approx(0.0)
    assert f["row_corr"] == pytest.approx(1.0) and f["grid_corr"] == pytest.approx(1.0)


def test_same_layout_beats_different_layout(tmp_path):
    sketch = _page(tmp_path / "s.png", [(20, 20, 580, 100), (20, 150, 580, 500), (20, 550, 580, 880)])
    same = _page(tmp_path / "same.png", [(30, 25, 570, 105), (30, 160, 570, 510), (30, 555, 570, 870)])
    other = _page(tmp_path / "o.png", [(20, 20, 280, 880), (320, 20, 580, 880)], size=(600, 1500))
    good, bad = featurize.layout_features(sketch, same, P), featurize.layout_features(sketch, other, P)
    for k in ("row_corr", "grid_corr"):
        assert good[k] > bad[k]
    assert good["aspect_diff"] < bad["aspect_diff"]


def test_transparent_png_is_read_as_white(tmp_path):
    Image.new("RGBA", (100, 100), (0, 0, 0, 0)).save(tmp_path / "t.png")
    g, _ = featurize.load_grey(tmp_path / "t.png", 64)
    assert g.min() == pytest.approx(1.0)


# ---- metrics / baseline ----
def test_threshold_tuning_does_not_pick_always_pass():
    import numpy as np
    from pipeline.metrics import classify, tune_threshold
    y = np.array([0, 0, 0, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = tune_threshold(y, score)
    assert 0.3 < t <= 0.7  # separates the classes; "everything passes" (t=0.1) would get F1 0.67 but is useless
    m = classify(y, score, t)
    assert m["balanced_accuracy"] == 1.0 and m["roc_auc"] == 1.0
    assert classify(y, score, 0.0)["balanced_accuracy"] == 0.5  # always-pass = coin flip


def test_baselines_log_to_mlflow(isolated_mlflow, monkeypatch):
    import json
    from pipeline import baseline
    rows = [dict(split=s, kind="reference", label=l, siglip_sim=0.5 + 0.1 * l, ssim=0.4 + 0.2 * l)
            for s in ("train", "val", "test") for l in (0, 1, 0, 1)]
    pd.DataFrame(rows).to_csv(isolated_mlflow / "f.csv", index=False)
    monkeypatch.setattr(baseline, "FEATURES", isolated_mlflow / "f.csv")
    monkeypatch.setattr(baseline, "REPORT", isolated_mlflow / "b.json")
    baseline.main()
    r = json.loads((isolated_mlflow / "b.json").read_text())
    assert set(r) == {"siglip_fixed", "siglip_tuned", "ssim_tuned"}
    assert r["ssim_tuned"]["test"]["balanced_accuracy"] == 1.0
    runs = baseline.setup_mlflow("sketchops-scorer").search_runs()
    assert len(runs) == 3 and set(runs["tags.model_type"]) == {"baseline"}


# ---- train ----
def test_train_fits_logs_and_reloads(isolated_mlflow, monkeypatch):
    import json

    import mlflow
    import numpy as np
    import yaml
    from pipeline import train
    from pipeline.featurize import FEATURES
    rng = np.random.default_rng(0)
    n = 60
    label = np.tile([0, 1], n // 2)
    df = pd.DataFrame({f: rng.normal(size=n) + label for f in FEATURES})  # features carry the label
    df = df.assign(pair_id=[f"p{i}" for i in range(n)], webpage_id=[str(i // 2) for i in range(n)], kind="reference", label=label,
                   split=np.repeat(["train", "val", "test"], [36, 12, 12]))
    d = isolated_mlflow / "features"
    d.mkdir()
    df.to_csv(d / "features.csv", index=False)
    np.savez(d / "embeddings.npz", pair_id=df["pair_id"].to_numpy(),
             sketch=rng.normal(size=(n, 8)), render=rng.normal(size=(n, 8)))
    params = yaml.safe_load(open("params.yaml"))
    params["train"]["models"] = ["logreg", "mlp"]  # xgboost is covered when installed (same code path)
    (isolated_mlflow / "params.yaml").write_text(yaml.safe_dump(params))
    monkeypatch.setattr(train, "DATA", d)
    monkeypatch.setattr(train, "REPORT", isolated_mlflow / "train.json")
    train.main()
    r = json.loads((isolated_mlflow / "train.json").read_text())
    assert r["logreg"]["test"]["balanced_accuracy"] > 0.7  # learns the obvious signal
    assert r["mlp"]["uses_embeddings"] and not r["logreg"]["uses_embeddings"]
    m = mlflow.sklearn.load_model(f"runs:/{r['mlp']['run_id']}/model")
    assert m.predict_proba(np.zeros((1, len(FEATURES) + 16))).shape == (1, 2)


# ---- evaluate ----
def _res(val_bal, val_auc=0.5):
    m = dict(balanced_accuracy=val_bal, roc_auc=val_auc, accuracy=val_bal)
    return dict(threshold=0.5, val=m, test=m, model_uri="models:/x", run_id="r", uses_embeddings=False)


def test_champion_is_chosen_on_val_not_test():
    from pipeline.evaluate import pick_champion
    trained = {"a": _res(0.80), "b": _res(0.90), "c": _res(0.90, val_auc=0.95)}
    trained["a"]["test"] = dict(balanced_accuracy=0.99, roc_auc=0.99, accuracy=0.99)  # best on test, ignored
    assert pick_champion(trained) == "c"  # tie on val accuracy -> higher val ROC-AUC


def test_gate_blocks_model_worse_than_baseline(isolated_mlflow, monkeypatch):
    import json
    from pipeline import evaluate
    (isolated_mlflow / "train.json").write_text(json.dumps({"logreg": _res(0.60)}))
    (isolated_mlflow / "baseline.json").write_text(json.dumps({"ssim_tuned": _res(0.70)}))
    monkeypatch.setattr(evaluate, "REPORTS", isolated_mlflow)
    evaluate.main()
    out = json.loads((isolated_mlflow / "evaluate.json").read_text())
    assert out["gate_passed"] is False and "registered_version" not in out
    assert evaluate.setup_mlflow("x").MlflowClient().search_registered_models() == []


def test_human_label_overrides_claude_and_agreement_is_counted():
    from pipeline.make_pairs import agreement, final_labels
    lab = pd.DataFrame(dict(sketch_id=list("abcd"), round="1",
                            claude_label=["1", "1", "0", "1"], human_label=["", "0", "0", "unsure"]))
    f = final_labels(lab).set_index("sketch_id")
    assert f.loc["a", "label"] == "1" and f.loc["a", "label_source"] == "claude"  # not checked -> Claude
    assert f.loc["b", "label"] == "0" and f.loc["b", "label_source"] == "human"   # human overrides
    assert "d" not in f.index                                                       # human unsure -> dropped
    assert agreement(lab) == dict(n_checked=2, agreement=0.5)                       # b disagrees, c agrees


def test_out_of_fold_never_sees_its_own_webpage():
    import numpy as np
    from sklearn.dummy import DummyClassifier
    from pipeline.train import out_of_fold

    class Spy(DummyClassifier):  # column 0 holds the webpage id, so the spy can see which pages it touches
        log = []

        def fit(self, X, y):
            self.trained_on = set(X[:, 0])
            return super().fit(X, y)

        def predict_proba(self, X):
            Spy.log.append((self.trained_on, set(X[:, 0])))
            return super().predict_proba(X)

    groups = np.repeat(np.arange(20), 3)  # 20 webpages, 3 pairs each
    X = groups.reshape(-1, 1).astype(float)
    y = np.tile([0, 1, 1], 20)
    oof = out_of_fold(Spy(strategy="prior"), X, y, groups, folds=5, seed=0)
    assert len(Spy.log) == 5 and oof.shape == (60,)
    for trained_on, scored in Spy.log:
        assert scored and not (scored & trained_on)  # a page is never scored by a model that trained on it
    assert set().union(*(sc for _, sc in Spy.log)) == set(range(20))  # every page scored once


def test_agent_pairs_use_every_prompt_version(tmp_path, monkeypatch):
    """v1 and v2 renders of the same sketch and round are different pages with their own labels."""
    from pipeline import make_pairs
    for v in ("v1", "v2"):
        d = tmp_path / config.render_dir(v)
        d.mkdir()
        pd.DataFrame(dict(sketch_id=["a", "a"], round=["1", "2"],
                          render_png=["a/round_1.png", "a/round_2.png"])).to_csv(d / "renders.csv", index=False)
    labels = tmp_path / "labels.csv"
    pd.DataFrame(dict(sketch_id="a", prompt_version=["v1", "v1", "v2", "v2"], round=["1", "2", "1", "2"],
                      claude_label=["1", "0", "0", "1"], human_label=["", "", "1", ""])).to_csv(labels, index=False)
    monkeypatch.setattr(make_pairs, "DATA", tmp_path)
    monkeypatch.setattr(make_pairs, "LABELS", labels)
    m = pd.DataFrame(dict(sketch_id=["a"], webpage_id=["w"], sketch_path=["s/a.png"], source=["x"], split=["train"]))

    rows = pd.DataFrame(make_pairs.agent_pairs(m)).set_index("pair_id")
    assert len(rows) == 4 and rows.index.is_unique
    assert rows.loc["a__agent__r1", ["prompt_version", "render_path", "label"]].tolist() == ["v1", "renders/a/round_1.png", 1]
    v2 = rows.loc["a__agent__v2r1"]
    assert (v2["render_path"], v2["label"], v2["label_source"]) == ("renders_v2/a/round_1.png", 1, "human")
    assert rows.loc["a__agent__v2r2", "label"] == 1 and rows.loc["a__agent__r2", "label"] == 0


def test_labels_without_a_version_column_are_v1(tmp_path, monkeypatch):
    from pipeline import make_pairs
    f = tmp_path / "labels.csv"
    pd.DataFrame(dict(sketch_id=["a"], round=["1"], claude_label=["1"], human_label=[""])).to_csv(f, index=False)
    monkeypatch.setattr(make_pairs, "LABELS", f)
    assert make_pairs.read_labels()["prompt_version"].tolist() == ["v1"]
