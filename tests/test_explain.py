
import os

os.environ["MOCK_MODE"] = "1"

import numpy as np 


def test_shap_values_add_up_to_the_model_output(monkeypatch):
    from xgboost import XGBClassifier

    from pipeline.featurize import FEATURES
    from scoring import trained_score as ts

    rng = np.random.default_rng(0)
    X = rng.random((200, len(FEATURES)))
    y = (X[:, 0] + X[:, 1] > 1).astype(int)
    model = XGBClassifier(n_estimators=20, max_depth=2, n_jobs=1).fit(X, y)

    monkeypatch.setitem(ts._cache, "model", model)
    monkeypatch.setitem(ts._cache, "threshold", 0.5)
    monkeypatch.setitem(ts._cache, "uses_embeddings", False)
    monkeypatch.setitem(ts._cache, "version", "3")
    monkeypatch.setitem(ts._cache, "params", {})
    monkeypatch.setattr(ts, "features", lambda *a, **k: X[:1])

    out = ts.explain(b"sketch", b"shot")
    assert out["model_version"] == 3 and 0 <= out["probability"] <= 1
    assert [c["feature"] for c in out["contributions"]] == FEATURES
    margin = out["base_value"] + sum(c["shap"] for c in out["contributions"])
    assert abs(1 / (1 + np.exp(-margin)) - out["probability"]) < 1e-3  


def test_build_with_explain_returns_scores_and_screenshot():
    from agent.build import build

    r = build(b"fake sketch", "v1", explain=True)
    assert r["scores"] and r["threshold"] == 0.75
    assert isinstance(r.get("screenshot"), bytes) and r["best_round"] >= 1
    assert "screenshot" not in build(b"fake sketch", "v1")  


def test_api_serves_screenshot_and_keeps_json_clean(tmp_path, monkeypatch):
    import time

    import ops.canary as canary
    from shared import config

    monkeypatch.setattr(canary, "PATH", tmp_path / "canary.json") 
    monkeypatch.setattr(config, "APPS_DIR", str(tmp_path / "apps"))

    from fastapi.testclient import TestClient

    from app.api import app

    c = TestClient(app)
    job = c.post("/builds", files={"file": ("s.png", b"fake sketch")}).json()["job_id"]
    for _ in range(50):
        j = c.get(f"/builds/{job}").json()
        if j["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert "screenshot" not in j and j["scores"]
    assert c.get(f"/builds/{job}/screenshot").status_code == 200
    assert c.get("/builds/nope/screenshot").status_code == 404