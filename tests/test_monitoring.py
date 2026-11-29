"""Phase 3 tests: drift monitor, request metrics, /score, /drift and /admin/reload (no models or MLflow needed)."""
import io
import os

os.environ["MOCK_MODE"] = "1"

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

VARS = ["siglip_sim", "ssim", "aspect_diff", "row_corr", "col_corr", "grid_corr", "probability",
        "sk_brightness", "sk_contrast", "sk_ink", "sk_aspect"]


def _reference(seed=0):
    rng = np.random.default_rng(seed)
    return {v: rng.normal(0.5, 0.1, 250).tolist() for v in VARS}


def _png(level):
    buf = io.BytesIO()
    Image.new("L", (64, 96), level).save(buf, "PNG")
    return buf.getvalue()


def test_monitor_is_quiet_on_normal_data_and_fires_on_a_shift():
    from monitoring.drift import DriftMonitor

    rng = np.random.default_rng(1)
    m = DriftMonitor(_reference())
    for _ in range(50):
        m.observe({v: rng.normal(0.5, 0.1) for v in VARS})
    assert not m.status()["detected"]

    m.reset()
    assert all(v["n"] == 0 for v in m.status()["variables"].values())
    for _ in range(25):  # photos got darker and the page looks less like the sketch
        m.observe({v: rng.normal(0.5, 0.1) for v in VARS} | {"sk_brightness": rng.normal(0.3, 0.05),
                                                              "ssim": rng.normal(0.3, 0.05)})
    s = m.status()
    assert s["detected"] and s["variables"]["sk_brightness"]["drift"] and s["variables"]["ssim"]["drift"]
    assert not s["variables"]["col_corr"]["drift"]


def test_monitor_needs_enough_requests_and_survives_missing_reference():
    from monitoring.drift import DriftMonitor

    m = DriftMonitor(_reference())
    for _ in range(5):
        m.observe({"ssim": 0.0})
    assert not m.status()["detected"]  # 5 requests are not enough for a verdict
    off = DriftMonitor({})
    off.observe({"ssim": 0.0})
    assert not off.enabled and not off.status()["detected"]


def test_sketch_stats_see_a_dark_photo():
    from monitoring.drift import sketch_stats

    bright, dark = sketch_stats(_png(250)), sketch_stats(_png(90))
    assert bright["sk_brightness"] > dark["sk_brightness"] and dark["sk_ink"] > bright["sk_ink"]
    assert abs(bright["sk_aspect"] - 1.5) < 1e-6


def test_api_scores_tracks_drift_and_counts_requests(monkeypatch):
    from fastapi.testclient import TestClient

    import app.api as api
    from monitoring.drift import DriftMonitor

    monkeypatch.setattr(api, "monitor", DriftMonitor(_reference()))

    def fake_explain(sketch, screenshot):
        if not sketch.startswith(b"\x89PNG"):
            raise OSError("not an image")
        return dict(model_version=2, probability=0.2, threshold=0.5, passed=False,
                    features={"siglip_sim": 0.2, "ssim": 0.1, "aspect_diff": 0.9, "row_corr": 0.1,
                              "col_corr": 0.1, "grid_corr": 0.1})

    monkeypatch.setattr(api, "_explain", fake_explain)
    c = TestClient(api.app)
    assert c.get("/drift").json()["detected"] is False
    for _ in range(25):  # dark sketch photos and a low scorer probability
        r = c.post("/score", files={"sketch": ("s.png", _png(60)), "screenshot": ("p.png", _png(255))})
        assert r.status_code == 200 and r.json()["model_version"] == 2
    d = c.get("/drift").json()
    assert d["detected"] and d["variables"]["sk_brightness"]["drift"] and d["variables"]["probability"]["drift"]

    bad = c.post("/score", files={"sketch": ("s.txt", b"hello"), "screenshot": ("p.png", _png(255))})
    assert bad.status_code == 400

    text = c.get("/metrics").text
    assert 'sketchops_http_requests_total{method="POST",path="/score",status="200"} 25.0' in text
    assert 'status="400"' in text and "sketchops_drift_detected 1.0" in text and "sketchops_model_version 2.0" in text
    assert "sketchops_http_request_duration_seconds_bucket" in text


def test_reload_needs_the_token_and_clears_the_drift_window(monkeypatch):
    from fastapi.testclient import TestClient

    import app.api as api
    from monitoring.drift import DriftMonitor

    mon = DriftMonitor(_reference())
    monkeypatch.setattr(api, "monitor", mon)
    monkeypatch.setattr(api, "_load_scorer", lambda: 7)
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    c = TestClient(api.app)
    mon.observe({"ssim": 0.1})
    assert c.post("/admin/reload").status_code == 403
    r = c.post("/admin/reload", headers={"X-Admin-Token": "secret"})
    assert r.json() == {"reloaded": True, "model_version": 7}
    assert mon.status()["variables"]["ssim"]["n"] == 0
