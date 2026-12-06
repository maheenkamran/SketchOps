"""Unit tests for the D1 code. Run:  pytest -q   (mock mode is switched on in conftest.py)"""
import io
import time

import pytest
from PIL import Image


def _png(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, "PNG")
    return buf.getvalue()


# ---- agent: governance ----
def test_governance():
    from agent.governance import Governance
    g = Governance(4, 0.02, 100)
    assert g.should_stop(1, [0.4], 1) is None
    assert g.should_stop(2, [0.4, 0.4], 1) == "no_improvement"
    assert g.should_stop(4, [0.1, 0.3, 0.5, 0.7], 1) == "max_rounds"
    assert g.should_stop(1, [0.4], 101) == "timeout"


# ---- agent: generator helpers ----
def test_extract_html():
    from agent.generator import extract_html
    assert extract_html("Here:\n```html\n<html>A</html>\n```\nbye") == "<html>A</html>"
    assert extract_html("```html\n<html>cut off") == "<html>cut off"  # closing ``` missing
    assert extract_html("<html>no fence</html>") == "<html>no fence</html>"
    assert extract_html(None) == ""


def test_shrink_large_images_only():
    from shared.images import mime, shrink
    small = _png(800, 600)
    assert shrink(small) is small  # untouched
    big = shrink(_png(4000, 3000))
    assert max(Image.open(io.BytesIO(big)).size) == 1600
    assert mime(big) == "image/jpeg" and mime(small) == "image/png"


def test_model_rotation_on_quota(monkeypatch):
    from agent import generator
    from shared import config
    monkeypatch.setattr(config, "MOCK_MODE", False)
    monkeypatch.setattr(config, "GEMINI_MODELS", ["a", "b", "c"])
    monkeypatch.setattr(generator, "_out_of_quota", set())
    monkeypatch.setattr(generator, "_cooling", {})
    calls = []

    def fake_gemini(text, images, model):
        calls.append(model)
        if model == "a":
            raise RuntimeError("429 RESOURCE_EXHAUSTED ... GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        if model == "b":
            raise RuntimeError("503 UNAVAILABLE: high demand")  # temporary -> cool down, retried later
        return "```html\n<html>ok</html>\n```", 10

    monkeypatch.setattr(generator, "_gemini", fake_gemini)
    r = generator.generate("p", _png(10, 10))
    assert r["model_used"] == "c" and r["fallback_used"] and r["api_calls"] == 3
    generator.generate("p", _png(10, 10))
    assert calls == ["a", "b", "c", "c"]  # "a" is out of quota for the day, "b" is cooling down

    generator._cooling["b"] = time.time() - 1  # cool-down over -> "b" is tried again first
    calls.clear()
    generator.generate("p", _png(10, 10))
    assert calls == ["b", "c"]

    monkeypatch.setattr(generator, "_out_of_quota", {"a", "b", "c"})
    with pytest.raises(RuntimeError, match="all Gemini models"):
        generator.generate("p", _png(10, 10))  # Groq fallback is off by default


# ---- prompts ----
def test_prompts_and_unknown_version():
    from ops.prompts import get_prompt
    for v in ("v1", "v2"):
        p = get_prompt(v)
        assert "{score}" in p["fix"] and "4.3.5" in p["generate"]
    with pytest.raises(KeyError):
        get_prompt("v3")


# ---- agent: full loop ----
def test_full_build_in_mock_mode():
    from agent.build import build
    r = build(b"fake-sketch", "v1")
    for k in ("html", "score", "success", "rounds", "latency_s", "api_calls", "tokens", "model_used"):
        assert k in r
    assert r["rounds"] >= 1


def test_loop_records_every_round():
    from agent.graph import run_agent
    from agent.placeholder_score import score
    from ops.prompts import get_prompt
    st = run_agent(b"x", get_prompt("v1"), score, "trace", "v1")
    assert len(st["history"]) == st["round"] == 2  # placeholder 0.5 twice -> no_improvement
    assert st["stop_reason"] == "no_improvement"
    assert all(h["html"] and h["screenshot"] for h in st["history"])


# ---- eval runner ----
def test_fake_build_is_repeatable():
    from eval.fake_build import build
    assert build(b"same", "v1") == build(b"same", "v1")


def test_fake_eval_logs_to_mlflow(isolated_mlflow):
    from eval.run_eval import run
    from shared.tracking import setup_mlflow
    out = run("fake", "v1", limit=10)
    assert out["metrics"]["n"] == 10
    runs = setup_mlflow("sketchops-prompt-experiments").search_runs()
    assert len(runs) == 1 and runs["params.prompt_version"][0] == "v1"


def test_bad_prompt_scores_lower(isolated_mlflow):
    from eval.run_eval import run
    good = run("fake", "v1", limit=20)["metrics"]["success_rate"]
    bad = run("fake", "v2-bad", limit=20)["metrics"]["success_rate"]
    assert bad < good


# ---- trained scorer wiring ----
def test_scorer_setting_picks_the_right_critic(monkeypatch):
    from agent import build
    from shared import config
    monkeypatch.setattr(config, "MOCK_MODE", False)
    for name, module in (("placeholder", "agent.placeholder_score"), ("handtuned", "scoring.score"),
                         ("trained", "scoring.trained_score")):
        monkeypatch.setattr(config, "SCORER", name)
        assert build._score_fn().__module__ == module
    monkeypatch.setattr(config, "SCORER", "nonsense")
    with pytest.raises(ValueError):
        build._score_fn()
    monkeypatch.setattr(config, "MOCK_MODE", True)  # mock mode never needs a model
    assert build._score_fn().__module__ == "agent.placeholder_score"


def test_model_threshold_maps_onto_agent_threshold():
    from scoring.trained_score import to_agent_scale
    assert to_agent_scale(0.66, 0.66, 0.75) == pytest.approx(0.75)  # model's pass line = agent's pass line
    assert to_agent_scale(0.0, 0.66, 0.75) == 0.0 and to_agent_scale(1.0, 0.66, 0.75) == pytest.approx(1.0)
    assert to_agent_scale(0.65, 0.66, 0.75) < 0.75 <= to_agent_scale(0.67, 0.66, 0.75)


def test_cooling_models_are_still_tried_when_nothing_else_is_left(monkeypatch):
    from agent import generator
    from shared import config
    monkeypatch.setattr(config, "MOCK_MODE", False)
    monkeypatch.setattr(config, "GEMINI_MODELS", ["a", "b"])
    monkeypatch.setattr(generator, "_out_of_quota", set())
    now = time.time()
    monkeypatch.setattr(generator, "_cooling", {"a": now + 500, "b": now + 100})
    calls = []
    monkeypatch.setattr(generator, "_gemini", lambda t, i, m: calls.append(m) or ("<html>ok</html>", 1))
    assert generator.generate("p", _png(10, 10))["model_used"] == "b"  # its cool-down ends first
    assert calls == ["b"] and "b" not in generator._cooling             # it worked -> no longer cooling
