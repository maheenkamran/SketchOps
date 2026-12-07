"""Langfuse tracing: each round becomes a span with the model call (exact prompt, HTML, tokens), render and score."""


class _Obs:
    def __init__(self, log, kind, **kw):
        self.log, self.kind, self.kw = log, kind, kw
        log.append((kind, kw))

    def span(self, **kw):
        return _Obs(self.log, "child_span", **kw)

    def generation(self, **kw):
        return _Obs(self.log, "child_generation", **kw)


class _FakeLangfuse:
    def __init__(self):
        self.log = []

    def span(self, **kw):
        return _Obs(self.log, "span", **kw)

    def score(self, **kw):
        self.log.append(("score", kw))


def test_agent_passes_each_steps_details_to_the_tracer(monkeypatch):
    from agent import build as build_mod, graph
    seen = []
    monkeypatch.setattr(graph, "trace_round", lambda **kw: seen.append(kw))
    r = build_mod.build(b"fake-sketch", "v1")
    assert len(seen) == r["rounds"]
    for i, kw in enumerate(seen):
        st = kw["steps"]
        assert st["generate"]["kind"] == ("generate" if i == 0 else "fix")
        assert st["generate"]["prompt"] and st["generate"]["start"] <= st["generate"]["end"]
        assert st["render"]["start"] <= st["render"]["end"] <= st["score"]["end"]
        assert st["score"]["decision"]


def test_round_becomes_a_span_with_three_steps(monkeypatch):
    from ops import tracing
    fake = _FakeLangfuse()
    monkeypatch.setattr(tracing, "_lf", lambda: fake)
    steps = {"generate": dict(kind="fix", start=1.0, end=5.0, prompt="fix this page", images=["sketch"],
                              usage={"input": 100, "output": 50, "total": 150}, models_failed=["a: busy right now"]),
             "render": dict(start=5.0, end=6.0, error=""),
             "score": dict(start=6.0, end=7.0, threshold=0.75, decision="accepted")}
    tracing.trace_round(trace_id="t1", round_no=2, prompt_version="v2", model="m", html="<html>x</html>",
                        score=0.9, latency_s=6.0, steps=steps)
    kinds = [k for k, _ in fake.log]
    assert kinds == ["span", "child_generation", "child_span", "child_span", "score"]
    gen = fake.log[1][1]
    assert gen["name"] == "fix" and gen["input"] == "fix this page" and gen["output"] == "<html>x</html>"
    assert gen["usage"]["total"] == 150 and gen["level"] == "WARNING"
    assert [kw["name"] for _, kw in fake.log[2:4]] == ["render", "score"]
    assert fake.log[3][1]["output"]["decision"] == "accepted"


def test_a_langfuse_error_never_breaks_a_build(monkeypatch):
    from ops import tracing

    class Broken:
        def span(self, **kw):
            raise RuntimeError("Langfuse down")

    monkeypatch.setattr(tracing, "_lf", lambda: Broken())
    tracing.trace_round(trace_id="t", round_no=1, prompt_version="v2", model="m", html="", score=0.1, latency_s=1)


def test_build_end_adds_build_level_scores(monkeypatch):
    from ops import tracing
    fake = _FakeLangfuse()
    fake.trace = lambda **kw: fake.log.append(("trace", kw))
    fake.flush = lambda: None
    monkeypatch.setattr(tracing, "_lf", lambda: fake)
    tracing.end_trace("t1", {"score": 0.86, "success": True, "rounds": 2, "stop_reason": "accepted"})
    scores = {kw["name"]: kw for k, kw in fake.log if k == "score"}
    assert scores["build_score"]["value"] == 0.86
    assert scores["success"]["value"] == 1.0 and scores["success"]["data_type"] == "BOOLEAN"
    assert scores["rounds"]["value"] == 2.0 and scores["rounds"]["comment"] == "accepted"


def test_cost_uses_the_price_table_and_counts_thinking_as_output(monkeypatch):
    from agent import generator
    from shared import config
    monkeypatch.setattr(config, "GEMINI_PRICES", {"m": (1.0, 10.0)})
    c = generator.cost("m", {"input": 1_000_000, "output": 500_000})
    assert c == {"input": 1.0, "output": 5.0, "total": 6.0}
    assert generator.cost("unknown-model", {"input": 5, "output": 5}) is None

    class U:  # what Gemini reports: thinking tokens are separate from the answer tokens
        prompt_token_count, candidates_token_count, thoughts_token_count, total_token_count = 100, 40, 60, 200

    class R:
        text, usage_metadata = "<html></html>", U()

    class Models:
        def generate_content(self, **kw):
            return R()

    class Client:
        def __init__(self, **kw):
            self.models = Models()

    import google.genai
    monkeypatch.setattr(google.genai, "Client", Client)
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    _, usage = generator._gemini("p", [], "m")
    assert usage == {"input": 100, "output": 100, "thinking": 60, "total": 200}


def test_build_result_has_tokens_and_cost():
    from agent.build import build
    r = build(b"fake-sketch", "v1")
    assert r["tokens"] == 0 and r["cost_usd"] == 0.0  # mock model: no tokens, no price
