import time

from agent.graph import run_agent
from ops.prompts import get_prompt
from agent.tracing import end_trace, start_trace
from shared import config


def _score_fn():
    if config.MOCK_MODE or config.SCORER == "placeholder":
        from agent.placeholder_score import score
    elif config.SCORER == "handtuned":
        from scoring.score import score
    elif config.SCORER == "trained":
        from scoring.trained_score import score
    else:
        raise ValueError(f"unknown SCORER {config.SCORER!r}; use trained, handtuned or placeholder")
    return score


def build(sketch: bytes, prompt_version: str = None, explain: bool = False, on_progress=None) -> dict:
    prompt_version = prompt_version or config.STABLE_PROMPT_VERSION
    t0 = time.time()
    prompts = get_prompt(prompt_version)
    trace_id = start_trace(prompt_version)
    st = run_agent(sketch, prompts, _score_fn(), trace_id, prompt_version, on_progress=on_progress)
    best = max(st.get("best_score", 0.0), 0.0)
    result = dict(
        html=st.get("best_html", st.get("html", "")),
        score=best,
        success=best >= config.SCORE_THRESHOLD,
        rounds=st.get("round", 0),
        latency_s=round(time.time() - t0, 3),
        api_calls=st.get("api_calls", 0),
        tokens=st.get("tokens", 0),
        cost_usd=round(st.get("cost_usd", 0.0), 6),
        model_used=st.get("model_used", ""),
        fallback_used=st.get("fallback_used", False),
        stop_reason=st.get("stop_reason", ""),
        trace_id=trace_id,
    )
    end_trace(trace_id, {k: v for k, v in result.items() if k != "html"})

    if explain: 
        result["scores"] = [round(x, 4) for x in st.get("scores", [])]
        result["threshold"] = config.SCORE_THRESHOLD
        top = max(st.get("history", []), key=lambda h: h["score"], default=None)
        if top and top.get("screenshot"):
            result["screenshot"] = top["screenshot"]
            result["best_round"] = top["round"]
            if config.SCORER == "trained" and not config.MOCK_MODE:
                try:
                    from scoring.trained_score import explain as explain_score
                    result["explanation"] = explain_score(sketch, top["screenshot"])
                except Exception as e:
                    result["explanation"] = {"error": str(e)}
    return result