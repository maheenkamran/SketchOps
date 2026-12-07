"""LangGraph loop:  generate -> render -> score -> (accept | stop | generate again)"""
import logging
import time
from typing import Callable, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from agent.generator import generate
from agent.governance import Governance
from agent.tracing import trace_round
from sandbox.render import render
from shared import config

log = logging.getLogger("graph")


class State(TypedDict, total=False):
    html: str
    screenshot: Optional[bytes]
    score: float
    scores: List[float]
    round: int
    best_html: str
    best_score: float
    model_used: str
    api_calls: int
    tokens: int
    cost_usd: float  # paid-tier price of all model calls so far (models without a price add 0)
    fallback_used: bool
    stop_reason: str
    history: List[dict]  # one entry per round (html, screenshot, score...) - used to build the D1 dataset
    step: dict  # this round's write/render/score details (times, exact prompt, tokens), sent to the tracer


def run_agent(sketch: bytes, prompts: dict, score_fn: Callable[[bytes, bytes], float],
              trace_id: str, prompt_version: str, on_progress: Optional[Callable] = None) -> State:
    """on_progress(event, data), if given, is called as the loop advances: round_start, model_try, model_failed,
    render_start, score_start, round_done (with score and screenshot). Used by the API to show live progress; errors in it are ignored."""
    t0 = time.time()

    def tell(event, data):
        if on_progress:
            try:
                on_progress(event, data)
            except Exception as e:
                log.warning("progress callback failed: %s", e)
    gov = Governance(config.MAX_ROUNDS, config.MIN_IMPROVEMENT, config.BUILD_TIMEOUT_S)
    timing = {"round_start": t0}

    def n_generate(s: State):
        timing["round_start"] = time.time()
        tell("round_start", {"round": s.get("round", 0) + 1, "fixing": s.get("round", 0) > 0})
        if s.get("round", 0) == 0:
            kind, prompt, prev, shot = "generate", prompts["generate"], None, None
        else:
            kind, prompt = "fix", prompts["fix"].replace("{score}", f"{s['score']:.2f}")
            prev, shot = s["html"], s.get("screenshot")
        t = time.time()
        r = generate(prompt, sketch, prev, shot, on_event=tell)
        step = {"generate": dict(kind=kind, start=t, end=time.time(), prompt=r.get("prompt_sent", prompt),
                                 images=r.get("images", []), usage=r.get("usage", {}), cost=r.get("cost"),
                                 models_failed=r.get("models_failed", []))}
        return {"html": r["html"], "model_used": r["model_used"], "step": step,
                "api_calls": s.get("api_calls", 0) + r["api_calls"],
                "tokens": s.get("tokens", 0) + r.get("tokens", 0),
                "cost_usd": s.get("cost_usd", 0.0) + r.get("cost_usd", 0.0),
                "fallback_used": s.get("fallback_used", False) or r["fallback_used"]}

    def n_render(s: State):
        tell("render_start", {"round": s.get("round", 0) + 1})
        t, shot, err = time.time(), None, ""
        try:
            shot = render(s["html"])
        except Exception as e:
            log.warning("render failed: %s", e)
            err = str(e)[:200]
        return {"screenshot": shot, "step": {**s.get("step", {}), "render": dict(start=t, end=time.time(), error=err)}}

    def n_score(s: State):
        tell("score_start", {"round": s.get("round", 0) + 1})
        t_score = time.time()
        shot = s.get("screenshot")
        sc = 0.0
        if shot:
            try:
                sc = float(score_fn(sketch, shot))
            except Exception as e:
                log.warning("scorer failed: %s", e)
        scores = s.get("scores", []) + [sc]
        rounds = s.get("round", 0) + 1
        round_latency = time.time() - timing["round_start"]
        history = s.get("history", []) + [dict(
            round=rounds, html=s["html"], screenshot=shot, score=sc,
            model_used=s.get("model_used", ""), latency_s=round(round_latency, 3))]
        out = {"score": sc, "scores": scores, "round": rounds, "history": history}
        if sc > s.get("best_score", -1.0):
            out.update(best_score=sc, best_html=s["html"])
        if sc >= config.SCORE_THRESHOLD:
            out["stop_reason"] = "accepted"
        else:
            out["stop_reason"] = gov.should_stop(rounds, scores, time.time() - t0) or ""
        tell("round_done", {"round": rounds, "score": sc, "model": s.get("model_used", ""),
                            "screenshot": shot, "stop_reason": out["stop_reason"]})
        step = {**s.get("step", {}), "score": dict(start=t_score, end=time.time(), threshold=config.SCORE_THRESHOLD,
                                                    decision=out["stop_reason"] or "fix again")}
        trace_round(trace_id=trace_id, round_no=rounds, prompt_version=prompt_version,
                    model=s.get("model_used", ""), html=s["html"], score=sc,
                    latency_s=round_latency,
                    api_calls=s.get("api_calls", 0), screenshot_bytes=len(shot or b""), steps=step)
        return out

    def route(s: State):
        return END if s.get("stop_reason") else "generate"

    g = StateGraph(State)
    g.add_node("generate", n_generate)
    g.add_node("render", n_render)
    g.add_node("score", n_score)
    g.set_entry_point("generate")
    g.add_edge("generate", "render")
    g.add_edge("render", "score")
    g.add_conditional_edges("score", route, {END: END, "generate": "generate"})
    app = g.compile()
    return app.invoke({"round": 0, "scores": [], "api_calls": 0, "tokens": 0, "cost_usd": 0.0, "history": [],
                       "best_score": -1.0},
                      config={"recursion_limit": 4 * config.MAX_ROUNDS + 10})
