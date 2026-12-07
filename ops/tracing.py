"""Langfuse tracing helpers (v2 SDK). Silently becomes log-only if Langfuse isn't configured."""
import logging
import os
import uuid
from datetime import datetime, timezone

log = logging.getLogger("tracing")
_client = None


def _lf():
    global _client
    if _client is None and os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse import Langfuse

            _client = Langfuse(host=os.getenv("LANGFUSE_HOST", "http://localhost:3001"))
        except Exception as e:
            log.warning("Langfuse unavailable: %s", e)
    return _client


def start_trace(prompt_version: str) -> str:
    trace_id = uuid.uuid4().hex
    lf = _lf()
    if lf:
        try:
            lf.trace(id=trace_id, name="sketch-build", metadata={"prompt_version": prompt_version},
                     tags=[f"prompt-{prompt_version}"])  # filter traces and scores by prompt version
        except Exception as e:
            log.warning("trace failed: %s", e)
    return trace_id


def _dt(t):
    return datetime.fromtimestamp(t, tz=timezone.utc) if t else None


def _prompt_client(version: str, kind: str):
    try:
        from ops.prompts import prompt_client

        return prompt_client(version, kind)
    except Exception:
        return None


def trace_round(trace_id: str, round_no: int, prompt_version: str, model: str, html: str,
                score: float, latency_s: float, api_calls: int = 0, screenshot_bytes: int = 0,
                steps: dict = None, **extra):
    """One round = a "round-N" span holding three steps: the model call (generate on round 1, fix after that, with
    the exact prompt sent, the HTML returned, tokens and a link to the Langfuse prompt version), render and score.
    steps comes from agent/graph.py: {"generate": {...}, "render": {...}, "score": {...}}."""
    log.info("round %s score=%.2f model=%s %.1fs", round_no, score, model, latency_s)
    lf = _lf()
    if not lf:
        return
    steps = steps or {}
    gen, ren, sc = steps.get("generate") or {}, steps.get("render") or {}, steps.get("score") or {}
    try:
        rnd = lf.span(trace_id=trace_id, name=f"round-{round_no}",
                      start_time=_dt(gen.get("start")), end_time=_dt(sc.get("end")),
                      input={"prompt_version": prompt_version, "model": model,
                             "step": gen.get("kind", "generate" if round_no == 1 else "fix")},
                      output={"score": score, "decision": sc.get("decision", "")},
                      metadata={"latency_s": latency_s, "api_calls": api_calls,
                                "screenshot_bytes": screenshot_bytes, **extra})
        if gen:
            usage = gen.get("usage") or {}
            price = gen.get("cost") or {}  # empty -> Langfuse shows tokens without a cost
            failed = gen.get("models_failed") or []
            rnd.generation(name=gen["kind"], model=model, start_time=_dt(gen["start"]), end_time=_dt(gen["end"]),
                           input=gen.get("prompt", ""), output=html,
                           usage={"input": usage.get("input", 0), "output": usage.get("output", 0),
                                  "total": usage.get("total", 0), "unit": "TOKENS",
                                  "input_cost": price.get("input"), "output_cost": price.get("output"),
                                  "total_cost": price.get("total")},
                           prompt=_prompt_client(prompt_version, gen["kind"]),
                           metadata={"prompt_version": prompt_version, "images_sent": gen.get("images", []),
                                     "thinking_tokens": usage.get("thinking", 0),
                                     "cost_note": "paid-tier list price; the free tier is $0" if price else
                                                  "no price set for this model",
                                     "models_failed_first": failed},
                           level="WARNING" if failed else "DEFAULT",
                           status_message=("fell back after: " + "; ".join(failed)) if failed else None)
        if ren:
            rnd.span(name="render", start_time=_dt(ren["start"]), end_time=_dt(ren["end"]),
                     output={"screenshot_bytes": screenshot_bytes},
                     level="ERROR" if ren.get("error") else "DEFAULT", status_message=ren.get("error") or None)
        if sc:
            rnd.span(name="score", start_time=_dt(sc["start"]), end_time=_dt(sc["end"]),
                     output={"score": round(score, 4), "pass_mark": sc.get("threshold"),
                             "decision": sc.get("decision", "")})
        lf.score(trace_id=trace_id, name="round_score", value=score)
    except Exception as e:
        log.warning("trace_round failed: %s", e)


def end_trace(trace_id: str, output: dict):
    """Saves the build result and adds build-level scores, so the Langfuse dashboard can filter and average them:
    build_score (best page), success (passed the pass mark or not), rounds (attempts used), tokens and cost_usd."""
    lf = _lf()
    if not lf:
        return
    try:
        lf.trace(id=trace_id, output=output)
        why = output.get("stop_reason") or ""
        if "score" in output:
            lf.score(trace_id=trace_id, name="build_score", value=float(output["score"]), data_type="NUMERIC",
                     comment=f"best of {output.get('rounds', '?')} rounds")
        if "success" in output:
            lf.score(trace_id=trace_id, name="success", value=1.0 if output["success"] else 0.0,
                     data_type="BOOLEAN", comment=why or None)
        if "tokens" in output:
            lf.score(trace_id=trace_id, name="tokens", value=float(output["tokens"]), data_type="NUMERIC",
                     comment="all model calls in this build")
        if "cost_usd" in output:
            lf.score(trace_id=trace_id, name="cost_usd", value=float(output["cost_usd"]), data_type="NUMERIC",
                     comment="paid-tier list price; the free tier is $0")
        if "rounds" in output:
            lf.score(trace_id=trace_id, name="rounds", value=float(output["rounds"]), data_type="NUMERIC",
                     comment=why or None)
    except Exception as e:
        log.warning("end_trace failed: %s", e)
    finally:
        try:
            lf.flush()
        except Exception:
            pass
