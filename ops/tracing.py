"""Langfuse tracing helpers (v2 SDK). Silently becomes log-only if Langfuse isn't configured."""
import logging
import os
import uuid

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
            lf.trace(id=trace_id, name="sketch-build", metadata={"prompt_version": prompt_version})
        except Exception as e:
            log.warning("trace failed: %s", e)
    return trace_id


def trace_round(trace_id: str, round_no: int, prompt_version: str, model: str, html: str,
                score: float, latency_s: float, api_calls: int = 0, screenshot_bytes: int = 0, **extra):
    log.info("round %s score=%.2f model=%s %.1fs", round_no, score, model, latency_s)
    lf = _lf()
    if lf:
        try:
            lf.span(trace_id=trace_id, name=f"round-{round_no}",
                    input={"prompt_version": prompt_version, "model": model},
                    output={"score": score, "html_chars": len(html)},
                    metadata={"latency_s": latency_s, "api_calls": api_calls,
                              "screenshot_bytes": screenshot_bytes, **extra})
            lf.score(trace_id=trace_id, name="round_score", value=score)
        except Exception as e:
            log.warning("trace_round failed: %s", e)


def end_trace(trace_id: str, output: dict):
    lf = _lf()
    if lf:
        try:
            lf.trace(id=trace_id, output=output)
            lf.flush()
        except Exception as e:
            log.warning("end_trace failed: %s", e)
