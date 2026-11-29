from prometheus_client import Counter, Histogram

BUILDS = Counter("sketchops_builds_total", "Finished builds", ["status"])  # success | failed
LATENCY = Histogram("sketchops_build_latency_seconds", "Build latency",
                    buckets=(5, 10, 20, 30, 45, 60, 90, 120, 180, 300))
ROUNDS = Histogram("sketchops_build_rounds", "Rounds per build", buckets=(1, 2, 3, 4, 5, 6))
API_CALLS = Counter("sketchops_api_calls_total", "LLM API calls")
FALLBACKS = Counter("sketchops_fallback_total", "Builds that used the Groq fallback")


def record(result: dict):
    BUILDS.labels("success" if result.get("success") else "failed").inc()
    LATENCY.observe(result.get("latency_s", 0))
    ROUNDS.observe(result.get("rounds", 0))
    API_CALLS.inc(result.get("api_calls", 0))
    if result.get("fallback_used"):
        FALLBACKS.inc()
