"""FastAPI backend:  POST /builds  ->  GET /builds/{id}  ->  GET /apps/{id}  (+ /qr, /metrics)"""
import logging
import os
import time
import uuid

from fastapi import BackgroundTasks, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from agent.build import build
from app import metrics
from app.deploy import deploy_app, load_app, qr_png
from monitoring.drift import DriftMonitor, sketch_stats
from ops.canary import pick_prompt_version, record_result

log = logging.getLogger("api")
app = FastAPI(title="SketchOps API")
JOBS: dict = {}  # in-memory; fine for a course project
SHOTS: dict = {}  # job_id -> PNG of the best round
ROUND_SHOTS: dict = {}  # job_id -> {round: PNG}, for the attempts timeline (at most MAX_ROUNDS per build)
monitor = DriftMonitor.load()  # compares live requests with the training reference (monitoring/reference.json)


@app.middleware("http")
async def track_requests(request: Request, call_next):
    """Request count by status and latency by endpoint -> Prometheus (error rate = 5xx share)."""
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        path = getattr(request.scope.get("route"), "path", "unmatched")
        if path != "/metrics":
            metrics.HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
            metrics.HTTP_LATENCY.labels(path).observe(time.perf_counter() - start)


def _observe(sketch: bytes, explanation: dict = None):
    """Feed one request into the drift monitor: the sketch photo's stats + what the scorer saw and said."""
    values = {}
    try:
        values.update(sketch_stats(sketch))
    except Exception:
        log.warning("could not read sketch stats")
    if explanation and "probability" in explanation:
        values["probability"] = explanation["probability"]
        values.update(explanation.get("features") or {})
        if "model_version" in explanation:
            metrics.MODEL_VERSION.set(explanation["model_version"])
    monitor.observe(values)


def _explain(sketch: bytes, screenshot: bytes) -> dict:  # a function of its own so tests can replace it
    from scoring.trained_score import explain
    return explain(sketch, screenshot)


def _load_scorer():
    from scoring import trained_score
    trained_score._cache.clear()  # forget the old champion; the next request loads the current @champion
    return int(trained_score.load()["version"])


def _progress(job_id: str):
    """Callback for build(): keeps the job record up to date while the agent works (what the UI polls)."""
    job = JOBS[job_id]

    def on_progress(event: str, data: dict):
        t = round(time.time() - job["started_at"], 1)
        n = data.get("round", job.get("_round", 1))
        line = None  # what this step adds to the activity feed
        if event == "round_start":
            job["_skipped"] = []  # AI models that failed during this round
            job["_round"], job["_fixing"] = n, data["fixing"]
            job["stage"] = "fix" if data["fixing"] else "write"
            job["activity"] = (f"Round {n}: fixing the page using the scorer's feedback" if data["fixing"]
                               else "Round 1: the AI is writing the page from your sketch")
            line = job["activity"]
        elif event == "model_try":
            line = f"Round {n}: asking {data['model']} to {'fix' if job.get('_fixing') else 'write'} the page"
        elif event == "model_failed":
            job.setdefault("_skipped", []).append(f"{data['model']} {data['why']}")
            job["activity"] = f"AI model {data['model']} {data['why']}, switching to the next one"
            line = job["activity"]
        elif event == "render_start":
            job["stage"] = "render"
            job["activity"] = f"Round {n}: rendering the page in a browser and taking a screenshot"
            line = job["activity"]
        elif event == "score_start":
            job["stage"] = "score"
            job["activity"] = f"Round {n}: the scorer compares the screenshot with your sketch"
            line = job["activity"]
        elif event == "round_done":
            job["stage"] = "decide"
            job["rounds"] = data["round"]
            job.setdefault("scores", []).append(round(data["score"], 4))
            if data.get("screenshot"):
                SHOTS[job_id] = data["screenshot"]  # latest round, so the UI can show it before the build ends
                ROUND_SHOTS.setdefault(job_id, {})[data["round"]] = data["screenshot"]
                job["shot_round"] = data["round"]
            decision = data.get("stop_reason") or "retry"  # retry / accepted / timeout / max_rounds / ...
            job.setdefault("attempts", []).append({
                "round": data["round"], "score": round(data["score"], 4), "model": data.get("model", ""),
                "decision": decision, "skipped_models": job.pop("_skipped", []),
                "has_screenshot": bool(data.get("screenshot"))})
            job["activity"] = f"Round {data['round']} scored {data['score']:.0%}"
            line = job["activity"] + {"retry": ": below the pass mark, the agent will fix it",
                                      "accepted": ": passed, page accepted"}.get(decision, ": stopping here")
        if line:
            job.setdefault("events", []).append({"t": t, "event": event, "round": n, "text": line})
    return on_progress


def run_job(job_id: str, sketch: bytes):
    JOBS[job_id].update(status="running", started_at=time.time(), activity="Starting", scores=[], events=[],
                        attempts=[])
    version = pick_prompt_version()
    JOBS[job_id]["prompt_version"] = version
    try:
        res = build(sketch, version, explain=True, on_progress=_progress(job_id))
    except Exception as e:
        log.exception("build crashed")
        res = dict(success=False, rounds=0, latency_s=0, api_calls=0, error=str(e), score=0.0)
    for k in ("_skipped", "_round", "_fixing"):  # working notes of on_progress, not part of the record
        JOBS[job_id].pop(k, None)
    JOBS[job_id]["stage"] = "done"
    metrics.record(res)
    shot = res.pop("screenshot", None)  # bytes: keep out of the JSON job record
    if shot:
        SHOTS[job_id] = shot  # the best round replaces the live preview
        JOBS[job_id]["shot_round"] = res.get("best_round")
    _observe(sketch, res.get("explanation"))
    record_result(version, bool(res.get("success")))
    job = JOBS[job_id]
    job.update({k: v for k, v in res.items() if k != "html"})
    if res.get("success"):
        job["url"] = deploy_app(job_id, res["html"])
        job["status"] = "done"
    else:
        # keep best attempt viewable even if below threshold
        if res.get("html"):
            job["url"] = deploy_app(job_id, res["html"])
        job["status"] = "failed"


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/status")
def status():
    """Small system summary for the UI sidebar: champion model, drift monitor verdict, builds so far."""
    try:
        from scoring import trained_score
        version = trained_score._cache.get("version")  # only if already loaded: never block the UI on MLflow
    except Exception:
        version = None
    d = monitor.status()
    counts = {}
    for j in JOBS.values():
        counts[j.get("status", "?")] = counts.get(j.get("status", "?"), 0) + 1
    return {"model_version": int(version) if version else None,
            "drift": {"enabled": d["enabled"], "detected": d["detected"],
                      "samples": max((v["n"] for v in d["variables"].values()), default=0),
                      "needed": d["min_samples"]},
            "builds": counts}


@app.post("/builds")
async def create_build(background: BackgroundTasks, file: UploadFile = File(...)):
    data = await file.read()
    if not data or len(data) > 10_000_000:
        raise HTTPException(400, "Upload an image under 10 MB")
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {"status": "queued"}
    background.add_task(run_job, job_id, data)
    return {"job_id": job_id}


@app.get("/builds/{job_id}")
def get_build(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    return JOBS[job_id]


@app.get("/apps/{job_id}", response_class=HTMLResponse)
def serve_app(job_id: str):
    html = load_app(job_id)
    if html is None:
        raise HTTPException(404, "app not found")
    return html


@app.post("/score")
async def score_pair(sketch: UploadFile = File(...), screenshot: UploadFile = File(...)):
    """Serve the registered scorer directly: (sketch, page screenshot) -> pass probability + SHAP explanation."""
    s, shot = await sketch.read(), await screenshot.read()
    if not s or not shot or len(s) > 10_000_000 or len(shot) > 10_000_000:
        raise HTTPException(400, "Upload two images under 10 MB")
    try:
        out = await run_in_threadpool(_explain, s, shot)
    except OSError:  # PIL: not an image
        raise HTTPException(400, "Both files must be images")
    except Exception as e:
        log.exception("scoring failed")
        raise HTTPException(500, f"scoring failed: {e}")
    _observe(s, out)
    return out


@app.get("/drift")
def drift():
    """The drift monitor's verdict per variable (what the retraining loop polls)."""
    return monitor.status()


@app.post("/admin/reload")
def reload_model(x_admin_token: str = Header(default=None)):
    """After a promotion or rollback: load the current @champion and start the drift window afresh."""
    need = os.getenv("ADMIN_TOKEN")
    if need and x_admin_token != need:
        raise HTTPException(403, "forbidden")
    monitor.reload()
    try:
        version = _load_scorer()
        metrics.MODEL_VERSION.set(version)
    except Exception as e:  # e.g. mock mode: no registry
        log.warning("could not load the champion: %s", e)
        version = None
    return {"reloaded": True, "model_version": version}


@app.get("/builds/{job_id}/screenshot")
def get_screenshot(job_id: str):
    if job_id not in SHOTS:
        raise HTTPException(404, "no screenshot")
    return Response(SHOTS[job_id], media_type="image/png")


@app.get("/builds/{job_id}/rounds/{round_no}/screenshot")
def get_round_screenshot(job_id: str, round_no: int):
    """The screenshot of one attempt (the attempts timeline in the UI)."""
    shot = ROUND_SHOTS.get(job_id, {}).get(round_no)
    if shot is None:
        raise HTTPException(404, "no screenshot for this round")
    return Response(shot, media_type="image/png")


@app.get("/builds/{job_id}/qr")
def get_qr(job_id: str):
    job = JOBS.get(job_id)
    if not job or "url" not in job:
        raise HTTPException(404, "no app yet")
    return Response(qr_png(job["url"]), media_type="image/png")


@app.get("/metrics")
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
