import logging
import uuid

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from agent.build import build
from app import metrics
from app.deploy import deploy_app, load_app, qr_png
from ops.canary import pick_prompt_version, record_result

log = logging.getLogger("api")
app = FastAPI(title="SketchOps API")
JOBS: dict = {} 
SHOTS: dict = {}  


def run_job(job_id: str, sketch: bytes):
    JOBS[job_id]["status"] = "running"
    version = pick_prompt_version()
    JOBS[job_id]["prompt_version"] = version
    try:
        res = build(sketch, version, explain=True)
    except Exception as e:
        log.exception("build crashed")
        res = dict(success=False, rounds=0, latency_s=0, api_calls=0, error=str(e), score=0.0)
    metrics.record(res)
    shot = res.pop("screenshot", None) 
    if shot:
        SHOTS[job_id] = shot
    record_result(version, bool(res.get("success")))
    job = JOBS[job_id]
    job.update({k: v for k, v in res.items() if k != "html"})
    if res.get("success"):
        job["url"] = deploy_app(job_id, res["html"])
        job["status"] = "done"
    else:
        if res.get("html"):
            job["url"] = deploy_app(job_id, res["html"])
        job["status"] = "failed"


@app.get("/health")
def health():
    return {"ok": True}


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

@app.get("/builds/{job_id}/screenshot")
def get_screenshot(job_id: str):
    if job_id not in SHOTS:
        raise HTTPException(404, "no screenshot")
    return Response(SHOTS[job_id], media_type="image/png")

@app.get("/builds/{job_id}/qr")
def get_qr(job_id: str):
    job = JOBS.get(job_id)
    if not job or "url" not in job:
        raise HTTPException(404, "no app yet")
    return Response(qr_png(job["url"]), media_type="image/png")


@app.get("/metrics")
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
