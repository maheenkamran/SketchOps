"""Live progress: the agent reports each round, the API keeps it in the job record, /status summarises the system."""
from fastapi.testclient import TestClient


def test_agent_reports_each_round():
    from agent.build import build
    events = []
    r = build(b"fake-sketch", "v1", on_progress=lambda e, d: events.append((e, d)))
    names = [e for e, _ in events]
    assert names.count("round_start") == names.count("round_done") == r["rounds"]
    done = [d for e, d in events if e == "round_done"]
    assert [d["round"] for d in done] == list(range(1, r["rounds"] + 1))
    assert all("score" in d and "screenshot" in d for d in done)
    # every round goes write -> render -> score -> done, so the UI's loop diagram follows the real steps
    steps = [e for e in names if e in ("round_start", "render_start", "score_start", "round_done")]
    assert steps == ["round_start", "render_start", "score_start", "round_done"] * r["rounds"]


def test_a_broken_progress_callback_does_not_break_the_build():
    from agent.build import build

    def boom(event, data):
        raise RuntimeError("UI went away")

    assert build(b"fake-sketch", "v1", on_progress=boom)["rounds"] >= 1


def test_api_job_shows_progress_and_status(monkeypatch):
    from app import api
    monkeypatch.setattr(api, "deploy_app", lambda job_id, html: f"http://localhost:8000/apps/{job_id}")
    api.JOBS.clear()
    api.JOBS["j1"] = {"status": "queued"}
    api.run_job("j1", b"fake-sketch")
    job = api.JOBS["j1"]
    assert job["status"] in ("done", "failed")
    assert len(job["scores"]) == job["rounds"] and job["events"] and job["activity"]
    assert any(e["event"] == "round_done" for e in job["events"])
    assert job["stage"] == "done" and not any(k.startswith("_") for k in job)
    assert {"render_start", "score_start"} <= {e["event"] for e in job["events"]}

    s = TestClient(api.app).get("/status").json()
    assert s["builds"] == {job["status"]: 1}
    assert set(s["drift"]) == {"enabled", "detected", "samples", "needed"}


def test_api_keeps_every_attempt_with_its_screenshot(monkeypatch):
    from app import api
    monkeypatch.setattr(api, "deploy_app", lambda job_id, html: f"http://localhost:8000/apps/{job_id}")
    api.JOBS.clear()
    api.JOBS["j2"] = {"status": "queued"}
    api.run_job("j2", b"fake-sketch")
    job = api.JOBS["j2"]
    assert [a["round"] for a in job["attempts"]] == list(range(1, job["rounds"] + 1))
    assert all(a["decision"] for a in job["attempts"]) and "_skipped" not in job
    # the last attempt says why the agent stopped; earlier ones say it went on
    assert job["attempts"][-1]["decision"] == (job.get("stop_reason") or "retry")
    assert all(a["decision"] == "retry" for a in job["attempts"][:-1])

    client = TestClient(api.app)
    for a in job["attempts"]:
        r = client.get(f"/builds/j2/rounds/{a['round']}/screenshot")
        assert r.status_code == (200 if a["has_screenshot"] else 404)
    assert client.get(f"/builds/j2/rounds/{job['rounds'] + 1}/screenshot").status_code == 404
