"""TokenOS HTTP API."""

from __future__ import annotations

from fastapi import BackgroundTasks, FastAPI, HTTPException
from sqlalchemy import text

from tokenos import CONTROLLER_VERSION, __version__
from tokenos.agent.runner import execute_run
from tokenos.config import get_settings
from tokenos.envs.tasks import TASKS
from tokenos.models import RunRequest
from tokenos.storage.db import Store

app = FastAPI(title="TokenOS", version=__version__)


def store() -> Store:
    return Store()


@app.get("/healthz")
def healthz() -> dict:
    checks = {"database": "ok"}
    try:
        with store().engine.connect() as c:
            c.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        checks["database"] = f"error: {exc}"
    if get_settings().redis_url:
        from tokenos.queue import get_redis

        try:
            get_redis().ping()
            checks["redis"] = "ok"
        except Exception as exc:  # noqa: BLE001
            checks["redis"] = f"error: {exc}"
    healthy = all(v == "ok" for v in checks.values())
    if not healthy:
        raise HTTPException(status_code=503, detail=checks)
    return {"status": "ok", "version": __version__, "controller": CONTROLLER_VERSION, **checks}


@app.get("/v1/tasks")
def list_tasks() -> list[dict]:
    return [{"task_id": t.task_id, "intent": t.intent, "prompt": t.prompt} for t in TASKS.values()]


@app.post("/v1/runs", status_code=202)
async def create_run(req: RunRequest, background: BackgroundTasks) -> dict:
    if req.task_id not in TASKS:
        raise HTTPException(status_code=404, detail=f"unknown task_id {req.task_id}")
    s = store()
    model = req.model or get_settings().default_model
    run_id = s.create_run(
        task_id=req.task_id,
        mode=req.mode,
        model=model,
        budget=req.budget.model_dump(),
        config={
            "catalog_size": req.catalog_size,
            "cache_key_strategy": get_settings().cache_key_strategy,
            "embedder": get_settings().embedder,
        },
    )
    if get_settings().redis_url:
        from tokenos.queue import enqueue

        enqueue(run_id, req)
    else:
        background.add_task(execute_run, req, store=s, run_id=run_id)
    return {"run_id": run_id, "status": "queued", "mode": req.mode, "model": model}


@app.get("/v1/runs/{run_id}")
def get_run(run_id: str) -> dict:
    row = store().get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="run not found")
    return row


@app.get("/v1/runs/{run_id}/events")
def get_run_events(run_id: str) -> dict:
    s = store()
    if s.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="run not found")
    return {"usage": s.get_usage(run_id), "events": s.get_events(run_id)}
