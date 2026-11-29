import asyncio
import time

from fastapi.testclient import TestClient

from apps.api.main import app
from tokenos.agent.runner import execute_run
from tokenos.envs.commerce.tasks import TASKS
from tokenos.llm.mock import MockLLM
from tokenos.models import BudgetConfig, LLMRequest, LLMResponse, RunRequest, Usage
from tokenos.storage.db import Store

SAMPLE = list(TASKS)[:7]  # one task of each intent


def run(task_id: str, mode: str, **kw):
    return asyncio.run(execute_run(RunRequest(task_id=task_id, mode=mode, **kw), store=Store()))


def test_both_modes_solve_one_task_of_each_intent():
    for tid in SAMPLE:
        for mode in ("baseline", "tokenos"):
            r = run(tid, mode)
            assert r.success, (tid, mode, r.status, r.final_text, r.eval_reason, r.error)


def test_tokenos_uses_fewer_tokens_than_baseline():
    b = sum(run(t, "baseline").usage.total_tokens for t in SAMPLE)
    t = sum(run(t, "tokenos").usage.total_tokens for t in SAMPLE)
    assert t < b


def test_run_is_persisted_with_telemetry_and_artifacts():
    store = Store()
    r = asyncio.run(execute_run(RunRequest(task_id=SAMPLE[0], mode="tokenos"), store=store))
    row = store.get_run(r.run_id)
    assert row["status"] == "completed" and row["success"] is True
    assert row["controller_version"] and row["git_commit"]
    usage = store.get_usage(r.run_id)
    assert len(usage) == r.llm_calls and all(u["breakdown"]["tool_schema"] > 0 for u in usage)
    types = {e["type"] for e in store.get_events(r.run_id)}
    assert {"allocation", "tool_selection", "tool_call"} <= types


def test_per_task_budget_stops_the_run():
    r = run(SAMPLE[0], "tokenos", budget=BudgetConfig(per_call_cap=6000, per_task_budget=1500))
    assert r.status == "budget_exhausted" and not r.success


class TruncateOnce(MockLLM):
    calls = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        TruncateOnce.calls += 1
        if TruncateOnce.calls == 1:
            return LLMResponse(incomplete=True, usage=Usage(input_tokens=100, output_tokens=request.max_output_tokens))
        return await super().generate(request)


def test_truncation_guard_retries_once_and_counts_cost():
    store = Store()
    r = asyncio.run(execute_run(RunRequest(task_id=SAMPLE[0], mode="tokenos"), store=store, llm=TruncateOnce()))
    assert r.success
    usage = store.get_usage(r.run_id)
    assert usage[0]["retry"] is False and usage[1]["retry"] is True
    assert any(e["type"] == "truncation_retry" for e in store.get_events(r.run_id))


def test_api_end_to_end_inline_execution():
    client = TestClient(app)
    assert client.get("/healthz").json()["status"] == "ok"
    created = client.post("/v1/runs", json={"task_id": SAMPLE[1], "mode": "tokenos"})
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    for _ in range(50):
        body = client.get(f"/v1/runs/{run_id}").json()
        if body["status"] not in ("queued", "running"):
            break
        time.sleep(0.1)
    assert body["status"] == "completed" and body["success"] is True
    ev = client.get(f"/v1/runs/{run_id}/events").json()
    assert ev["usage"] and ev["events"]
    assert client.post("/v1/runs", json={"task_id": "nope"}).status_code == 404
