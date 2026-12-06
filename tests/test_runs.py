import asyncio
import csv
import time

from fastapi.testclient import TestClient

from apps.api.main import app
from tokenos.agent.runner import execute_run
from tokenos.envs.tasks import TASKS
from tokenos.eval.cli import main as eval_main
from tokenos.llm.mock import MockLLM
from tokenos.models import BudgetConfig, LLMRequest, LLMResponse, RunRequest, Usage
from tokenos.storage.db import Store

ONE_PER_INTENT = list({t.intent: t.task_id for t in reversed(list(TASKS.values()))}.values())


def run(task_id: str, mode: str, **kw):
    return asyncio.run(execute_run(RunRequest(task_id=task_id, mode=mode, **kw), store=Store()))


def test_every_intent_succeeds_in_every_mode():
    assert len(ONE_PER_INTENT) == 10
    for tid in ONE_PER_INTENT:
        for mode in ("baseline", "tokenos_lean", "tokenos"):
            r = run(tid, mode)
            assert r.success, (tid, mode, r.status, r.final_text, r.eval_reason, r.error)


def test_mock_runs_independent_lookups_in_parallel():
    r = run("reserve-C101", "tokenos")
    assert r.success and r.llm_calls == 3  # (customer + product) -> reserve -> answer, as Luna did


def test_tokenos_is_cheaper_than_baseline_at_100_tools():
    MockLLM.reset_cache()
    b = sum(run(t, "baseline", catalog_size=100).billed_cost_usd for t in ONE_PER_INTENT)
    t = sum(run(t, "tokenos", catalog_size=100).billed_cost_usd for t in ONE_PER_INTENT)
    assert t < b


def test_cache_aware_mode_beats_lean_mode_on_cost():
    MockLLM.reset_cache()
    lean = sum(run(t, "tokenos_lean").billed_cost_usd for t in ONE_PER_INTENT)
    aware = sum(run(t, "tokenos").billed_cost_usd for t in ONE_PER_INTENT)
    assert aware < lean


def test_run_is_persisted_with_config_and_cache_plan():
    store = Store()
    r = asyncio.run(execute_run(RunRequest(task_id="refund-C101", mode="tokenos", catalog_size=50), store=store))
    row = store.get_run(r.run_id)
    assert row["status"] == "completed" and row["success"] is True and row["catalog_size"] == 50
    assert row["config"]["cache_key_strategy"] == "prefix" and row["cache_strategy"] in ("lean", "fill", "core")
    types = {e["type"] for e in store.get_events(r.run_id)}
    assert {"allocation", "tool_selection", "cache_plan", "tool_call"} <= types
    usage = store.get_usage(r.run_id)
    assert len(usage) == r.llm_calls and all(u["breakdown"]["tool_schema"] > 0 for u in usage)


def test_per_task_budget_stops_tokenos_but_not_the_baseline():
    tight = BudgetConfig(per_call_cap=6000, per_task_budget=1500)
    assert run("refund-C101", "tokenos", budget=tight).status == "budget_exhausted"
    assert run("refund-C101", "baseline", budget=tight).success


class TruncateOnce(MockLLM):
    calls = 0

    async def generate(self, request: LLMRequest) -> LLMResponse:
        TruncateOnce.calls += 1
        if TruncateOnce.calls == 1:
            return LLMResponse(incomplete=True, usage=Usage(input_tokens=100, output_tokens=request.max_output_tokens))
        return await super().generate(request)


def test_truncation_guard_retries_once_and_counts_cost():
    store = Store()
    r = asyncio.run(execute_run(RunRequest(task_id="cancel-C101", mode="tokenos"), store=store, llm=TruncateOnce()))
    assert r.success
    usage = store.get_usage(r.run_id)
    assert usage[0]["retry"] is False and usage[1]["retry"] is True


def test_api_end_to_end_inline_execution():
    client = TestClient(app)
    assert client.get("/healthz").json()["status"] == "ok"
    created = client.post("/v1/runs", json={"task_id": "ticket-C101", "mode": "tokenos", "catalog_size": 100})
    assert created.status_code == 202
    run_id = created.json()["run_id"]
    for _ in range(50):
        body = client.get(f"/v1/runs/{run_id}").json()
        if body["status"] not in ("queued", "running"):
            break
        time.sleep(0.1)
    assert body["status"] == "completed" and body["success"] is True and body["catalog_size"] == 100
    assert client.get(f"/v1/runs/{run_id}/events").json()["events"]
    assert client.post("/v1/runs", json={"task_id": "nope"}).status_code == 404
    assert client.post("/v1/runs", json={"task_id": "ticket-C101", "catalog_size": 5}).status_code == 422


def test_eval_cli_sweep_writes_paired_summary(tmp_path):
    code = eval_main(
        [
            "--n",
            "4",
            "--catalog-sizes",
            "25,100",
            "--modes",
            "baseline,tokenos",
            "--no-store",
            "--out",
            str(tmp_path),
            "--label",
            "t",
            "--assert-smoke",
        ]
    )
    assert code == 0
    rows = list(csv.DictReader(open(tmp_path / "t" / "summary.csv")))
    assert {(r["catalog_size"], r["mode"]) for r in rows} == {
        ("25", "baseline"),
        ("25", "tokenos"),
        ("100", "baseline"),
        ("100", "tokenos"),
    }
    tok = next(r for r in rows if r["mode"] == "tokenos" and r["catalog_size"] == "100")
    assert (
        float(tok["cost_change_ci95_low"])
        <= float(tok["cost_change_vs_baseline"])
        <= float(tok["cost_change_ci95_high"])
    )
    assert (tmp_path / "t" / "report.html").exists()
    runs = list(csv.DictReader(open(tmp_path / "t" / "runs.csv")))
    r0 = runs[0]
    parts = float(r0["cost_uncached_usd"]) + float(r0["cost_cached_usd"]) + float(r0["cost_output_usd"])
    assert abs(parts - float(r0["billed_cost_usd"])) < 1e-6


def test_shared_core_forms_from_history_and_is_reused_across_runs(tmp_path):
    from tokenos.calibration import clear_cache
    from tokenos.storage.db import get_engine

    store = Store(get_engine(f"sqlite:///{tmp_path}/core.db"))
    MockLLM.reset_cache()
    clear_cache()
    tasks = [t for t in TASKS if t.startswith(("cancel-C", "coupon-C", "refund-C"))]
    results = [asyncio.run(execute_run(RunRequest(task_id=t, mode="tokenos"), store=store)) for t in tasks[:14]]
    assert all(r.success for r in results)
    assert results[0].cache_strategy != "core"  # cold start: no history yet
    core_runs = [r for r in results if r.cache_strategy == "core"]
    assert len(core_runs) >= 2
    # Later core runs share the cached opening, so even their first call is cached.
    first_call = store.get_usage(core_runs[-1].run_id)[0]
    assert first_call["cached_input_tokens"] >= 1024
