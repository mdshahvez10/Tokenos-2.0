"""v1.0: shared statistics, fail-fast evaluation, error accounting, the demo command."""

import pandas as pd
import pytest

from tokenos.eval.charts import error_summary, normalize, summarize
from tokenos.eval.stats import mcnemar_exact, paired_cost_change


def test_paired_cost_change_point_and_interval():
    change, lo, hi = paired_cost_change([2.0, 4.0, 6.0, 8.0], [1.0, 2.0, 3.0, 4.0])
    assert change == pytest.approx(-0.5) and lo == pytest.approx(-0.5) and hi == pytest.approx(-0.5)
    change, lo, hi = paired_cost_change([1.0, 1.0, 1.0, 1.0, 1.0], [0.5, 0.6, 0.7, 0.8, 0.9])
    assert lo < change < hi


def test_paired_cost_change_without_a_baseline_cost_is_none():
    assert paired_cost_change([0.0, 0.0], [1.0, 2.0]) is None
    assert paired_cost_change([], []) is None


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(1, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 2**10)


def test_cli_and_dashboard_report_the_same_interval(tmp_path):
    from tokenos.eval.cli import main as eval_main

    assert eval_main(["--n", "12", "--modes", "baseline,tokenos", "--out", str(tmp_path), "--label", "same"]) == 0
    cli = pd.read_csv(tmp_path / "same" / "summary.csv").set_index("mode").loc["tokenos"]
    dash = summarize(normalize(pd.read_csv(tmp_path / "same" / "runs.csv"))).set_index("mode").loc["tokenos"]
    assert cli["cost_change_vs_baseline"] == pytest.approx(dash["vs_baseline"], abs=1e-4)
    assert cli["cost_change_ci95_low"] == pytest.approx(dash["vs_baseline_lo"], abs=1e-4)
    assert cli["cost_change_ci95_high"] == pytest.approx(dash["vs_baseline_hi"], abs=1e-4)


def test_eval_stops_early_when_every_run_errors(tmp_path, monkeypatch, capsys):
    # A missing or rejected API key used to cost a whole evaluation and produce 0/N with no explanation.
    from tokenos.config import get_settings
    from tokenos.eval.cli import MAX_CONSECUTIVE_ERRORS
    from tokenos.eval.cli import main as eval_main

    monkeypatch.setenv("TOKENOS_OPENAI_API_KEY", "")
    get_settings.cache_clear()
    try:
        code = eval_main(["--model", "gpt-5.6-luna", "--n", "20", "--out", str(tmp_path), "--label", "nokey"])
    finally:
        get_settings.cache_clear()
    assert code == 2
    runs = pd.read_csv(tmp_path / "nokey" / "runs.csv")
    assert len(runs) == MAX_CONSECUTIVE_ERRORS and (runs["status"] == "error").all()
    assert runs["error"].str.contains("TOKENOS_OPENAI_API_KEY").all()
    assert "ABORTED" in capsys.readouterr().err
    n, msg = error_summary(normalize(runs))
    assert n == MAX_CONSECUTIVE_ERRORS and "TOKENOS_OPENAI_API_KEY" in msg


def test_only_v01_rows_are_relabelled_as_the_lean_mode():
    rows = pd.DataFrame(
        [
            # a v0.2+ TokenOS run that errored before its cache plan: still the cache-aware mode
            {
                "task_id": "refund-C101",
                "mode": "tokenos",
                "model": "mock",
                "catalog_size": 25,
                "cache_strategy": None,
                "status": "error",
                "success": 0,
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "output_tokens": 0,
                "billed_cost_usd": 0.0,
            },
            # a v0.1 row: no catalogue size, no cache planner
            {
                "task_id": "refund-C101",
                "mode": "tokenos",
                "model": "mock",
                "catalog_size": None,
                "cache_strategy": None,
                "status": "completed",
                "success": 1,
                "input_tokens": 900,
                "cached_input_tokens": 0,
                "output_tokens": 50,
                "billed_cost_usd": 0.0002,
            },
        ]
    )
    assert list(normalize(rows)["mode"]) == ["tokenos", "tokenos_lean"]


def test_runner_records_a_missing_api_key_as_an_error(monkeypatch):
    import asyncio

    from tokenos.agent.runner import execute_run
    from tokenos.config import get_settings
    from tokenos.models import RunRequest
    from tokenos.storage.db import Store

    monkeypatch.setenv("TOKENOS_OPENAI_API_KEY", "")
    get_settings.cache_clear()
    try:
        store = Store()
        r = asyncio.run(execute_run(RunRequest(task_id="refund-C101", model="gpt-5.6-luna"), store=store))
    finally:
        get_settings.cache_clear()
    assert r.status == "error" and "TOKENOS_OPENAI_API_KEY" in r.error
    assert store.get_run(r.run_id)["status"] == "error"  # not left 'running'


def test_demo_explains_decisions_and_calls(capsys):
    from tokenos.demo import main as demo_main

    assert demo_main(["--task", "refund-C101", "--catalog-size", "100", "--warm", "12"]) == 0
    out = capsys.readouterr().out
    for text in ("TokenOS decisions", "tools chosen:", "cache layout:", "Per-call usage", "Result"):
        assert text in out
    result = out.split("Result")[1]
    assert result.count("yes") == 2  # both modes solved the task
    assert "(-" in result  # TokenOS cost less


def test_calls_for_label_joins_run_fields():
    import asyncio

    from tokenos.agent.runner import execute_run
    from tokenos.models import RunRequest
    from tokenos.storage.db import Store

    store = Store()
    r = asyncio.run(
        execute_run(RunRequest(task_id="ticket-C101", mode="tokenos"), store=store, eval_label="calls-test")
    )
    calls = store.calls_for_label("calls-test")
    assert len(calls) == r.llm_calls and {c["mode"] for c in calls} == {"tokenos"}
    assert all(c["task_id"] == "ticket-C101" and c["catalog_size"] == 25 for c in calls)
