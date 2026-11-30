from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from tokenos.eval.charts import (
    DARK,
    LIGHT,
    fig_cache,
    fig_cost_breakdown,
    fig_cost_vs_size,
    fig_intent_heatmap,
    fig_tokens_vs_size,
    fig_tools,
    fig_tradeoff,
    intent_change,
    normalize,
    success_varies,
    summarize,
)
from tokenos.eval.cli import main as eval_main
from tokenos.eval.report import build_report

V01 = Path("results/luna-v0.1/runs.csv")


@pytest.fixture(scope="module")
def sweep(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("results")
    assert (
        eval_main(
            [
                "--n",
                "10",
                "--catalog-sizes",
                "25,100",
                "--modes",
                "baseline,tokenos_lean,tokenos",
                "--no-store",
                "--out",
                str(out),
                "--label",
                "sweep",
            ]
        )
        == 0
    )
    return out


def test_v01_results_are_read_as_the_lean_mode_with_the_measured_cost_gap():
    df = normalize(pd.read_csv(V01))
    assert set(df["mode"]) == {"baseline", "tokenos_lean"} and set(df["catalog_size"]) == {16}
    s = summarize(df).set_index("mode")
    lean = s.loc["tokenos_lean"]
    assert lean["vs_baseline"] == pytest.approx(0.19, abs=0.01)  # the +19% measured on Luna
    assert lean["vs_baseline_lo"] > 0  # and its CI excludes zero


def test_cost_parts_add_up_to_billed_cost():
    df = normalize(pd.read_csv(V01))
    parts = df["uncached input"] + df["cached input"] + df["output"]
    assert (parts - df["billed_cost_usd"]).abs().max() < 1e-6


def test_every_chart_builds_for_sweeps_and_single_sizes(sweep):
    df = normalize(pd.read_csv(sweep / "sweep" / "runs.csv"))
    s = summarize(df)
    assert set(s["catalog_size"]) == {25, 100} and s["cost_per_1k_lo"].le(s["cost_per_1k"]).all()
    for theme in (LIGHT, DARK):
        for fig in (
            fig_cost_vs_size(s, theme),
            fig_tokens_vs_size(s, theme),
            fig_cost_breakdown(s, theme),
            fig_tradeoff(s, theme),
            fig_cache(s, theme),
            fig_tools(s, theme),
            fig_intent_heatmap(intent_change(df, "tokenos"), theme, "tokenos"),
        ):
            assert fig.data
    single = summarize(normalize(pd.read_csv(V01)))
    assert fig_cost_vs_size(single, LIGHT).data[0].type == "bar"  # one size: bars, not a one-point line
    assert not success_varies(s) or s["success_rate"].nunique() > 1


def test_report_is_written_by_the_eval_cli(sweep):
    html = (sweep / "sweep" / "report.html").read_text()
    assert "Cost per successful task" in html and "Where the money goes" in html and "<table>" in html
    assert 'src="https://cdn.plot.ly' in html  # small file by default; --offline embeds plotly.js


def test_offline_report_embeds_plotly():
    html = build_report(pd.read_csv(V01), "v0.1", offline=True)
    assert 'src="https://cdn.plot.ly' not in html and len(html) > 1_000_000


def test_dashboard_renders_from_the_results_folder(sweep, monkeypatch):
    monkeypatch.setenv("TOKENOS_RESULTS_DIR", str(sweep))
    at = AppTest.from_file("../apps/dashboard/app.py", default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]
    assert [m.label for m in at.metric] == ["Baseline (all tools)", "TokenOS lean (v0.1)", "TokenOS cache-aware"]
    assert len(at.tabs) == 5


def test_run_explorer_chart_builds_from_stored_usage():
    import asyncio

    from tokenos.agent.runner import execute_run
    from tokenos.eval.charts import fig_run_steps
    from tokenos.models import RunRequest
    from tokenos.storage.db import Store

    store = Store()
    r = asyncio.run(execute_run(RunRequest(task_id="cancel-follow-C101", mode="tokenos", catalog_size=50), store=store))
    usage = pd.DataFrame(store.get_usage(r.run_id))
    fig = fig_run_steps(usage, LIGHT)
    assert len(fig.data) == 4 and len(fig.data[0].x) == r.llm_calls
