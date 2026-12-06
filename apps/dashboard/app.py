"""TokenOS dashboard.

    streamlit run apps/dashboard/app.py

Opens on the whole evaluation: no task needs to be picked. Pick a source (the
database, or the CSVs under results/) and an evaluation; every chart summarises all
of its runs. The run explorer at the end is only for drilling into a single run.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from tokenos.eval.charts import (
    DARK,
    LIGHT,
    MODE_LABEL,
    MODE_ORDER,
    fig_cache,
    fig_cost_breakdown,
    fig_cost_vs_size,
    fig_intent_heatmap,
    fig_run_steps,
    fig_tokens_vs_size,
    fig_tools,
    fig_tradeoff,
    intent_change,
    normalize,
    success_varies,
    summarize,
)
from tokenos.storage.db import Store

RESULTS_DIR = Path(os.getenv("TOKENOS_RESULTS_DIR", "results"))
FINISHED = ("completed", "failed", "budget_exhausted")

st.set_page_config(page_title="TokenOS results", layout="wide")
theme = DARK if getattr(st.context.theme, "type", None) == "dark" else LIGHT


def show(fig) -> None:  # noqa: ANN001
    st.plotly_chart(fig, theme=None, config={"displaylogo": False})


@st.cache_data(ttl=30, show_spinner=False)
def db_runs() -> pd.DataFrame:
    rows = [r for r in Store().list_runs(limit=100_000) if r["status"] in FINISHED]
    return pd.DataFrame(rows)


@st.cache_data(ttl=30, show_spinner=False)
def csv_runs() -> pd.DataFrame:
    frames = []
    for path in sorted(RESULTS_DIR.glob("*/runs.csv")):
        df = pd.read_csv(path)
        df["eval_label"] = path.parent.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(ttl=30, show_spinner=False)
def summary_for(df: pd.DataFrame) -> pd.DataFrame:
    return summarize(df)


st.title("TokenOS results")
st.caption("Every chart summarises all runs of the selected evaluation. Costs are USD per 1,000 successful tasks.")

# ---------------------------------------------------------------- filters, one row
f1, f2, f3, f4 = st.columns([1.1, 1.3, 2.7, 0.9])
source = f1.radio(
    "Source",
    ["Results folder", "Database"],
    horizontal=True,
    help=f"Results folder reads {RESULTS_DIR}/*/runs.csv; Database reads the runs table.",
)
raw = csv_runs() if source == "Results folder" else db_runs()
if raw.empty:
    st.info(
        "No runs found. Run an evaluation, e.g. `python -m tokenos.eval.cli --catalog-sizes 25,250 "
        "--modes baseline,tokenos_lean,tokenos`, or switch the source."
    )
    st.stop()
label_col = "eval_label"
labels = [x for x in raw[label_col].dropna().unique()] if label_col in raw else []
if not labels:
    st.info("These runs have no evaluation label. Runs from the eval CLI are labelled; API runs are not.")
    st.stop()
label = f2.selectbox("Evaluation", labels, index=len(labels) - 1 if source == "Results folder" else 0)
df = normalize(raw[raw[label_col] == label])
modes_present = [m for m in MODE_ORDER if m in set(df["mode"])]
modes = f3.multiselect("Modes", modes_present, default=modes_present, format_func=lambda m: MODE_LABEL[m])
sizes = sorted(df["catalog_size"].unique())
headline = f4.selectbox("Headline catalogue", sizes, index=len(sizes) - 1, format_func=lambda s: f"{s} tools")
df = df[df["mode"].isin(modes)]
if df.empty:
    st.stop()
summary = summary_for(df)

# ---------------------------------------------------------------- headline tiles
st.subheader(
    f"At {headline} tools · {df['model'].iloc[0]} · {df['task_id'].nunique()} tasks · "
    f"{int(df['repeat'].max()) + 1} repeat(s)"
)
head = summary[summary["catalog_size"] == headline].set_index("mode")
tiles = st.columns(len(head))
for col, mode in zip(tiles, [m for m in MODE_ORDER if m in head.index], strict=False):
    r = head.loc[mode]
    with col:
        if pd.isna(r.get("vs_baseline")):
            delta, help_text = "0% · the reference", "USD per 1,000 successful tasks"
        else:
            delta = f"{r['vs_baseline']:+.0%} vs baseline"
            help_text = (
                "USD per 1,000 successful tasks; change is paired by task, "
                f"95% CI {r['vs_baseline_lo']:+.0%} to {r['vs_baseline_hi']:+.0%}"
            )
        st.metric(
            MODE_LABEL[mode],
            f"${r['cost_per_1k']:.2f}",
            delta,
            delta_color="off" if delta.startswith("0%") else "inverse",
            delta_arrow="off" if delta.startswith("0%") else "auto",
            border=True,
            help=help_text,
        )
        st.caption(
            f"Success {r['success_rate']:.0%} · {r['tokens_per_success']:,.0f} tokens/task · cache {r['cache_hit']:.0%}"
        )

# ---------------------------------------------------------------- tabs
tab_overview, tab_cost, tab_tasks, tab_cache, tab_runs = st.tabs(
    ["Overview", "Cost breakdown", "By task type", "Cache and tools", "Run explorer"]
)

with tab_overview:
    left, right = st.columns(2)
    with left:
        show(fig_cost_vs_size(summary, theme))
    with right:
        show(fig_tokens_vs_size(summary, theme))
    if success_varies(summary):
        show(fig_tradeoff(summary, theme))
    else:
        st.caption(
            f"Every configuration reached the same success rate ({summary['success_rate'].iloc[0]:.0%}), "
            "so cost alone separates them; the success-vs-cost chart appears when success differs."
        )
    with st.expander("Data table"):
        table = summary[
            [
                "catalog_size",
                "mode",
                "runs",
                "success_rate",
                "tokens_per_success",
                "cost_per_1k",
                "cost_per_1k_lo",
                "cost_per_1k_hi",
                "vs_baseline",
                "vs_baseline_lo",
                "vs_baseline_hi",
                "cache_hit",
            ]
        ].copy()
        table["mode"] = table["mode"].map(MODE_LABEL)
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "catalog_size": "Tools",
                "mode": "Mode",
                "runs": "Runs",
                "success_rate": st.column_config.NumberColumn("Success", format="percent"),
                "tokens_per_success": st.column_config.NumberColumn("Tokens / task", format="%,.0f"),
                "cost_per_1k": st.column_config.NumberColumn("$ / 1k tasks", format="$%.3f"),
                "cost_per_1k_lo": st.column_config.NumberColumn("CI low", format="$%.3f"),
                "cost_per_1k_hi": st.column_config.NumberColumn("CI high", format="$%.3f"),
                "vs_baseline": st.column_config.NumberColumn("vs baseline", format="percent"),
                "vs_baseline_lo": st.column_config.NumberColumn("CI low", format="percent"),
                "vs_baseline_hi": st.column_config.NumberColumn("CI high", format="percent"),
                "cache_hit": st.column_config.NumberColumn("Cache hit", format="percent"),
            },
        )

with tab_cost:
    show(fig_cost_breakdown(summary, theme))
    with st.expander("Data table"):
        cols = ["catalog_size", "mode", "uncached input per 1k", "cached input per 1k", "output per 1k", "cost_per_1k"]
        t = summary[cols].copy()
        t["mode"] = t["mode"].map(MODE_LABEL)
        st.dataframe(
            t,
            hide_index=True,
            column_config={
                c: st.column_config.NumberColumn(
                    c.replace(" per 1k", "").replace("cost_per_1k", "Total"), format="$%.3f"
                )
                for c in cols[2:]
            },
        )

with tab_tasks:
    others = [m for m in reversed(MODE_ORDER) if m in modes and m != "baseline"]  # cache-aware first
    if "baseline" not in modes or not others:
        st.info("Select the baseline and at least one TokenOS mode to compare task types.")
    else:
        which = st.radio("Compare with the baseline", others, horizontal=True, format_func=lambda m: MODE_LABEL[m])
        changes = intent_change(df, which)
        show(fig_intent_heatmap(changes, theme, which))
        with st.expander("Data table"):
            st.dataframe(
                changes,
                hide_index=True,
                column_config={
                    "catalog_size": "Tools",
                    "intent": "Task type",
                    "change": st.column_config.NumberColumn("Cost vs baseline", format="percent"),
                    "success": st.column_config.NumberColumn("Success", format="percent"),
                },
            )

with tab_cache:
    left, right = st.columns(2)
    with left:
        show(fig_cache(summary, theme))
    with right:
        if summary["tools_exposed"].notna().any():
            show(fig_tools(summary, theme))
        else:
            st.info("This evaluation predates tool-count logging (v0.1).")
    if (summary["mode"] == "tokenos").any():
        tok = summary[summary["mode"] == "tokenos"][["catalog_size", "core_share", "fill_share", "distractor_calls"]]
        st.dataframe(
            tok,
            hide_index=True,
            column_config={
                "catalog_size": "Tools",
                "core_share": st.column_config.NumberColumn("Runs using the shared cache core", format="percent"),
                "fill_share": st.column_config.NumberColumn("Runs padded to the cache threshold", format="percent"),
                "distractor_calls": "Distractor tool calls",
            },
        )

with tab_runs:
    st.caption("Click a run to see its calls. Per-call detail needs the Database source.")
    view = df[
        [
            "task_id",
            "intent",
            "catalog_size",
            "mode",
            "success",
            "llm_calls",
            "total_tokens",
            "cached_input_tokens",
            "billed_cost_usd",
            "cache_strategy",
            "run_id",
        ]
    ].copy()
    view["mode"] = view["mode"].map(MODE_LABEL)
    picked = st.dataframe(
        view,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        height=320,
        column_config={"billed_cost_usd": st.column_config.NumberColumn("Cost (USD)", format="%.6f")},
    )
    rows = picked.selection.rows if picked and picked.selection else []
    if rows:
        run_id = view.iloc[rows[0]]["run_id"]
        usage = pd.DataFrame(Store().get_usage(run_id)) if source == "Database" else pd.DataFrame()
        if usage.empty:
            st.info("No per-call usage for this run here. Switch the source to Database (runs from this machine).")
        else:
            show(fig_run_steps(usage, theme))
            st.dataframe(
                usage[
                    [
                        "step",
                        "retry",
                        "effort",
                        "planned_input_tokens",
                        "input_tokens",
                        "cached_input_tokens",
                        "output_tokens",
                        "reasoning_tokens",
                        "billed_cost_usd",
                        "latency_ms",
                    ]
                ],
                hide_index=True,
            )
            events = pd.DataFrame(Store().get_events(run_id))
            if not events.empty:
                with st.expander("Controller, cache-plan and tool events"):
                    st.dataframe(events[["step", "type", "payload"]], hide_index=True)
