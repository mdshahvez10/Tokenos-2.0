"""TokenOS dashboard: token waterfall for a baseline run vs. a TokenOS run of the same task.

streamlit run apps/dashboard/app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from tokenos.storage.db import Store

COMPONENTS = ["system", "tool_schema", "task", "trajectory"]

st.set_page_config(page_title="TokenOS", layout="wide")
st.title("TokenOS: where the tokens go")

store = Store()
runs = [r for r in store.list_runs(limit=2000) if r["status"] in ("completed", "failed", "budget_exhausted")]
if not runs:
    st.info("No finished runs yet. Run `python -m tokenos.eval.cli --n 10` or POST /v1/runs.")
    st.stop()

tasks = sorted({r["task_id"] for r in runs})
task_id = st.selectbox("Task", tasks)


def latest(mode: str) -> dict | None:
    return next((r for r in runs if r["task_id"] == task_id and r["mode"] == mode), None)


pair = {m: latest(m) for m in ("baseline", "tokenos")}
cols = st.columns(2)
for col, (mode, run) in zip(cols, pair.items(), strict=True):
    with col:
        st.subheader(mode)
        if run is None:
            st.write("No run for this task yet.")
            continue
        st.metric("Success", "yes" if run["success"] else "no")
        st.metric("Total tokens", f"{run['input_tokens'] + run['output_tokens']:,}")
        st.metric("Billed cost (USD)", f"{run['billed_cost_usd']:.6f}")
        st.caption(f"policy {run['policy']} · {run['llm_calls']} LLM calls · run {run['run_id'][:8]}")

rows = []
for mode, run in pair.items():
    if run is None:
        continue
    for u in store.get_usage(run["run_id"]):
        for comp in COMPONENTS:
            rows.append(
                {"mode": mode, "step": u["step"], "component": comp, "tokens": (u["breakdown"] or {}).get(comp, 0)}
            )
        rows.append({"mode": mode, "step": u["step"], "component": "output", "tokens": u["output_tokens"]})

if rows:
    df = pd.DataFrame(rows)
    st.subheader("Token waterfall by component (summed over the run)")
    totals = df.groupby(["mode", "component"], as_index=False)["tokens"].sum()
    st.bar_chart(totals, x="mode", y="tokens", color="component", horizontal=True)

    st.subheader("Input tokens per step")
    per_step = df[df.component != "output"].groupby(["mode", "step"], as_index=False)["tokens"].sum()
    st.line_chart(per_step, x="step", y="tokens", color="mode")

    st.subheader("Cache accounting (provider-reported)")
    cache_rows = []
    for mode, run in pair.items():
        if run:
            cache_rows.append(
                {
                    "mode": mode,
                    "input": run["input_tokens"],
                    "cached input": run["cached_input_tokens"],
                    "uncached input": run["input_tokens"] - run["cached_input_tokens"],
                    "output": run["output_tokens"],
                    "reasoning (in output)": run["reasoning_tokens"],
                }
            )
    st.dataframe(pd.DataFrame(cache_rows), hide_index=True)
    st.caption("Planned component tokens are TokenOS estimates; input/cached/output totals come from the provider.")
