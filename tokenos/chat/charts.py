"""Live charts for the Playground conversation (same palette and layout as the evaluation charts)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from tokenos.chat.session import ChatSession
from tokenos.eval.charts import Theme, _layout

LABEL = {"baseline": "Baseline (full context)", "tokenos": "TokenOS"}
COMPONENT_LABEL = {
    "system": "System prompt",
    "document": "Document (RAG)",
    "memory": "Memory notes",
    "recent": "Recent turns",
    "question": "Question",
}


def turns_frame(session: ChatSession) -> pd.DataFrame:
    rows = []
    for t in session.turns:
        for mode, r in t.results.items():
            rows.append(
                {
                    "turn": t.index,
                    "mode": mode,
                    "question": t.question,
                    "policy": r.decisions.get("policy", "BASELINE_FULL" if mode == "baseline" else ""),
                    "input_tokens": r.usage.input_tokens,
                    "cached_input_tokens": r.usage.cached_input_tokens,
                    "output_tokens": r.usage.output_tokens,
                    "reasoning_tokens": r.usage.reasoning_tokens,
                    "cost_usd": r.cost_usd,
                    "latency_ms": round(r.latency_ms),
                    "planned_context": r.context_tokens,
                    "error": r.error or "",
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["cumulative_cost_usd"] = df.groupby("mode")["cost_usd"].cumsum()
        df["cumulative_tokens"] = (
            df.groupby("mode")["input_tokens"].cumsum() + df.groupby("mode")["output_tokens"].cumsum()
        )
    return df


def _lines(df: pd.DataFrame, t: Theme, col: str, fmt: str, cap: int | None = None) -> go.Figure:
    fig = go.Figure()
    for mode in ("baseline", "tokenos"):
        s = df[df["mode"] == mode]
        if s.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=s["turn"],
                y=s[col],
                name=LABEL[mode],
                mode="lines+markers",
                line={"color": t.modes[mode], "width": 2},
                marker={"size": 8, "color": t.modes[mode], "line": {"color": t.surface, "width": 2}},
                hovertemplate="turn %{x}: " + fmt + "<extra>" + LABEL[mode] + "</extra>",
            )
        )
    if cap:
        fig.add_hline(
            y=cap,
            line={"color": t.ink2, "width": 1, "dash": "dash"},
            annotation_text=f"TokenOS per-turn cap {cap:,}",
            annotation_position="top left",
            annotation_font={"color": t.ink2, "size": 11},
        )
    fig.update_xaxes(title="Turn", dtick=1 if df["turn"].max() <= 20 else None)
    return fig


def fig_context_per_turn(df: pd.DataFrame, t: Theme, cap: int) -> go.Figure:
    fig = _lines(df, t, "input_tokens", "%{y:,} tokens", cap)
    fig.update_yaxes(title="Input tokens sent", rangemode="tozero")
    return _layout(
        fig,
        t,
        "Context sent to the model, per turn",
        "Baseline grows with every turn · TokenOS stays inside its budget",
    )


def fig_cumulative_cost(df: pd.DataFrame, t: Theme) -> go.Figure:
    df = df.assign(cum_milli=df["cumulative_cost_usd"] * 1000)
    fig = _lines(df, t, "cum_milli", "$%{y:.3f} per 1,000 such chats")
    fig.update_yaxes(title="USD per 1,000 such conversations", rangemode="tozero")
    return _layout(fig, t, "Cumulative cost of the conversation", "Provider-billed, cached tokens at their discount")


def fig_turn_budget(budget: dict[str, int], planned: dict[str, int], t: Theme) -> go.Figure:
    """This turn: each component's budget (outline) against what TokenOS actually put in (filled)."""
    parts = [p for p in COMPONENT_LABEL if p in budget]
    names = [COMPONENT_LABEL[p] for p in parts]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=names,
            x=[budget[p] for p in parts],
            orientation="h",
            name="Budget",
            marker={"color": "rgba(0,0,0,0)", "line": {"color": t.axis, "width": 1.5}},
            hovertemplate="%{y}: budget %{x:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=names,
            x=[planned.get(p, 0) for p in parts],
            orientation="h",
            name="Used",
            marker={"color": t.modes["tokenos"], "line": {"color": t.surface, "width": 2}},
            text=[f"{planned.get(p, 0):,} / {budget[p]:,}" for p in parts],
            textposition="outside",
            textfont={"color": t.ink, "size": 11},
            hovertemplate="%{y}: used %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(barmode="overlay", bargap=0.35)
    fig.update_yaxes(autorange="reversed", title=None)
    top = max([*budget.values(), *planned.values(), 1])
    fig.update_xaxes(title="Tokens", range=[0, top * 1.35])  # room for the "used / budget" labels
    return _layout(
        fig, t, "This turn's budget, by component", "Set by the runtime controller for this question", left=120
    )
