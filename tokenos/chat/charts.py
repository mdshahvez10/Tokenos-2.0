"""Live charts for the Playground (same layout helpers as the evaluation charts).

The stacked-area chart shows what TokenOS sends each turn, by component, against the
baseline's whole context. Component colours are fixed per entity and were validated for
colour-blind safety as an adjacent stack in both themes (bottom to top: system, memory,
document, recent turns, question); bands carry direct labels because three light-mode
fills sit below 3:1 contrast.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from tokenos.chat.session import ChatSession
from tokenos.eval.charts import LIGHT, Theme, _layout
from tokenos.pricing import PRICES

LABEL = {"baseline": "Baseline (full context)", "tokenos": "TokenOS"}
COMPONENT_LABEL = {
    "system": "System prompt",
    "memory": "Memory notes",
    "document": "Document (RAG)",
    "recent": "Recent turns",
    "question": "Question",
}
STACK = ["system", "memory", "document", "recent", "question"]  # bottom to top
_COMPONENT_COLORS = {
    "light": {
        "system": "#6a4ce2",
        "memory": "#00b894",
        "document": "#257de0",
        "recent": "#f2a600",
        "question": "#ee7fac",
    },
    "dark": {
        "system": "#9887ef",
        "memory": "#00a888",
        "document": "#338ced",
        "recent": "#d28e05",
        "question": "#e24d8b",
    },
}


def component_colors(t: Theme) -> dict[str, str]:
    return _COMPONENT_COLORS["light" if t is LIGHT else "dark"]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def turns_frame(session: ChatSession) -> pd.DataFrame:
    rows = []
    for t in session.turns:
        for mode, r in t.results.items():
            row = {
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
                "context": r.decisions.get("context", ""),
                "error": r.error or "",
            }
            for comp in STACK:
                row[f"planned_{comp}"] = r.planned.get(comp, 0)
            inp, cached, out = PRICES.get(session.model, PRICES["gpt-5.6-luna"])
            u = r.usage
            row["cost_uncached_input_usd"] = u.uncached_input_tokens * inp / 1e6
            row["cost_cached_input_usd"] = u.cached_input_tokens * cached / 1e6
            row["cost_output_usd"] = u.output_tokens * out / 1e6
            row["cost_reasoning_usd"] = u.reasoning_tokens * out / 1e6  # billed as output, never shown
            row["cost_answer_usd"] = max(0, u.output_tokens - u.reasoning_tokens) * out / 1e6
            row["answer_tokens"] = max(0, u.output_tokens - u.reasoning_tokens)
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        g = df.groupby("mode")
        df["cumulative_cost_usd"] = g["cost_usd"].cumsum()
        df["cumulative_tokens"] = g["input_tokens"].cumsum() + g["output_tokens"].cumsum()
    return df


def _x_axis(fig: go.Figure, turns: int, every_turn_up_to: int = 12) -> None:
    fig.update_xaxes(title="Turn", dtick=1 if turns <= every_turn_up_to else None, range=[0.7, turns + 0.3])


def fig_context_stack(df: pd.DataFrame, t: Theme, cap: int) -> go.Figure:
    """TokenOS's context per turn as stacked components, with the baseline's whole context as a line."""
    tk = df[df["mode"] == "tokenos"].sort_values("turn")
    colors = component_colors(t)
    fig = go.Figure()
    last = int(tk["turn"].max()) if len(tk) else 1
    running = 0.0
    base_end = (
        float(df[df["mode"] == "baseline"].sort_values("turn")["planned_context"].iloc[-1])
        if (df["mode"] == "baseline").any()
        else None
    )
    label_ys: list[float] = []
    for comp in STACK:
        y = tk[f"planned_{comp}"]
        fig.add_trace(
            go.Scatter(
                x=tk["turn"],
                y=y,
                name=COMPONENT_LABEL[comp],
                stackgroup="tokenos",
                mode="lines",
                line={"width": 1.5, "color": t.surface},
                fillcolor=_rgba(colors[comp], 0.85),
                hovertemplate="%{y:,} tokens<extra>" + COMPONENT_LABEL[comp] + "</extra>",
            )
        )
        end = float(y.iloc[-1]) if len(y) else 0.0
        if end >= 120:  # direct label in the band at the last turn (bands too thin to label are left to hover)
            label_ys.append(running + end / 2)
            fig.add_annotation(
                x=last,
                y=running + end / 2,
                text=f"{COMPONENT_LABEL[comp]}  {end:,.0f}",
                showarrow=False,
                xanchor="left",
                xshift=10,
                font={"color": t.ink, "size": 11},
            )
        running += end
    base = df[df["mode"] == "baseline"].sort_values("turn")
    if len(base):
        fig.add_trace(
            go.Scatter(
                x=base["turn"],
                y=base["planned_context"],
                name=LABEL["baseline"],
                mode="lines+markers",
                line={"color": t.modes["baseline"], "width": 2.5, "dash": "dash"},
                marker={"size": 8, "color": t.modes["baseline"], "line": {"color": t.surface, "width": 2}},
                hovertemplate="%{y:,} tokens<extra>Baseline</extra>",
            )
        )
        fig.add_annotation(
            x=int(base["turn"].max()),
            y=float(base["planned_context"].iloc[-1]),
            text=f"Baseline  {base['planned_context'].iloc[-1]:,.0f}",
            showarrow=False,
            xanchor="left",
            xshift=10,
            # lift the label when TokenOS's top band ends at nearly the same height (short documents)
            yshift=16 if base_end and any(abs(y - base_end) < 0.12 * base_end for y in label_ys + [running]) else 0,
            font={"color": t.ink, "size": 12},
        )
    if len(tk):  # TokenOS's total on top of its stack, so it reads as one line against the baseline
        total = tk[[f"planned_{c}" for c in STACK]].sum(axis=1)
        fig.add_trace(
            go.Scatter(
                x=tk["turn"],
                y=total,
                name="TokenOS total",
                mode="lines+markers",
                line={"color": t.modes["tokenos"], "width": 2.5},
                marker={"size": 8, "color": t.modes["tokenos"], "line": {"color": t.surface, "width": 2}},
                hovertemplate="%{y:,} tokens<extra>TokenOS total</extra>",
            )
        )
        fig.add_annotation(
            x=last,
            y=float(total.iloc[-1]),
            text=f"<b>TokenOS  {total.iloc[-1]:,.0f}</b>",
            showarrow=False,
            xanchor="left",
            xshift=10,
            yshift=14,
            font={"color": t.ink, "size": 12},
        )
    fig.add_hline(
        y=cap,
        line={"color": t.ink2, "width": 1, "dash": "dot"},
        annotation_text=f"TokenOS cap {cap:,}",
        annotation_position="top left",
        annotation_font={"color": t.ink2, "size": 11},
    )
    _x_axis(fig, last)
    fig.update_yaxes(title="Tokens sent per turn", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    return _layout(
        fig,
        t,
        "What each turn sends to the model",
        "TokenOS by component (stacked) · the baseline resends the whole document and conversation",
        height=430,
        bottom=96,
        right=150,
    )


def fig_cumulative_cost(df: pd.DataFrame, t: Theme) -> go.Figure:
    """Running cost of the conversation: smooth lines with a soft glow and a gradient fill."""
    fig = go.Figure()
    last = int(df["turn"].max())
    for mode in ("baseline", "tokenos"):
        s = df[df["mode"] == mode].sort_values("turn")
        if s.empty:
            continue
        c = t.modes[mode]
        y = s["cumulative_cost_usd"] * 1000
        fig.add_trace(  # glow under the line
            go.Scatter(
                x=s["turn"],
                y=y,
                mode="lines",
                line={"color": _rgba(c, 0.18), "width": 10, "shape": "spline"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=s["turn"],
                y=y,
                name=LABEL[mode],
                mode="lines+markers",
                line={"color": c, "width": 2.5, "shape": "spline"},
                marker={"size": 8, "color": c, "line": {"color": t.surface, "width": 2}},
                fill="tozeroy",
                fillgradient={
                    "type": "vertical",
                    "colorscale": [[0, _rgba(c, 0.0)], [1, _rgba(c, 0.28)]],
                },
                hovertemplate="turn %{x}: $%{y:.3f}<extra>" + LABEL[mode] + "</extra>",
            )
        )
        fig.add_annotation(
            x=last,
            y=float(y.iloc[-1]),
            text=f"${y.iloc[-1]:.2f}",
            showarrow=False,
            xanchor="left",
            xshift=10,
            font={"color": t.ink, "size": 12},
        )
    _x_axis(fig, last, every_turn_up_to=8)
    fig.update_yaxes(title="USD per 1,000 such chats", rangemode="tozero")
    return _layout(
        fig, t, "Cumulative cost", "Provider-billed; cached tokens at their discount", height=430, bottom=96, right=70
    )


def fig_turn_budget(budget: dict[str, int], planned: dict[str, int], t: Theme) -> go.Figure:
    """The last turn: each component's budget (outline) and what TokenOS put in (filled, same colour as the stack)."""
    colors = component_colors(t)
    parts = [p for p in reversed(STACK) if p in budget]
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
            marker={"color": [colors[p] for p in parts], "line": {"color": t.surface, "width": 2}},
            text=[f"{planned.get(p, 0):,} / {budget[p]:,}" for p in parts],
            textposition="outside",
            textfont={"color": t.ink, "size": 11},
            hovertemplate="%{y}: used %{x:,}<extra></extra>",
        )
    )
    top = max([*budget.values(), *planned.values(), 1])
    fig.update_layout(barmode="overlay", bargap=0.38, showlegend=False)
    fig.update_xaxes(title="Tokens", range=[0, top * 1.8])
    fig.update_yaxes(title=None)
    return _layout(
        fig,
        t,
        "Last turn's budget",
        "Outline: what a compaction keeps · between compactions TokenOS appends up to its per-turn cap",
        height=430,
        bottom=70,
        left=110,
    )


COST_PARTS = [
    ("cost_uncached_input_usd", "uncached input", "Input (new)"),
    ("cost_cached_input_usd", "cached input", "Input (cached)"),
    ("cost_reasoning_usd", "reasoning", "Hidden reasoning"),
    ("cost_answer_usd", "output", "Answer"),
]


def fig_cost_split(df: pd.DataFrame, t: Theme) -> go.Figure:
    """Where each dollar went, per mode: context (new and cached), hidden reasoning, and the answer.

    Token utilization is the answer's share: TokenOS spends less on context and on hidden reasoning,
    so more of every dollar buys answer.
    """
    modes = [m for m in ("baseline", "tokenos") if m in set(df["mode"])]
    fig = go.Figure()
    totals = {m: df[df["mode"] == m][[c for c, _, _ in COST_PARTS]].sum() * 1000 for m in modes}
    for col, comp, label in COST_PARTS:
        fig.add_trace(
            go.Bar(
                y=[LABEL[m] for m in modes],
                x=[totals[m][col] for m in modes],
                orientation="h",
                name=label,
                marker={
                    "color": t.ink2 if comp == "reasoning" else t.components[comp],  # neutral grey: not answer
                    "line": {"color": t.surface, "width": 2},
                },
                hovertemplate="%{y}: $%{x:.3f} per 1,000 chats<extra>" + label + "</extra>",
            )
        )
    for m in modes:
        total = float(totals[m].sum())
        share = float(totals[m]["cost_answer_usd"]) / total if total else 0.0
        fig.add_annotation(
            y=LABEL[m],
            x=total,
            text=f"${total:.2f}<br><b>{share:.0%} to the answer</b>",
            showarrow=False,
            xanchor="left",
            xshift=8,
            font={"color": t.ink, "size": 11},
        )
    top = max([float(v.sum()) for v in totals.values()] + [1e-9])
    fig.update_layout(barmode="stack", bargap=0.45)
    fig.update_xaxes(title="USD per 1,000 such chats", range=[0, top * 1.15])
    fig.update_yaxes(title=None, autorange="reversed")
    return _layout(
        fig,
        t,
        "Where each dollar goes",
        "Utilization = the share that buys the answer",
        height=430,
        bottom=96,
        left=150,
        right=110,
    )
