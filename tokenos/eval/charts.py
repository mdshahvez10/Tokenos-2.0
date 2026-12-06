"""Shared result analysis and charts for the dashboard and the HTML report.

Everything starts from run rows (database rows or a results/<label>/runs.csv), so
any evaluation, including v0.1's, can be shown without picking a task.

Colour follows the entity, never its rank: each mode and each cost component has a
fixed slot from the validated reference palette (first three slots: safe for all
pairs, so also for scatter). Light-mode contrast for some slots is below 3:1, so
every chart has direct labels or a table view alongside it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from tokenos.eval.stats import paired_cost_change
from tokenos.pricing import PRICES

MODE_ORDER = ["baseline", "tokenos_lean", "tokenos"]
MODE_LABEL = {
    "baseline": "Baseline (all tools)",
    "tokenos_lean": "TokenOS lean (v0.1)",
    "tokenos": "TokenOS cache-aware",
}
COMPONENTS = ["uncached input", "cached input", "output"]
INTENT_LABEL = {
    "refund": "Refund recent order",
    "refund-old": "Refund if eligible",
    "cancel": "Cancel pending order",
    "address": "Change address",
    "coupon": "Apply coupon",
    "reserve": "Reserve stock",
    "order": "Place order",
    "ticket": "Open ticket",
    "callback": "Schedule callback",
    "cancel-follow": "Cancel + follow-up call",
}
PER = 1000  # costs are shown in USD per 1,000 successful tasks


@dataclass(frozen=True)
class Theme:
    surface: str
    ink: str
    ink2: str
    grid: str
    axis: str
    modes: dict[str, str]
    components: dict[str, str]
    diverging: tuple[str, str, str]


LIGHT = Theme(
    surface="#ffffff",
    ink="#191919",
    ink2="#666666",
    grid="#e7e7e7",
    axis="#c2c2c2",
    modes={"tokenos": "#257de0", "baseline": "#f47230", "tokenos_lean": "#00b894"},
    components={"uncached input": "#f2a600", "cached input": "#ee7fac", "output": "#008a17"},
    diverging=("#1757ac", "#efefef", "#dc3c3d"),
)
DARK = Theme(
    surface="#191919",
    ink="#efefef",
    ink2="#9c9c9c",
    grid="#303030",
    axis="#474747",
    modes={"tokenos": "#338ced", "baseline": "#e76624", "tokenos_lean": "#00a888"},
    components={"uncached input": "#d28e05", "cached input": "#e24d8b", "output": "#0aac23"},
    diverging=("#519ced", "#383838", "#eb6263"),
)


# --------------------------------------------------------------------------- data
def normalize(rows: pd.DataFrame) -> pd.DataFrame:
    """Bring database rows or runs.csv rows (v0.1 or v0.2) to one shape."""
    df = rows.copy()
    if "label" in df and "eval_label" not in df:
        df["eval_label"] = df["label"]
    if "catalog_size" not in df:
        df["catalog_size"] = np.nan
    legacy = df["catalog_size"].isna()  # v0.1 rows: no catalogue sweep, no cache planner
    df["catalog_size"] = df["catalog_size"].fillna(16).astype(int)  # v0.1 used the 16-tool commerce catalogue
    for col, default in [
        ("repeat", 0),
        ("tools_exposed", np.nan),
        ("distractor_calls", 0),
        ("cache_strategy", ""),
        ("reasoning_tokens", 0),
        ("latency_ms", np.nan),
    ]:
        if col not in df:
            df[col] = default
    df["success"] = df["success"].astype(bool)
    # v0.1 had no cache planner: its "tokenos" mode is what v0.2 calls "tokenos_lean".
    df["cache_strategy"] = df["cache_strategy"].astype(object).fillna("")
    df.loc[legacy & (df["mode"] == "tokenos"), "mode"] = "tokenos_lean"
    if "status" not in df:
        df["status"] = "completed"
    if "error" not in df:
        df["error"] = ""
    df["error"] = df["error"].astype(object).fillna("")
    df["intent"] = df["task_id"].str.rsplit("-", n=1).str[0]
    prices = df["model"].map(lambda m: PRICES.get(m, PRICES["gpt-5.6-luna"]))
    df["uncached input"] = (df["input_tokens"] - df["cached_input_tokens"]) * prices.str[0] / 1e6
    df["cached input"] = df["cached_input_tokens"] * prices.str[1] / 1e6
    df["output"] = df["output_tokens"] * prices.str[2] / 1e6
    df["total_tokens"] = df["input_tokens"] + df["output_tokens"]
    return df


def error_summary(df: pd.DataFrame) -> tuple[int, str]:
    """How many runs ended with an infrastructure error (e.g. a rejected API key), and the commonest message.

    Such runs count as failures in every summary, so a large number means the evaluation, not
    the agent, went wrong.
    """
    errs = df[df["status"] == "error"]
    if errs.empty:
        return 0, ""
    msgs = errs["error"].replace("", "no message recorded")
    return len(errs), str(msgs.value_counts().index[0])


def _boot(n: int, iters: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(iters, n))


def summarize(df: pd.DataFrame, iters: int = 1000) -> pd.DataFrame:
    """One row per (catalog_size, mode), with bootstrap CIs resampling tasks."""
    out = []
    for (size, mode), g in df.groupby(["catalog_size", "mode"]):
        per_task = g.groupby("task_id").agg(cost=("billed_cost_usd", "sum"), succ=("success", "sum"))
        succ = g["success"].sum()
        row = {
            "catalog_size": size,
            "mode": mode,
            "runs": len(g),
            "successes": int(succ),
            "success_rate": g["success"].mean(),
            "tokens_per_success": g["total_tokens"].sum() / max(succ, 1),
            "cost_per_1k": g["billed_cost_usd"].sum() / max(succ, 1) * PER,
            "cache_hit": g["cached_input_tokens"].sum() / max(g["input_tokens"].sum(), 1),
            "tools_exposed": g["tools_exposed"].mean(),
            "distractor_calls": int(g["distractor_calls"].sum()),
            "fill_share": (g["cache_strategy"] == "fill").mean(),
            "core_share": (g["cache_strategy"] == "core").mean(),
            "latency_p50_s": g["latency_ms"].median() / 1000,
        }
        for comp in COMPONENTS:
            row[f"{comp} per 1k"] = g[comp].sum() / max(succ, 1) * PER
        idx = _boot(len(per_task), iters)
        c, s = per_task["cost"].to_numpy()[idx].sum(1), per_task["succ"].to_numpy()[idx].sum(1)
        boots = np.sort(c / np.maximum(s, 1) * PER)
        row["cost_per_1k_lo"], row["cost_per_1k_hi"] = boots[int(0.025 * iters)], boots[int(0.975 * iters) - 1]
        out.append(row)
    summary = pd.DataFrame(out)
    if summary.empty:
        return summary
    # Paired change in total cost against the baseline at the same catalogue size.
    summary["vs_baseline"] = np.nan
    summary["vs_baseline_lo"] = np.nan
    summary["vs_baseline_hi"] = np.nan
    for size in summary["catalog_size"].unique():
        at = df[df.catalog_size == size]
        base = at[at["mode"] == "baseline"].groupby(["task_id", "repeat"])["billed_cost_usd"].sum()
        if base.empty:
            continue
        for mode in summary.loc[summary.catalog_size == size, "mode"]:
            if mode == "baseline":
                continue
            other = at[at["mode"] == mode].groupby(["task_id", "repeat"])["billed_cost_usd"].sum()
            # Pair by (task, repeat), then sum each task's repeats: the task is the resampling unit.
            both = pd.concat([base, other], axis=1, join="inner").groupby(level=0).sum().to_numpy()
            change = paired_cost_change(both[:, 0], both[:, 1]) if len(both) else None
            if change is None:  # no pairs, or the baseline cost nothing
                continue
            m = (summary.catalog_size == size) & (summary["mode"] == mode)
            summary.loc[m, ["vs_baseline", "vs_baseline_lo", "vs_baseline_hi"]] = change
    order = {m: i for i, m in enumerate(MODE_ORDER)}
    return summary.sort_values(["catalog_size", "mode"], key=lambda s: s.map(order) if s.name == "mode" else s)


def intent_change(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Cost change of `mode` vs baseline per intent and catalogue size (paired by task)."""
    rows = []
    for (size, intent), g in df.groupby(["catalog_size", "intent"]):
        b = g[g["mode"] == "baseline"].groupby("task_id")["billed_cost_usd"].sum()
        o = g[g["mode"] == mode].groupby("task_id")["billed_cost_usd"].sum()
        both = pd.concat([b, o], axis=1, join="inner")
        if len(both) and both.iloc[:, 0].sum() > 0:
            rows.append(
                {
                    "catalog_size": size,
                    "intent": INTENT_LABEL.get(intent, intent),
                    "change": both.iloc[:, 1].sum() / both.iloc[:, 0].sum() - 1,
                    "success": g[g["mode"] == mode]["success"].mean(),
                }
            )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------- charts
def _layout(
    fig: go.Figure,
    t: Theme,
    title: str,
    subtitle: str = "",
    height: int = 400,
    right: int = 24,
    bottom: int = 110,
    left: int = 64,
) -> go.Figure:
    top = 76 if subtitle else 52
    plot_h = max(120, height - top - bottom)
    fig.update_layout(
        title={
            "text": f"{title}<br><span style='font-size:12px;color:{t.ink2}'>{subtitle}</span>" if subtitle else title,
            "x": 0,
            "xanchor": "left",
            "font": {"size": 16, "color": t.ink},
        },
        paper_bgcolor=t.surface,
        plot_bgcolor=t.surface,
        height=height,
        font={"family": 'system-ui, -apple-system, "Segoe UI", sans-serif', "color": t.ink2, "size": 12},
        margin={"l": left, "r": right, "t": top, "b": bottom},
        # Legend sits a fixed 66 px under the plot, below the x-axis title, whatever the chart height.
        legend={
            "orientation": "h",
            "y": -66 / plot_h,
            "yanchor": "top",
            "x": 0,
            "font": {"color": t.ink2},
            "title": None,
            "traceorder": "normal",
        },
        hoverlabel={"bgcolor": t.surface, "font": {"color": t.ink}, "bordercolor": t.axis},
        barcornerradius=4,
    )
    axis = {
        "gridcolor": t.grid,
        "linecolor": t.axis,
        "zerolinecolor": t.axis,
        "tickfont": {"color": t.ink2},
        "title": {"font": {"color": t.ink2}},
        "showline": True,
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _size_label(n: object) -> str:
    return f"{int(n)} tools"  # non-numeric text keeps the axis categorical


def _modes(summary: pd.DataFrame) -> list[str]:
    return [m for m in MODE_ORDER if m in set(summary["mode"])]


LINE_HEIGHT = 440


def _end_labels(
    fig: go.Figure, t: Theme, xs: dict[str, object], ys: dict[str, float], fmt: str, y_top: float, plot_px: float
) -> None:
    """Direct labels at line ends, in text ink, pushed apart vertically when two would overlap."""
    min_gap = 17  # px between label baselines
    order = sorted(ys, key=lambda m: ys[m])  # bottom first, so labels are pushed up, never under the axis
    placed: list[float] = []
    for mode in order:
        px = ys[mode] / y_top * plot_px if y_top else 0.0
        if placed and px - placed[-1] < min_gap:
            px = placed[-1] + min_gap
        placed.append(px)
        shift = px - (ys[mode] / y_top * plot_px if y_top else 0.0)
        fig.add_annotation(
            x=xs[mode],
            y=ys[mode],
            text=f"{MODE_LABEL[mode]}  {fmt.format(ys[mode])}",
            showarrow=False,
            xanchor="left",
            xshift=10,
            yshift=shift,
            font={"color": t.ink, "size": 12},
        )


def _plot_px(height: int, subtitle: bool = True, bottom: int = 110) -> float:
    return height - (76 if subtitle else 52) - bottom


def _cost_bars(summary: pd.DataFrame, t: Theme) -> go.Figure:
    """One catalogue size: one bar per mode with its CI (a line needs at least two sizes)."""
    fig = go.Figure()
    for mode in _modes(summary):
        r = summary[summary["mode"] == mode].iloc[0]
        fig.add_trace(
            go.Bar(
                x=[MODE_LABEL[mode]],
                y=[r["cost_per_1k"]],
                name=MODE_LABEL[mode],
                marker={"color": t.modes[mode], "line": {"color": t.surface, "width": 2}},
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [r["cost_per_1k_hi"] - r["cost_per_1k"]],
                    "arrayminus": [r["cost_per_1k"] - r["cost_per_1k_lo"]],
                    "color": t.ink2,
                    "thickness": 1.5,
                    "width": 6,
                },
                text=[f"${r['cost_per_1k']:.2f}"],
                textposition="inside",
                insidetextanchor="start",
                textfont={"color": "#ffffff", "size": 12},
                hovertemplate=f"${{y:.3f}} per 1k tasks<br>95% CI ${r['cost_per_1k_lo']:.3f}–${r['cost_per_1k_hi']:.3f}"
                "<extra>" + MODE_LABEL[mode] + "</extra>",
            )
        )
    fig.update_layout(bargap=0.45, showlegend=False)
    fig.update_yaxes(title="USD per 1,000 successful tasks", rangemode="tozero")
    size = int(summary["catalog_size"].iloc[0])
    return _layout(
        fig,
        t,
        f"Cost per successful task at {size} tools",
        "Lower is better · error bars are 95% bootstrap CIs over tasks",
        bottom=60,
    )


def fig_cost_vs_size(summary: pd.DataFrame, t: Theme) -> go.Figure:
    if summary["catalog_size"].nunique() == 1:
        return _cost_bars(summary, t)
    fig = go.Figure()
    sizes = [_size_label(x) for x in sorted(summary["catalog_size"].unique())]
    last_x, last_y = {}, {}
    for mode in _modes(summary):
        s = summary[summary["mode"] == mode].sort_values("catalog_size")
        fig.add_trace(
            go.Scatter(
                x=s["catalog_size"].map(_size_label),
                y=s["cost_per_1k"],
                name=MODE_LABEL[mode],
                mode="lines+markers",
                line={"color": t.modes[mode], "width": 2},
                marker={"size": 9, "line": {"color": t.surface, "width": 2}},
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": s["cost_per_1k_hi"] - s["cost_per_1k"],
                    "arrayminus": s["cost_per_1k"] - s["cost_per_1k_lo"],
                    "color": t.modes[mode],
                    "thickness": 1.5,
                    "width": 4,
                },
                customdata=np.stack([s["cost_per_1k_lo"], s["cost_per_1k_hi"], s["success_rate"] * 100], axis=1),
                hovertemplate="%{x}: $%{y:.3f} per 1k tasks<br>95% CI $%{customdata[0]:.3f}–$%{customdata[1]:.3f}"
                "<br>success %{customdata[2]:.0f}%<extra>" + MODE_LABEL[mode] + "</extra>",
            )
        )
        last_x[mode], last_y[mode] = _size_label(s["catalog_size"].iloc[-1]), s["cost_per_1k"].iloc[-1]
    y_top = float(summary["cost_per_1k_hi"].max()) * 1.08
    fig.update_yaxes(range=[0, y_top])
    _end_labels(fig, t, last_x, last_y, "${:.2f}", y_top, _plot_px(LINE_HEIGHT))
    fig.update_xaxes(title="Tools in the catalogue", type="category", categoryorder="array", categoryarray=sizes)
    fig.update_yaxes(title="USD per 1,000 successful tasks", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    return _layout(
        fig, t, "Cost per successful task", "Lower is better · error bars are 95% bootstrap CIs over tasks", right=190
    )


def fig_tokens_vs_size(summary: pd.DataFrame, t: Theme) -> go.Figure:
    fig = go.Figure()
    last_x, last_y = {}, {}
    for mode in _modes(summary):
        s = summary[summary["mode"] == mode].sort_values("catalog_size")
        fig.add_trace(
            go.Scatter(
                x=s["catalog_size"].map(_size_label),
                y=s["tokens_per_success"],
                name=MODE_LABEL[mode],
                mode="lines+markers",
                line={"color": t.modes[mode], "width": 2},
                marker={"size": 9, "line": {"color": t.surface, "width": 2}},
                hovertemplate="%{x}: %{y:,.0f} tokens<extra>" + MODE_LABEL[mode] + "</extra>",
            )
        )
        last_x[mode], last_y[mode] = _size_label(s["catalog_size"].iloc[-1]), s["tokens_per_success"].iloc[-1]
    y_top = float(summary["tokens_per_success"].max()) * 1.08
    fig.update_yaxes(range=[0, y_top])
    _end_labels(fig, t, last_x, last_y, "{:,.0f}", y_top, _plot_px(LINE_HEIGHT))
    sizes = [_size_label(x) for x in sorted(summary["catalog_size"].unique())]
    fig.update_xaxes(title="Tools in the catalogue", type="category", categoryorder="array", categoryarray=sizes)
    fig.update_yaxes(title="Tokens per successful task", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    return _layout(
        fig, t, "Tokens per successful task", "Input + output · fewer tokens is not always cheaper", right=190
    )


def fig_cost_breakdown(summary: pd.DataFrame, t: Theme) -> go.Figure:
    s = summary.copy()
    s["config"] = s["catalog_size"].astype(str) + " tools · " + s["mode"].map(MODE_LABEL)
    s = s.iloc[::-1]  # first row at the top
    fig = go.Figure()
    for comp in COMPONENTS:
        fig.add_trace(
            go.Bar(
                y=s["config"],
                x=s[f"{comp} per 1k"],
                name=comp.capitalize(),
                orientation="h",
                marker={"color": t.components[comp], "line": {"color": t.surface, "width": 2}},
                hovertemplate="%{y}<br>" + comp + ": $%{x:.3f} per 1k tasks<extra></extra>",
            )
        )
    totals = s[[f"{c} per 1k" for c in COMPONENTS]].sum(axis=1)
    for y, total in zip(s["config"], totals, strict=True):
        fig.add_annotation(
            x=total,
            y=y,
            text=f"${total:.2f}",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font={"color": t.ink, "size": 12},
        )
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_xaxes(title="USD per 1,000 successful tasks")
    fig.update_yaxes(title=None, showline=False)
    return _layout(
        fig,
        t,
        "Where the money goes",
        "Uncached input costs 10× cached input on GPT-5.6; output costs 6× uncached input",
        height=max(320, 46 * len(s) + 170),
        right=64,
        left=230,
    )


def success_varies(summary: pd.DataFrame) -> bool:
    return summary["success_rate"].round(4).nunique() > 1


def fig_tradeoff(summary: pd.DataFrame, t: Theme) -> go.Figure:
    fig = go.Figure()
    for mode in _modes(summary):
        s = summary[summary["mode"] == mode].sort_values("catalog_size")
        labels = s["catalog_size"].map(_size_label)
        fig.add_trace(
            go.Scatter(
                x=s["cost_per_1k"],
                y=s["success_rate"] * 100,
                name=MODE_LABEL[mode],
                mode="lines+markers+text",
                text=["" for _ in labels[:-1]] + [labels.iloc[-1]],
                textposition="top center",
                textfont={"color": t.ink2, "size": 11},
                customdata=labels,
                line={"color": t.modes[mode], "width": 2},
                marker={"color": t.modes[mode], "size": 11, "line": {"color": t.surface, "width": 2}},
                hovertemplate="%{customdata}: $%{x:.3f} per 1k tasks, %{y:.1f}% success<extra>"
                + MODE_LABEL[mode]
                + "</extra>",
            )
        )
    fig.update_xaxes(title="USD per 1,000 successful tasks (lower is better)", rangemode="tozero")
    fig.update_yaxes(title="Task success (%)", range=[max(0, summary["success_rate"].min() * 100 - 10), 102])
    return _layout(
        fig,
        t,
        "Success vs. cost as the catalogue grows",
        "Each path runs from the smallest to the largest catalogue · best is top-left",
    )


def fig_intent_heatmap(changes: pd.DataFrame, t: Theme, mode: str) -> go.Figure:
    pivot = changes.pivot(index="intent", columns="catalog_size", values="change").sort_index()
    z = pivot.to_numpy() * 100
    finite = np.abs(z[np.isfinite(z)]) if z.size else np.array([])
    lim = max(10.0, float(finite.max())) if finite.size else 10.0
    neg, mid, pos = t.diverging
    xs, ys = [f"{c} tools" for c in pivot.columns], list(pivot.index)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=xs,
            y=ys,
            zmin=-lim,
            zmax=lim,
            zmid=0,
            colorscale=[[0, neg], [0.5, mid], [1, pos]],
            xgap=2,
            ygap=2,
            colorbar={
                "title": {"text": "vs baseline", "font": {"color": t.ink2}},
                "ticksuffix": "%",
                "tickfont": {"color": t.ink2},
                "outlinewidth": 0,
            },
            hovertemplate="%{y} · %{x}: %{z:+.1f}% cost vs baseline<extra></extra>",
        )
    )
    for i, y in enumerate(ys):  # labels in white on the deep ends of the scale, ink elsewhere
        for j, x in enumerate(xs):
            v = z[i][j]
            if not np.isnan(v):
                strong = abs(v) > 0.5 * lim if t is LIGHT else abs(v) > 0.65 * lim
                fig.add_annotation(
                    x=x,
                    y=y,
                    text=f"{v:+.0f}%",
                    showarrow=False,
                    font={"size": 12, "color": "#ffffff" if strong else t.ink},
                )
    fig.update_xaxes(showgrid=False, showline=False)
    fig.update_yaxes(showgrid=False, showline=False, autorange="reversed")
    return _layout(
        fig,
        t,
        f"Cost change by task type: {MODE_LABEL[mode]}",
        "Blue: cheaper than the baseline · red: more expensive · paired by task",
        height=max(300, 34 * len(pivot) + 120),
        right=24,
        bottom=48,
        left=190,
    )


def _grouped_bars(
    summary: pd.DataFrame, t: Theme, col: str, title: str, subtitle: str, ytitle: str, fmt: str, pct: bool = False
) -> go.Figure:
    fig = go.Figure()
    for mode in _modes(summary):
        s = summary[summary["mode"] == mode].sort_values("catalog_size")
        y = s[col] * (100 if pct else 1)
        fig.add_trace(
            go.Bar(
                x=s["catalog_size"].map(_size_label),
                y=y,
                name=MODE_LABEL[mode],
                marker={"color": t.modes[mode], "line": {"color": t.surface, "width": 2}},
                text=[fmt.format(v) for v in y],
                textposition="outside",
                textfont={"color": t.ink, "size": 11},
                hovertemplate="%{x}: " + fmt.replace("{:", "%{y:") + "<extra>" + MODE_LABEL[mode] + "</extra>",
            )
        )
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(title=ytitle, rangemode="tozero")
    fig.update_xaxes(title=None)
    return _layout(fig, t, title, subtitle)


def fig_cache(summary: pd.DataFrame, t: Theme) -> go.Figure:
    return _grouped_bars(
        summary,
        t,
        "cache_hit",
        "Share of input served from the prompt cache",
        "Prompts under 1,024 tokens are never cached",
        "Cached input (%)",
        "{:.0f}%",
        pct=True,
    )


def fig_tools(summary: pd.DataFrame, t: Theme) -> go.Figure:
    return _grouped_bars(
        summary,
        t,
        "tools_exposed",
        "Tools sent to the model per call",
        "TokenOS stays near a dozen as the catalogue grows",
        "Tools in context",
        "{:.0f}",
    )


def calls_frame(calls: pd.DataFrame) -> pd.DataFrame:
    """Per-call rows from calls.csv or from the database to one shape (planned_* columns, retry as bool)."""
    df = calls.copy()
    if "breakdown" in df and "planned_tool_schema" not in df:
        for part in ("system", "tool_schema", "task", "trajectory"):
            df[f"planned_{part}"] = df["breakdown"].map(lambda b, p=part: (b or {}).get(p, 0))
    df["retry"] = df["retry"].fillna(False).astype(bool)
    return df


def estimate_error(calls: pd.DataFrame) -> pd.DataFrame:
    """Median and 90th-percentile absolute error of planned vs provider input tokens, per mode."""
    df = calls[(~calls["retry"]) & (calls["input_tokens"] > 0)].copy()
    df["abs_err"] = (df["planned_input_tokens"] - df["input_tokens"]).abs()
    df["rel_err"] = df["abs_err"] / df["input_tokens"]
    g = df.groupby("mode")
    out = pd.DataFrame(
        {
            "calls": g.size(),
            "median_abs_error": g["abs_err"].median(),
            "p90_abs_error": g["abs_err"].quantile(0.9),
            "median_rel_error": g["rel_err"].median(),
        }
    ).reset_index()
    return out.sort_values("mode", key=lambda s: s.map({m: i for i, m in enumerate(MODE_ORDER)}))


def fig_estimate_accuracy(calls: pd.DataFrame, t: Theme) -> go.Figure:
    """Every LLM call: TokenOS's planned input tokens against the provider's count.

    Points on the diagonal mean the planner's threshold decisions are made in the
    provider's real tokens; luna-check showed what happens when they are not.
    """
    df = calls[(~calls["retry"]) & (calls["input_tokens"] > 0)]
    fig = go.Figure()
    top = float(max(df["planned_input_tokens"].max(), df["input_tokens"].max())) * 1.05 if len(df) else 1.0
    fig.add_trace(
        go.Scatter(
            x=[0, top],
            y=[0, top],
            mode="lines",
            line={"color": t.ink2, "width": 1, "dash": "dash"},
            name="Planned = actual",
            hoverinfo="skip",
        )
    )
    errs = estimate_error(calls).set_index("mode") if len(df) else pd.DataFrame()
    for mode in [m for m in MODE_ORDER if m in set(df["mode"])]:
        s = df[df["mode"] == mode]
        med = errs.loc[mode, "median_abs_error"] if mode in errs.index else float("nan")
        fig.add_trace(
            go.Scatter(
                x=s["planned_input_tokens"],
                y=s["input_tokens"],
                mode="markers",
                name=f"{MODE_LABEL[mode]} · median error {med:,.0f}",
                marker={"color": t.modes[mode], "size": 8, "opacity": 0.75, "line": {"color": t.surface, "width": 2}},
                customdata=np.stack([s["task_id"], s["step"]], axis=1) if len(s) else None,
                hovertemplate="%{customdata[0]}, call %{customdata[1]}<br>planned %{x:,}<br>provider %{y:,}"
                "<extra>" + MODE_LABEL[mode] + "</extra>",
            )
        )
    fig.add_shape(
        type="line",
        x0=0,
        x1=top,
        y0=1024,
        y1=1024,
        line={"color": t.axis, "width": 1},
    )
    fig.add_annotation(
        x=0,
        y=1024,
        xanchor="left",
        yanchor="bottom",
        text="1,024-token cache minimum",
        showarrow=False,
        font={"color": t.ink2, "size": 11},
    )
    low = float(min(df["planned_input_tokens"].min(), df["input_tokens"].min())) if len(df) else 1.0
    if low > 0 and top / low > 8:  # baseline at 250 tools is ~30x TokenOS: log axes keep both readable
        rng = [np.log10(low * 0.8), np.log10(top)]
        fig.data[0].update(x=[low * 0.8, top], y=[low * 0.8, top])
        fig.layout.shapes[0].update(x0=low * 0.8)
        fig.layout.annotations[0].update(x=np.log10(low * 0.8), y=np.log10(1024))  # log axes: log10 coordinates
        ticks = [v for v in (250, 500, 1000, 2000, 5000, 10_000, 20_000, 50_000) if low * 0.8 <= v <= top]
        log_axis = {"type": "log", "range": rng, "tickvals": ticks, "ticktext": [f"{v:,}" for v in ticks]}
        fig.update_xaxes(title="Planned input tokens (log scale)", **log_axis)
        fig.update_yaxes(title="Provider-counted input tokens (log scale)", **log_axis)
    else:
        fig.update_xaxes(title="Planned input tokens", range=[0, top], rangemode="tozero")
        fig.update_yaxes(title="Provider-counted input tokens", range=[0, top], rangemode="tozero")
    return _layout(
        fig,
        t,
        "Token estimates against the provider's count",
        "One point per LLM call · on the dashed line, cache decisions are made in real tokens",
        height=460,
    )


def fig_run_steps(usage: pd.DataFrame, t: Theme) -> go.Figure:
    """One run: planned input per call by component, with provider input and cached tokens as lines."""
    usage = calls_frame(usage)
    parts = ["system", "tool_schema", "task", "trajectory"]
    names = {"system": "System prompt", "tool_schema": "Tool definitions", "task": "Task", "trajectory": "History"}
    # The parts are ordered by position in the prompt, so one ordinal blue ramp (not new hues) encodes them.
    colors = (
        ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"] if t is LIGHT else ["#9dc8f7", "#6aabf1", "#257de0", "#1757ac"]
    )
    fig = go.Figure()
    steps = usage["step"].astype(str) + (usage["retry"].map({True: " (retry)", False: ""}))
    for p, c in zip(parts, colors, strict=True):
        fig.add_trace(
            go.Bar(
                x=steps,
                y=usage[f"planned_{p}"],
                name=names[p],
                marker={"color": c, "line": {"color": t.surface, "width": 2}},
                hovertemplate="step %{x}: %{y:,} tokens<extra>" + names[p] + "</extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=usage["input_tokens"],
            name="Provider input",
            mode="lines+markers",
            line={"color": t.ink, "width": 2},
            marker={"size": 8, "color": t.ink, "line": {"color": t.surface, "width": 2}},
            hovertemplate="step %{x}: %{y:,} tokens<extra>Provider input</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=usage["cached_input_tokens"],
            name="Provider cached",
            mode="lines+markers",
            line={"color": t.ink2, "width": 2, "dash": "dash"},
            marker={"size": 8, "color": t.ink2, "symbol": "diamond", "line": {"color": t.surface, "width": 2}},
            hovertemplate="step %{x}: %{y:,} cached<extra>Provider cached</extra>",
        )
    )
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_xaxes(title="LLM call", type="category")
    fig.update_yaxes(title="Input tokens", rangemode="tozero")
    return _layout(
        fig,
        t,
        "Input per call: plan by component, and what the provider counted",
        "Bars are the planned prompt · lines are provider input and the cached part",
    )
