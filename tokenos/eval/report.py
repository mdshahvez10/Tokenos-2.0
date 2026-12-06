"""Standalone HTML report for an evaluation: the dashboard's charts in one file.

    python -m tokenos.eval.report results/luna-v1.0            # writes results/luna-v1.0/report.html
    python -m tokenos.eval.report results/luna-v1.0 --offline  # embeds plotly.js (~4.6 MB) for no-internet viewing
    python -m tokenos.eval.report results/luna-v1.0 --markdown # also prints the results table as Markdown

The eval CLI writes report.html automatically after every evaluation.
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import pandas as pd

from tokenos.eval.charts import (
    LIGHT,
    MODE_LABEL,
    calls_frame,
    error_summary,
    fig_cache,
    fig_cost_breakdown,
    fig_cost_vs_size,
    fig_estimate_accuracy,
    fig_intent_heatmap,
    fig_tokens_vs_size,
    fig_tools,
    fig_tradeoff,
    intent_change,
    normalize,
    success_varies,
    summarize,
)


def _num(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:,.0f}"


def _table(summary: pd.DataFrame) -> str:
    head = (
        "<tr><th>Tools</th><th>Mode</th><th>Success</th><th>Tokens / task</th><th>$ / 1k tasks</th>"
        "<th>95% CI</th><th>vs baseline</th><th>Cache hit</th></tr>"
    )
    body = []
    for _, r in summary.iterrows():
        vs = (
            ""
            if pd.isna(r["vs_baseline"])
            else (f"{r['vs_baseline']:+.0%} [{r['vs_baseline_lo']:+.0%}, {r['vs_baseline_hi']:+.0%}]")
        )
        body.append(
            f"<tr><td>{r['catalog_size']}</td><td>{html.escape(MODE_LABEL[r['mode']])}</td>"
            f"<td>{r['successes']}/{r['runs']}</td><td>{_num(r['tokens_per_success'])}</td>"
            f"<td>${r['cost_per_1k']:.3f}</td><td>${r['cost_per_1k_lo']:.3f}–${r['cost_per_1k_hi']:.3f}</td>"
            f"<td>{vs}</td><td>{r['cache_hit']:.0%}</td></tr>"
        )
    return f"<table>{head}{''.join(body)}</table>"


def markdown_table(summary: pd.DataFrame) -> str:
    """The results table in Markdown, for a README, thesis or slide."""
    lines = [
        "| Tools | Mode | Success | Tokens / task | $ / 1k tasks | vs baseline [95% CI] | Cache hit |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        if r["mode"] == "baseline":
            vs = "reference"
        elif pd.isna(r["vs_baseline"]):
            vs = "–"
        else:
            vs = f"**{r['vs_baseline']:+.0%}** [{r['vs_baseline_lo']:+.0%}, {r['vs_baseline_hi']:+.0%}]"
        lines.append(
            f"| {r['catalog_size']} | {MODE_LABEL[r['mode']]} | {r['successes']}/{r['runs']} | "
            f"{_num(r['tokens_per_success'])} | ${r['cost_per_1k']:.3f} | {vs} | {r['cache_hit']:.0%} |"
        )
    return "\n".join(lines)


def build_report(runs: pd.DataFrame, title: str, offline: bool = False, calls: pd.DataFrame | None = None) -> str:
    df = normalize(runs)
    summary = summarize(df)
    figs = [fig_cost_vs_size(summary, LIGHT), fig_tokens_vs_size(summary, LIGHT), fig_cost_breakdown(summary, LIGHT)]
    if success_varies(summary):
        figs.append(fig_tradeoff(summary, LIGHT))
    figs.append(fig_cache(summary, LIGHT))
    if summary["tools_exposed"].notna().any():
        figs.append(fig_tools(summary, LIGHT))
    if "baseline" in set(df["mode"]):
        for mode in ("tokenos", "tokenos_lean"):
            if mode in set(df["mode"]):
                changes = intent_change(df, mode)
                if not changes.empty:
                    figs.append(fig_intent_heatmap(changes, LIGHT, mode))
    if calls is not None and not calls.empty:
        figs.append(fig_estimate_accuracy(calls_frame(calls), LIGHT))
    parts = []
    for i, fig in enumerate(figs):
        js = (True if offline else "cdn") if i == 0 else False
        parts.append(f"<div class='card'>{fig.to_html(full_html=False, include_plotlyjs=js)}</div>")
    n_err, err_msg = error_summary(df)
    warning = (
        f"<div class='warn'>{n_err} of {len(df)} runs ended with an error and count as failures. "
        f"Most common: {html.escape(err_msg)}</div>"
        if n_err
        else ""
    )
    meta = (
        f"{df['model'].iloc[0]} · {df['task_id'].nunique()} tasks · {int(df['repeat'].max()) + 1} repeat(s) · "
        f"catalogues {', '.join(str(s) for s in sorted(df['catalog_size'].unique()))} · {len(df)} runs"
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #f9f9f9; color: #191919;
       margin: 0; padding: 32px; }}
h1 {{ font-size: 24px; margin: 0 0 4px; }} .meta {{ color: #666; margin-bottom: 24px; }}
.card {{ background: #fff; border: 1px solid rgba(11,11,11,0.10); border-radius: 12px; padding: 12px;
        margin-bottom: 20px; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 14px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e7e7e7; }}
th {{ color: #666; font-weight: 600; }}
.warn {{ background: #fff4e5; border: 1px solid #f2a600; border-radius: 8px; padding: 10px 14px; margin-bottom: 20px; }}
</style></head><body>
<h1>{html.escape(title)}</h1><div class="meta">{html.escape(meta)} · costs are USD per 1,000 successful tasks</div>
{warning}<div class="card">{_table(summary)}</div>
{"".join(parts)}
</body></html>"""


def write_report(run_dir: Path, offline: bool = False) -> Path:
    runs = pd.read_csv(run_dir / "runs.csv")
    calls_path = run_dir / "calls.csv"
    calls = pd.read_csv(calls_path) if calls_path.exists() else None
    out = run_dir / "report.html"
    out.write_text(build_report(runs, f"TokenOS evaluation: {run_dir.name}", offline, calls), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="folder holding runs.csv, e.g. results/luna-v1.0")
    p.add_argument("--offline", action="store_true", help="embed plotly.js so the file opens without internet")
    p.add_argument("--markdown", action="store_true", help="also print the results table as Markdown")
    a = p.parse_args(argv)
    print(f"wrote {write_report(a.run_dir, a.offline)}")
    if a.markdown:
        print()
        print(markdown_table(summarize(normalize(pd.read_csv(a.run_dir / "runs.csv")))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
