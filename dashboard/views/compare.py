"""Compare runs: strategy curves, metrics and differing settings of up to seven saved runs."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import (
    RUN_COLORS,
    all_runs,
    card,
    get_run,
    inr_full,
    log_axis,
    num,
    page_header,
    pct,
    section,
    short_date,
    show,
    style,
)

from backtester.runstore import config_differences, headline_runs

page_header(
    "All saved runs",
    "Compare runs",
    "Put any saved runs side by side: their strategy curves, their metrics, and only the "
    "settings that differ between them.",
)

runs, _ = all_runs()
if len(runs) < 2:
    st.info("Save at least two runs (for example a frictionless one) to compare them here.")
    st.stop()

heads = headline_runs(runs)
default = [r for r in (heads.get("in_sample"), heads.get("oos_v1"), heads.get("oos_v2")) if r]
with card("cmp-pick"):
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    chosen = c1.multiselect(
        "Runs",
        runs,
        default=default or runs[:2],
        format_func=lambda r: r.label,
        max_selections=len(RUN_COLORS),
    )
    log_scale = c2.toggle("Log scale", value=True, key="cmp_log")

if not chosen:
    st.caption("Pick at least one run.")
    st.stop()

loaded = [get_run(r) for r in chosen]
names = [r.info.label for r in loaded]
# Two runs can share a label (same settings, run twice): add the time to tell them apart.
if len(set(names)) < len(names):
    names = [
        f"{n} ({r.info.created_at:%d %b %H:%M})" if r.info.created_at else r.info.run_id
        for n, r in zip(names, loaded, strict=True)
    ]

with card("cmp-curves"):
    section(
        "Strategy value",
        "Each run starts from its own capital on its own start date.",
    )
    fig = go.Figure()
    for i, (r, n) in enumerate(zip(loaded, names, strict=True)):
        eq = r.equity["strategy"] / 1e5
        fig.add_trace(
            go.Scatter(
                x=eq.index,
                y=eq,
                name=n,
                mode="lines",
                line=dict(color=RUN_COLORS[i], width=2),
                hovertemplate="₹%{y:,.2f} L<extra>" + n + "</extra>",
            )
        )
    style(fig, 420, "value, ₹ lakh" + (" (log)" if log_scale else ""))
    if log_scale:
        log_axis(fig)
    fig.update_layout(legend=dict(font=dict(size=11)))
    show(fig)

ROWS = [
    ("Period", lambda r, m: f"{short_date(r.info.start)} → {short_date(r.info.end)}"),
    ("CAGR", lambda r, m: pct(m.get("cagr"), 2)),
    (
        "vs equal weight",
        lambda r, m: pct(
            (m.get("cagr") or 0) - (r.metrics.get("equal_weight", {}).get("cagr") or 0),
            1,
            sign=True,
        ),
    ),
    ("Volatility", lambda r, m: pct(m.get("annualized_volatility"), 2)),
    ("Sharpe (rf 0%)", lambda r, m: num(m.get("sharpe"))),
    ("Max drawdown", lambda r, m: pct(m.get("max_drawdown"), 2)),
    ("Turnover / year", lambda r, m: pct(m.get("annual_turnover"), 0)),
    ("Total costs", lambda r, m: inr_full(m.get("total_costs"))),
    ("Cost drag / year", lambda r, m: pct(m.get("annual_cost_drag"), 2)),
    ("End value", lambda r, m: inr_full(m.get("end_value"))),
    ("Commit", lambda r, m: r.info.short_commit),
]
with card("cmp-metrics"):
    section("Strategy metrics")
    table = pd.DataFrame(
        {
            n: {label: f(r, r.metrics.get("strategy", {})) for label, f in ROWS}
            for r, n in zip(loaded, names, strict=True)
        }
    )
    st.dataframe(table, width="stretch", height=36 * (len(ROWS) + 1))
with card("cmp-settings"):
    section("Settings that differ", "Paths are left out; they differ between machines.")
    # Frictionless is a command-line flag, saved in the manifest rather than the config.
    diff = config_differences(
        {
            n: {**r.backtest_config, "frictionless (flag)": r.info.frictionless}
            for r, n in zip(loaded, names, strict=True)
        }
    )
    if len(loaded) < 2:
        st.caption("Pick a second run to see what differs.")
    elif diff.empty:
        st.caption("The backtest settings are identical; only the code or data can differ.")
    else:
        st.dataframe(diff, width="stretch")
