"""Backtest dashboard: browse, inspect and compare saved runs.

Start it from the repo root:

    uv run streamlit run dashboard/app.py

It is a VIEWER. It reads the run folders written by scripts/run_momentum.py (docs/REPORTING.md)
and never runs a backtest, never reads price data and has no parameter controls. So it cannot
be used to tune the strategy, and it cannot touch the out-of-sample period: a run only exists
if a script made it, and runs that reach past their in-sample end date are hidden unless you
switch them on. All the loading logic lives in src/backtester/runstore.py (tested); this file
is layout and charts only.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml
from plotly.subplots import make_subplots

from backtester.config import REPO_ROOT, load_config
from backtester.runstore import (
    Run,
    RunInfo,
    calendar_year_returns,
    config_differences,
    costs_by_year,
    finite,
    holdings_by_rebalance,
    list_runs,
    load_run,
    membership_matrix,
    monthly_grid,
    positions_after_fills,
    rolling_returns,
)

# ----- look ------------------------------------------------------------------------------------

# Same colour per series as the saved PNGs (reporting.SERIES_COLORS), so a run looks the same
# everywhere. Checked for colour-blind separation; lines are also named in legends and tooltips.
SERIES_COLORS = {"strategy": "#257de0", "equal_weight": "#f47230", "nifty100": "#00b894"}
# Colours for different RUNS on the compare tab: a fixed order, never cycled (max 8 runs).
RUN_COLORS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
FEES_COLOR, SLIPPAGE_COLOR = "#6a4ce2", "#f2a600"
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#ececec", "#bdbdbd"
UP, DOWN = "#0a7d2c", "#c62828"  # text colour for better / worse deltas (always with an arrow)
# Diverging red -> neutral grey -> blue for returns: losses red, gains blue.
DIVERGING = [[0.0, "#ec4647"], [0.5, "#efefef"], [1.0, "#257de0"]]
# Sequential single hue for pick rank: rank 1 darkest.
RANK_SCALE = [[0.0, "#0d4a99"], [0.5, "#5a9be6"], [1.0, "#cfe2f8"]]
SHORT_LABELS = {"strategy": "Strategy", "equal_weight": "Equal weight", "nifty100": "Nifty 100"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

CSS = """
<style>
  .block-container {padding-top: 2.2rem; max-width: 1400px;}
  [data-testid="stSidebar"] {border-right: 1px solid #ececec;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  .run-title {font-size: 1.7rem; font-weight: 650; color: #191919; margin: 0;}
  .run-sub {color: #666; font-size: 0.92rem; margin: 0.15rem 0 0.6rem 0;}
  .pill {display: inline-block; padding: 0.12rem 0.6rem; margin: 0 0.35rem 0.35rem 0;
         border-radius: 999px; font-size: 0.78rem; font-weight: 550; border: 1px solid;}
  .pill-ok {color: #0a5d22; background: #eaf6ee; border-color: #bfe3ca;}
  .pill-info {color: #1d4f91; background: #eef4fc; border-color: #c9dcf5;}
  .pill-warn {color: #7a4a00; background: #fff5e0; border-color: #f3d79b;}
  .pill-muted {color: #555; background: #f4f4f4; border-color: #e2e2e2;}
  .kpi {border: 1px solid #ececec; border-radius: 12px; padding: 0.85rem 1rem 0.75rem;
        background: #ffffff; height: 100%; box-shadow: 0 1px 2px rgba(0,0,0,0.03);}
  .kpi-label {font-size: 0.78rem; color: #666; text-transform: uppercase;
              letter-spacing: 0.04em; font-weight: 600;}
  .kpi-value {font-size: 1.65rem; font-weight: 650; color: #191919; line-height: 1.25;
              margin: 0.15rem 0 0.25rem; font-variant-numeric: tabular-nums;}
  .kpi-delta {font-size: 0.8rem; white-space: nowrap; color: #666; line-height: 1.45;
              font-variant-numeric: tabular-nums;}
  .caveat {font-size: 0.8rem; color: #666; border-left: 3px solid #e2e2e2;
           padding: 0.2rem 0 0.2rem 0.7rem; margin: 0.6rem 0 0.2rem;}
  .stTabs [data-baseweb="tab-list"] {gap: 0.4rem;}
  .stTabs [data-baseweb="tab"] {padding: 0.45rem 0.9rem;}
  .pick {display: flex; justify-content: space-between; align-items: center;
         border: 1px solid #ececec; border-radius: 10px; padding: 0.45rem 0.75rem;
         margin-bottom: 0.4rem; font-variant-numeric: tabular-nums;}
  .pick-rank {color: #666; font-size: 0.8rem; width: 1.8rem;}
  .pick-sym {font-weight: 600; flex: 1;}
  .pick-qty {color: #666; font-size: 0.85rem;}
  .tag-new {color: #1d4f91; background: #eef4fc; border-radius: 6px; padding: 0 0.35rem;
            font-size: 0.72rem; margin-left: 0.4rem; font-weight: 600;}
</style>
"""


# ----- formatting --------------------------------------------------------------------------------


def pct(x: float | None, digits: int = 1, sign: bool = False) -> str:
    """Format a fraction as a percentage; a dash when missing."""
    v = finite(x)
    if v is None:
        return "–"
    return f"{v:+.{digits}%}" if sign else f"{v:.{digits}%}"


def num(x: float | None, digits: int = 2) -> str:
    """Format a number to ``digits`` decimals; a dash when missing."""
    v = finite(x)
    return "–" if v is None else f"{v:.{digits}f}"


def inr(x: float | None) -> str:
    """Rupees in lakh / crore, the way an Indian reader says them (₹72.0 L, ₹1.25 Cr)."""
    v = finite(x)
    if v is None:
        return "–"
    if abs(v) >= 1e7:
        return f"₹{v / 1e7:,.2f} Cr"
    if abs(v) >= 1e5:
        return f"₹{v / 1e5:,.1f} L"
    return f"₹{v:,.0f}"


def inr_full(x: float | None) -> str:
    """Full rupee amount with Indian digit grouping: 72,04,120."""
    v = finite(x)
    if v is None:
        return "–"
    neg, s = v < 0, f"{abs(v):.0f}"
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    out = ",".join([*groups, tail]) if groups else tail
    return f"{'-' if neg else ''}₹{out}"


def short_date(d: object) -> str:
    """Format a date as e.g. 09 Dec 2026; a dash when missing."""
    return "–" if d is None or pd.isna(d) else f"{pd.Timestamp(d):%d %b %Y}"


# ----- charts ------------------------------------------------------------------------------------


def base_layout(fig: go.Figure, height: int, y_title: str = "", hover: str = "x unified") -> None:
    """Apply the shared chart styling (fonts, grid, legend, hover) to ``fig``."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=12, color=TEXT),
        hovermode=hover,
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font_color=TEXT),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title_text=""),
    )
    fig.update_xaxes(
        showgrid=False, linecolor=AXIS, tickfont_color=TEXT_2, ticks="outside", tickcolor=AXIS
    )
    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        tickfont_color=TEXT_2,
        title_text=y_title,
        title_font_color=TEXT_2,
    )


def equity_chart(run: Run, series: list[str], log_scale: bool) -> go.Figure:
    """Equity curves of the chosen series, in rupees."""
    eq = run.equity[series] / 1e5
    fig = go.Figure()
    for s in series:
        fig.add_trace(
            go.Scatter(
                x=eq.index,
                y=eq[s],
                name=run.labels[s],
                mode="lines",
                line=dict(color=SERIES_COLORS.get(s), width=2),
                hovertemplate="₹%{y:,.2f} L<extra>" + run.labels[s] + "</extra>",
            )
        )
    # Shade the strategy's worst drawdown (peak -> trough), so the headline number has a place.
    m = run.metrics.get("strategy", {})
    if "strategy" in series and m.get("max_drawdown_peak") and m.get("max_drawdown_trough"):
        fig.add_vrect(
            x0=m["max_drawdown_peak"],
            x1=m["max_drawdown_trough"],
            fillcolor="#9e9e9e",
            opacity=0.10,
            line_width=0,
            layer="below",
            annotation_text=f"max drawdown {pct(m.get('max_drawdown'))}",
            annotation_position="top left",
            annotation_font=dict(size=11, color=TEXT_2),
        )
    base_layout(fig, 430, "value, ₹ lakh" + (" (log scale)" if log_scale else ""))
    if log_scale:
        fig.update_yaxes(type="log", tickformat=",.0f")
    fig.update_xaxes(
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(count=3, label="3Y", step="year", stepmode="backward"),
                dict(count=5, label="5Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ],
            bgcolor="#f4f4f4",
            activecolor="#dce9fa",
            font=dict(size=11),
            x=1,
            xanchor="right",
            y=1.08,
        )
    )
    return fig


def drawdown_chart(run: Run, series: list[str]) -> go.Figure:
    """Drawdown from the running peak for the chosen series."""
    fig = go.Figure()
    for s in series:
        fig.add_trace(
            go.Scatter(
                x=run.drawdown.index,
                y=run.drawdown[s],
                name=run.labels[s],
                mode="lines",
                line=dict(color=SERIES_COLORS.get(s), width=1.6),
                fill="tozeroy" if s == "strategy" else None,
                fillcolor="rgba(37,125,224,0.08)",
                hovertemplate="%{y:.1%}<extra>" + run.labels[s] + "</extra>",
            )
        )
    base_layout(fig, 260, "drawdown from peak")
    fig.update_yaxes(tickformat=".0%")
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    return fig


def heatmap_chart(grid: pd.DataFrame) -> go.Figure:
    """Years x months returns with the full-year return beside it, each on its own scale."""
    months = grid[list(range(1, 13))].to_numpy(dtype=float)
    year = grid[["Year"]].to_numpy(dtype=float)
    lim = np.nanmax(np.abs(months)) if np.isfinite(months).any() else 0.1
    ylim = np.nanmax(np.abs(year)) if np.isfinite(year).any() else 0.1
    years = [str(y) for y in grid.index]
    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.89, 0.11], horizontal_spacing=0.015, shared_yaxes=True
    )
    for col, z, names, zlim in ((1, months, MONTHS, lim), (2, year, ["Year"], ylim)):
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=names,
                y=years,
                zmin=-zlim,
                zmax=zlim,
                colorscale=DIVERGING,
                showscale=False,
                xgap=2,
                ygap=2,
                text=np.where(np.isfinite(z), np.char.mod("%.1f", np.nan_to_num(z) * 100), ""),
                texttemplate="%{text}",
                textfont=dict(size=11),
                hovertemplate="%{y} %{x}: %{z:.2%}<extra></extra>",
            ),
            row=1,
            col=col,
        )
    base_layout(fig, 60 + 34 * len(years), hover="closest")
    fig.update_yaxes(autorange="reversed", gridcolor="white", type="category")
    fig.update_xaxes(side="top", type="category", ticks="")
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    return fig


def annual_chart(run: Run, series: list[str]) -> go.Figure:
    """Calendar-year returns of the chosen series, side by side."""
    yr = calendar_year_returns(run.equity[series])
    fig = go.Figure()
    for s in series:
        fig.add_trace(
            go.Bar(
                x=yr.index.astype(str),
                y=yr[s],
                name=run.labels[s],
                marker=dict(
                    color=SERIES_COLORS.get(s), line=dict(color="white", width=2), cornerradius=4
                ),
                hovertemplate="%{x}: %{y:.1%}<extra>" + run.labels[s] + "</extra>",
            )
        )
    base_layout(fig, 330, "calendar-year return", hover="x unified")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    return fig


def rolling_chart(run: Run, series: list[str]) -> go.Figure:
    """Trailing 12-month return of the chosen series."""
    roll = rolling_returns(run.equity[series], 252)
    fig = go.Figure()
    for s in series:
        fig.add_trace(
            go.Scatter(
                x=roll.index,
                y=roll[s],
                name=run.labels[s],
                mode="lines",
                line=dict(color=SERIES_COLORS.get(s), width=1.6),
                hovertemplate="%{y:.1%}<extra>" + run.labels[s] + "</extra>",
            )
        )
    base_layout(fig, 300, "trailing 12-month return")
    fig.update_yaxes(tickformat=".0%")
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    return fig


# ----- page pieces -------------------------------------------------------------------------------


def kpi_card(
    label: str,
    value: str,
    deltas: list[tuple[str, float | None, bool | None]],
    fmt: Callable[[float], str],
) -> str:
    """One metric tile. Each delta is (vs-what, difference, higher_is_better or None=neutral)."""
    lines = []
    for name, diff, higher_better in deltas:
        d = finite(diff)
        if d is None:
            continue
        arrow = "▲" if d > 0 else ("▼" if d < 0 else "■")
        colour = TEXT_2
        if higher_better is not None and d != 0:
            colour = UP if (d > 0) == higher_better else DOWN
        lines.append(f'<span style="color:{colour}">{arrow} {fmt(d)}</span> vs {name}')
    body = "<br>".join(lines) if lines else "&nbsp;"
    return (
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-delta">{body}</div></div>'
    )


def kpi_row(run: Run) -> None:
    """Headline metric tiles, each compared with both benchmarks."""
    m = run.metrics
    s, ew, nf = m.get("strategy", {}), m.get("equal_weight", {}), m.get("nifty100", {})

    def diff(key: str, other: dict) -> float | None:
        a, b = finite(s.get(key)), finite(other.get(key))
        return None if a is None or b is None else a - b

    def vs(key: str, better: bool | None) -> list[tuple[str, float | None, bool | None]]:
        return [("EW", diff(key, ew), better), ("Nifty", diff(key, nf), better)]

    pp = lambda d: f"{d * 100:+.1f} pp"  # noqa: E731  (percentage points)
    tiles = [
        ("CAGR", pct(s.get("cagr")), vs("cagr", True), pp),
        ("Sharpe (rf 0%)", num(s.get("sharpe")), vs("sharpe", True), lambda d: f"{d:+.2f}"),
        ("Volatility", pct(s.get("annualized_volatility")), vs("annualized_volatility", None), pp),
        ("Max drawdown", pct(s.get("max_drawdown")), vs("max_drawdown", True), pp),
        (
            "End value",
            inr(s.get("end_value")),
            [("EW", diff("end_value", ew), True), ("Nifty", diff("end_value", nf), True)],
            lambda d: ("+" if d >= 0 else "−") + inr(abs(d)),
        ),
        (
            "Turnover / yr",
            pct(s.get("annual_turnover"), 0),
            [("EW", diff("annual_turnover", ew), None)],
            lambda d: f"{d * 100:+.0f} pp",
        ),
        (
            "Costs paid",
            inr(s.get("total_costs")),
            [("EW", diff("total_costs", ew), None)],
            lambda d: ("+" if d >= 0 else "−") + inr(abs(d)),
        ),
    ]
    cols = st.columns(len(tiles))
    for col, (label, value, deltas, fmt) in zip(cols, tiles, strict=True):
        col.markdown(kpi_card(label, value, deltas, fmt), unsafe_allow_html=True)


METRIC_ROWS = [
    ("Total return", "total_return", lambda v: pct(v)),
    ("CAGR", "cagr", lambda v: pct(v, 2)),
    ("Volatility (annualised)", "annualized_volatility", lambda v: pct(v, 2)),
    ("Sharpe (rf 0%)", "sharpe", lambda v: num(v)),
    ("Max drawdown", "max_drawdown", lambda v: pct(v, 2)),
    ("Drawdown peak", "max_drawdown_peak", short_date),
    ("Drawdown trough", "max_drawdown_trough", short_date),
    ("Recovered on", "max_drawdown_recovery", lambda v: short_date(v) if v else "not recovered"),
    ("Rebalances", "rebalances", lambda v: "–" if finite(v) is None else f"{v:.0f}"),
    ("Avg turnover / rebalance", "avg_turnover_per_rebalance", lambda v: pct(v)),
    ("Turnover / year", "annual_turnover", lambda v: pct(v, 0)),
    ("Fees", "total_fees", inr_full),
    ("Slippage", "total_slippage", inr_full),
    ("Total costs", "total_costs", inr_full),
    ("Cost drag / year", "annual_cost_drag", lambda v: pct(v, 2)),
    ("Start value", "start_value", inr_full),
    ("End value", "end_value", inr_full),
]


def metrics_table(run: Run) -> pd.DataFrame:
    """All saved metrics of a run as a display table, one column per series."""
    out = {}
    for s in run.series:
        m = run.metrics.get(s, {})
        out[run.labels[s]] = {label: fmt(m.get(key)) for label, key, fmt in METRIC_ROWS}
    return pd.DataFrame(out)


def header(run: Run) -> None:
    """Run title, period, universe size and status pills (sample, costs, commit)."""
    info = run.info
    st.markdown(f'<div class="run-title">{info.strategy_label}</div>', unsafe_allow_html=True)
    universe = run.manifest.get("universe_size")
    st.markdown(
        f'<div class="run-sub">{short_date(info.start)} → {short_date(info.end)}'
        + (f" · {universe} stocks" if universe else "")
        + f" · run <code>{info.run_id}</code></div>",
        unsafe_allow_html=True,
    )
    pills = []
    if info.out_of_sample:
        pills.append(("warn", "Reaches past the in-sample end"))
    else:
        pills.append(("ok", f"In-sample · ends by {short_date(info.in_sample_end)}"))
    if info.frictionless:
        pills.append(("muted", "Frictionless: no costs, no slippage"))
    else:
        bps = run.backtest_config.get("execution", {}).get("slippage_bps")
        pills.append(
            (
                "info",
                "With costs (placeholder rates)"
                + (f" · slippage {bps} bps" if bps is not None else ""),
            )
        )
    pills.append(("muted", f"commit {info.short_commit}"))
    if info.uncommitted_changes:
        pills.append(("warn", "Code had uncommitted changes"))
    st.markdown(
        "".join(f'<span class="pill pill-{k}">{t}</span>' for k, t in pills),
        unsafe_allow_html=True,
    )


# ----- tabs --------------------------------------------------------------------------------------


def tab_performance(run: Run, series: list[str], log_scale: bool) -> None:
    """Performance tab: equity curves, drawdowns and the full metrics table."""
    st.plotly_chart(equity_chart(run, series, log_scale), width="stretch")
    st.markdown("##### Drawdowns")
    st.plotly_chart(drawdown_chart(run, series), width="stretch")
    st.markdown("##### All metrics")
    st.dataframe(metrics_table(run), width="stretch", height=640)
    st.markdown(
        '<div class="caveat">The Nifty 100 line is a <b>price</b> index: no dividends and no '
        "costs, while the stocks are dividend-adjusted, so it is handicapped by about 1-1.5% a "
        "year. The equal-weight line uses the same stocks, engine, costs and rebalance dates as "
        "the strategy, so the gap between those two is stock selection alone.</div>",
        unsafe_allow_html=True,
    )


def tab_returns(run: Run, series: list[str]) -> None:
    """Returns tab: monthly heatmap, calendar-year bars and trailing 12-month return."""
    left, _ = st.columns([1, 3])
    pick = left.selectbox("Heatmap series", run.series, format_func=lambda s: run.labels[s])
    grid = monthly_grid(run.monthly, pick)
    if grid.empty:
        st.info("This run has no monthly returns file.")
    else:
        st.markdown(f"##### Monthly returns, % · {run.labels[pick]}")
        st.plotly_chart(heatmap_chart(grid), width="stretch")
        m = run.monthly[run.monthly["series"] == pick]["return"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Positive months", f"{(m > 0).mean():.0%}")
        c2.metric("Best month", pct(m.max()))
        c3.metric("Worst month", pct(m.min()))
        c4.metric("Median month", pct(m.median(), 2))
    st.markdown("##### Calendar-year returns")
    st.plotly_chart(annual_chart(run, series), width="stretch")
    st.markdown("##### Trailing 12-month return")
    st.plotly_chart(rolling_chart(run, series), width="stretch")


def tab_holdings(run: Run) -> None:
    """Holdings tab: what was held after each rebalance."""
    if run.rebalances.empty or "picks" not in run.rebalances:
        st.info("This run has no picks in rebalances.csv (only momentum runs record them).")
        return
    book = holdings_by_rebalance(run.rebalances, run.trades)
    positions = positions_after_fills(run.trades)
    dates = list(book.index)
    chosen = st.select_slider(
        "Rebalance (signal date: decided on this close, traded at the next open)",
        options=dates,
        value=dates[-1],
        format_func=lambda d: f"{d:%b %Y}",
    )
    row = book.loc[chosen]
    reb = run.rebalances.loc[chosen]

    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.markdown(f"##### Portfolio after {short_date(row['fill_date'])}")
        held = (
            positions.loc[row["fill_date"]]
            if pd.notna(row["fill_date"]) and row["fill_date"] in positions.index
            else pd.Series(dtype=float)
        )
        cards = []
        for rank, sym in enumerate(row["picks"], start=1):
            qty = held.get(sym)
            qty_txt = "–" if qty is None or pd.isna(qty) else f"{qty:,.0f} sh"
            new = '<span class="tag-new">NEW</span>' if sym in row["added"] else ""
            cards.append(
                f'<div class="pick"><span class="pick-rank">#{rank}</span>'
                f'<span class="pick-sym">{sym}{new}</span><span class="pick-qty">{qty_txt}</span>'
                "</div>"
            )
        st.markdown("".join(cards) or "No picks (in cash).", unsafe_allow_html=True)
        if row["removed"]:
            st.caption("Sold out of: " + ", ".join(row["removed"]))
        st.caption("Ranked by 12-1 momentum, strongest first. Equal weight each.")
    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Eligible stocks",
            f"{reb.get('eligible', float('nan')):.0f}"
            if finite(reb.get("eligible")) is not None
            else "–",
        )
        c2.metric("Turnover", pct(reb.get("turnover")))
        c3.metric(
            "Cost of this rebalance",
            inr_full((reb.get("commission") or 0) + (reb.get("slippage") or 0)),
        )
        matrix = membership_matrix(run.rebalances)
        counts = matrix.notna().sum().sort_values(ascending=False)
        top = counts.head(25)
        fig = go.Figure(
            go.Bar(
                x=top.values[::-1],
                y=top.index[::-1],
                orientation="h",
                marker=dict(color="#257de0", cornerradius=4),
                hovertemplate="%{y}: picked in %{x} months<extra></extra>",
            )
        )
        base_layout(fig, 26 * len(top) + 60, hover="closest")
        fig.update_xaxes(title_text="months in the portfolio", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(gridcolor="white")
        st.markdown("##### Most-held stocks")
        st.plotly_chart(fig, width="stretch")

    st.markdown("##### Who was held when")
    st.caption("Each cell is a month the stock was picked; darker = higher momentum rank.")
    order = counts.index[:40]
    sub = matrix[order].T
    fig = go.Figure(
        go.Heatmap(
            z=sub.to_numpy(dtype=float),
            x=sub.columns,
            y=sub.index,
            colorscale=RANK_SCALE,
            zmin=1,
            zmax=max(2, int(np.nanmax(sub.to_numpy(dtype=float)))),
            xgap=1,
            ygap=1,
            colorbar=dict(title="rank", thickness=10, len=0.5, dtick=1),
            hovertemplate="%{y}, %{x|%b %Y}: rank %{z}<extra></extra>",
        )
    )
    base_layout(fig, 18 * len(order) + 80, hover="closest")
    fig.update_yaxes(autorange="reversed", gridcolor="white", tickfont=dict(size=10))
    st.plotly_chart(fig, width="stretch")

    if "eligible" in run.rebalances:
        st.markdown("##### Eligible stocks at each rebalance")
        fig = go.Figure(
            go.Scatter(
                x=run.rebalances.index,
                y=run.rebalances["eligible"],
                mode="lines",
                line=dict(color="#257de0", width=2),
                hovertemplate="%{y} eligible<extra></extra>",
            )
        )
        base_layout(fig, 220, "stocks")
        st.plotly_chart(fig, width="stretch")


def tab_trades(run: Run) -> None:
    """Trades tab: every fill with price, quantity and costs."""
    trades = run.trades
    if trades.empty:
        st.info("This run made no trades.")
        return
    c1, c2, c3 = st.columns([2, 1, 2])
    symbols = c1.multiselect("Symbols", sorted(trades["symbol"].unique()), placeholder="All")
    side = c2.segmented_control(
        "Side", ["BUY", "SELL"], selection_mode="multi", default=["BUY", "SELL"]
    )
    lo, hi = trades["date"].min().date(), trades["date"].max().date()
    span = c3.slider("Dates", min_value=lo, max_value=hi, value=(lo, hi), format="MMM YYYY")
    view = trades[
        trades["date"].dt.date.between(*span)
        & trades["side"].isin(side or [])
        & (trades["symbol"].isin(symbols) if symbols else True)
    ]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Fills", f"{len(view):,}")
    k2.metric("Traded value", inr(view["gross_value"].sum()))
    k3.metric("Fees", inr_full(view["fees"].sum()))
    k4.metric("Slippage", inr_full(view["slippage"].sum()))
    st.dataframe(
        view.sort_values(["date", "side", "symbol"], ascending=[False, False, True]),
        width="stretch",
        hide_index=True,
        height=480,
        column_config={
            "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
            "symbol": "Symbol",
            "side": "Side",
            "quantity": st.column_config.NumberColumn(
                "Shares", format="%.2f" if run.info.frictionless else "%d"
            ),
            "fill_price": st.column_config.NumberColumn("Fill price (₹)", format="%.2f"),
            "gross_value": st.column_config.NumberColumn("Value (₹)", format="%,.0f"),
            "fees": st.column_config.NumberColumn("Fees (₹)", format="%.2f"),
            "slippage": st.column_config.NumberColumn("Slippage (₹)", format="%.2f"),
        },
    )
    st.download_button(
        "Download these trades (CSV)",
        view.to_csv(index=False).encode(),
        file_name=f"{run.info.run_id}_trades.csv",
        mime="text/csv",
    )


def tab_costs(run: Run) -> None:
    """Costs tab: turnover and costs per rebalance."""
    reb = run.rebalances
    if reb.empty or "turnover" not in reb:
        st.info("This run has no rebalance records.")
        return
    s = run.metrics.get("strategy", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total costs", inr_full(s.get("total_costs")))
    c2.metric("Fees / slippage", f"{inr(s.get('total_fees'))} / {inr(s.get('total_slippage'))}")
    c3.metric("Cost drag / year", pct(s.get("annual_cost_drag"), 2))
    c4.metric("Costs / starting capital", pct(s.get("costs_pct_of_initial_capital"), 1))
    if run.info.frictionless:
        st.caption("Frictionless run: costs are zero by construction.")
    else:
        st.caption("Cost rates are placeholders until verified (docs/COSTS.md).")

    st.markdown("##### Turnover at each rebalance")
    fig = go.Figure(
        go.Bar(
            x=reb.index,
            y=reb["turnover"],
            marker=dict(color="#257de0", cornerradius=3),
            hovertemplate="%{x|%b %Y}: %{y:.1%}<extra></extra>",
        )
    )
    avg = finite(s.get("avg_turnover_per_rebalance"))
    if avg is not None:
        fig.add_hline(
            y=avg,
            line_dash="dot",
            line_color=TEXT_2,
            annotation_text=f"average {avg:.0%}",
            annotation_position="top left",
            annotation_font=dict(size=11, color=TEXT_2),
        )
    base_layout(fig, 280, "(bought + sold) / 2 / equity", hover="closest")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    st.caption("The first bar is the initial investment of the cash, which counts as 50%.")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### Cumulative costs")
        fees = reb.get("commission", pd.Series(0.0, index=reb.index)).cumsum()
        slip = reb.get("slippage", pd.Series(0.0, index=reb.index)).cumsum()
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=reb.index,
                y=fees,
                name="Fees",
                stackgroup="c",
                mode="lines",
                line=dict(color=FEES_COLOR, width=1.5),
                hovertemplate="₹%{y:,.0f}<extra>Fees</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=reb.index,
                y=slip,
                name="Slippage",
                stackgroup="c",
                mode="lines",
                line=dict(color=SLIPPAGE_COLOR, width=1.5),
                hovertemplate="₹%{y:,.0f}<extra>Slippage</extra>",
            )
        )
        base_layout(fig, 300, "₹")
        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("##### Costs by year")
        by_year = costs_by_year(reb)
        fig = go.Figure()
        for col, colour, name in (
            ("fees", FEES_COLOR, "Fees"),
            ("slippage", SLIPPAGE_COLOR, "Slippage"),
        ):
            if col in by_year:
                fig.add_trace(
                    go.Bar(
                        x=by_year.index.astype(str),
                        y=by_year[col],
                        name=name,
                        marker=dict(color=colour, line=dict(color="white", width=2)),
                        hovertemplate="₹%{y:,.0f}<extra>" + name + "</extra>",
                    )
                )
        base_layout(fig, 300, "₹")
        fig.update_layout(barmode="stack")
        fig.update_yaxes(tickformat=",.0f")
        st.plotly_chart(fig, width="stretch")
    st.caption(
        "Costs here are the strategy's rebalances; exits of stocks whose data ended are in the "
        "trade log."
    )


def tab_compare(main: Run, runs: list[RunInfo], runs_dir: Path) -> None:
    """Compare tab: this run's metrics and settings next to other saved runs."""
    others = [r for r in runs if r.run_id != main.info.run_id]
    if not others:
        st.info("Save another run (for example a frictionless one) to compare runs here.")
        return
    chosen = st.multiselect(
        "Compare this run with",
        others,
        format_func=lambda r: r.display_name(),
        default=others[:1],
        max_selections=len(RUN_COLORS) - 1,
    )
    loaded = [main] + [get_run(str(r.path)) for r in chosen]
    names = [r.info.name if r.info.name else r.info.run_id for r in loaded]
    # Two runs can share a name (same settings, run twice): add the time to tell them apart.
    if len(set(names)) < len(names):
        names = [
            f"{n} ({r.info.created_at:%d %b %H:%M})" if r.info.created_at else r.info.run_id
            for n, r in zip(names, loaded, strict=True)
        ]

    log_scale = st.toggle("Log scale", value=True, key="cmp_log")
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
    if "equal_weight" in main.equity:
        ew = main.equity["equal_weight"] / 1e5
        fig.add_trace(
            go.Scatter(
                x=ew.index,
                y=ew,
                name=f"Equal weight ({names[0]})",
                mode="lines",
                line=dict(color="#9e9e9e", width=1.5, dash="dot"),
                hovertemplate="₹%{y:,.2f} L<extra>equal weight</extra>",
            )
        )
    base_layout(fig, 420, "strategy value, ₹ lakh")
    if log_scale:
        fig.update_yaxes(type="log", tickformat=",.0f")
    st.plotly_chart(fig, width="stretch")

    st.markdown("##### Strategy metrics side by side")
    rows = {}
    for r, n in zip(loaded, names, strict=True):
        m = r.metrics.get("strategy", {})
        rows[n] = {
            label: fmt(m.get(key))
            for label, key, fmt in METRIC_ROWS
            if key not in ("max_drawdown_peak", "start_value")
        }
    st.dataframe(pd.DataFrame(rows), width="stretch", height=560)

    st.markdown("##### Settings that differ")
    # Frictionless is a command-line flag, saved in the manifest rather than the config.
    diff = config_differences(
        {
            n: {**r.backtest_config, "frictionless (flag)": r.info.frictionless}
            for r, n in zip(loaded, names, strict=True)
        }
    )
    if diff.empty:
        st.caption("The backtest settings are identical; only the code or data can differ.")
    else:
        st.dataframe(diff, width="stretch")
    commits = {r.info.short_commit for r in loaded}
    if len(commits) > 1:
        st.caption(f"These runs come from different code versions: {', '.join(sorted(commits))}.")


def tab_details(run: Run) -> None:
    """Details tab: caveats, the command to reproduce the run, its config and manifest."""
    notes = run.manifest.get("notes", [])
    if notes:
        st.markdown("##### Caveats saved with this run")
        for n in notes:
            st.markdown(f"- {n}")
    st.markdown("##### Reproduce this run")
    commit = run.info.commit or "<commit>"
    command = run.manifest.get("command", "scripts/run_momentum.py")
    st.code(
        f"git checkout {commit}\nuv run python {command}",
        language="bash",
    )
    st.caption(
        "Then check the data files have the same SHA-256 hashes as below (same data, same "
        "result)."
        + (
            " This run had uncommitted changes, so it does not match any commit exactly."
            if run.info.uncommitted_changes
            else ""
        )
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("##### config.yaml")
        st.code(yaml.safe_dump(run.config, sort_keys=False, allow_unicode=True), language="yaml")
    with right:
        st.markdown("##### manifest.json")
        st.code(json.dumps(run.manifest, indent=2, ensure_ascii=False), language="json")
    if run.images:
        with st.expander("Static charts saved with the run (PNG)"):
            for name, path in run.images.items():
                st.image(str(path), caption=name)


# ----- app ---------------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _cached_run(path: str, stamp: float) -> Run:
    return load_run(Path(path))


def get_run(path: str) -> Run:
    """Load a run, re-reading it only if its files changed (stamp = newest modification time)."""
    stamp = max(p.stat().st_mtime for p in Path(path).iterdir())
    return _cached_run(path, stamp)


def default_runs_dir() -> Path:
    """BACKTESTER_RUNS_DIR if set, else `reporting.runs_dir` from config/backtest.yaml."""
    env = os.environ.get("BACKTESTER_RUNS_DIR")
    if env:
        return Path(env).expanduser()
    try:
        rel = load_config(REPO_ROOT / "config" / "backtest.yaml")["reporting"]["runs_dir"]
    except (OSError, KeyError, TypeError):
        rel = "runs"
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def main() -> None:
    """Streamlit entry point: pick a run in the sidebar and render its tabs."""
    st.set_page_config(page_title="Backtest runs", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### 📈 Backtest runs")
        runs_dir = default_runs_dir()
        all_runs, skipped = list_runs(runs_dir)
        show_oos = st.toggle(
            "Show runs past the in-sample end",
            value=False,
            help="Off by default: the out-of-sample period (2019 onward) stays unseen until "
            "the rules are frozen. This only hides saved runs; the dashboard never runs "
            "a backtest.",
        )
        runs = [r for r in all_runs if show_oos or not r.out_of_sample]
        hidden = len(all_runs) - len(runs)

        if not runs:
            st.caption(f"Reading `{runs_dir}`")
        else:
            info = st.selectbox("Run", runs, format_func=lambda r: r.display_name())
            st.caption(
                f"{len(runs)} run{'s' * (len(runs) != 1)} in `{runs_dir.name}/`"
                + (f" · {hidden} hidden" if hidden else "")
            )
            st.divider()
            st.markdown("**Chart options**")
            run = get_run(str(info.path))
            series = st.pills(
                "Lines",
                run.series,
                selection_mode="multi",
                default=run.series,
                format_func=lambda s: SHORT_LABELS.get(s, run.labels[s]),
            ) or ["strategy"]
            log_scale = st.toggle(
                "Log scale", value=True, help="Equal % moves look equal on a log scale."
            )
        if st.button("Reload runs", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        for s in skipped:
            st.warning(f"Skipped unreadable run folder {s}")

    if not runs:
        st.title("No runs yet")
        st.markdown(
            f"There are no saved runs in `{runs_dir}`"
            + (f" ({hidden} hidden because they reach past the in-sample end)." if hidden else ".")
            + "\n\nMake one from the repo root, then press **Reload runs**:\n"
        )
        st.code("uv run python scripts/run_momentum.py", language="bash")
        return

    header(run)
    kpi_row(run)
    st.markdown(
        '<div class="caveat">Sharpe uses a 0% risk-free rate. Cost rates are placeholders. '
        "Universe is today's Nifty 100 list (survivorship bias). Full caveats under "
        "<b>Run details</b>.</div>",
        unsafe_allow_html=True,
    )
    tabs = st.tabs(
        [
            "Performance",
            "Returns",
            "Holdings",
            "Trades",
            "Costs & turnover",
            "Compare runs",
            "Run details",
        ]
    )
    with tabs[0]:
        tab_performance(run, series, log_scale)
    with tabs[1]:
        tab_returns(run, series)
    with tabs[2]:
        tab_holdings(run)
    with tabs[3]:
        tab_trades(run)
    with tabs[4]:
        tab_costs(run)
    with tabs[5]:
        tab_compare(run, runs, runs_dir)
    with tabs[6]:
        tab_details(run)


main()
