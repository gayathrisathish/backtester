"""Run explorer: one saved run in depth.

Pick a run at the top; the page shows its headline numbers against both benchmarks, then five
tabs: Performance, Returns, Holdings, Trading & costs, Reproduce. Every number comes from the
run's own folder (docs/REPORTING.md); nothing is recomputed from prices.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml
from common import (
    AXIS,
    DIVERGING,
    FEES_COLOR,
    GRID,
    INK_2,
    MONTHS,
    SEQUENTIAL,
    SERIES_COLORS,
    SHORT_LABELS,
    SLIPPAGE_COLOR,
    all_runs,
    badges,
    card,
    delta_chip,
    get_run,
    html,
    inr,
    inr_full,
    log_axis,
    num,
    pct,
    pp,
    section,
    short_date,
    show,
    style,
    tile,
)
from plotly.subplots import make_subplots

from backtester.runstore import (
    Run,
    calendar_year_returns,
    costs_by_year,
    finite,
    headline_runs,
    holdings_by_rebalance,
    membership_matrix,
    monthly_grid,
    positions_after_fills,
    rolling_returns,
)

# ----- run picker ------------------------------------------------------------------------------

runs, skipped = all_runs()
if not runs:
    st.markdown("### No saved runs yet")
    st.write("Make one from the repo root, then reload this page:")
    st.code("uv run python scripts/run_momentum.py", language="bash")
    st.stop()

# Default to the main in-sample run; another page can ask for a run via session state.
wanted = st.session_state.pop("explorer_run", None)
default = next((r for r in runs if r.run_id == wanted), None) or headline_runs(runs).get(
    "in_sample", runs[0]
)

with card("controls"):
    c1, c2, c3, c4 = st.columns([2.4, 2.2, 0.9, 0.6], vertical_alignment="bottom")
    info = c1.selectbox(
        "Run",
        runs,
        index=runs.index(default),
        format_func=lambda r: r.label,
        help="Every run saved under runs/, newest first. Out-of-sample runs are labelled.",
    )
    run = get_run(info)
    series = c2.pills(
        "Lines",
        run.series,
        selection_mode="multi",
        default=run.series,
        format_func=lambda s: SHORT_LABELS.get(s, run.labels[s]),
    ) or ["strategy"]
    log_scale = c3.toggle("Log scale", value=True, help="Equal % moves look equal on a log scale.")
    if c4.button("Reload", help="Re-read runs/ after saving a new run.", width="stretch"):
        st.cache_data.clear()
        st.rerun()
for s in skipped:
    st.warning(f"Skipped unreadable run folder {s}")


# ----- header and headline tiles ---------------------------------------------------------------


def header(run: Run) -> None:
    """Run title, period, universe and status badges."""
    i = run.info
    universe = run.manifest.get("universe_size")
    st.markdown(
        f'<div class="eyebrow">{i.title}</div>'
        f'<div class="page-title" style="font-size:1.7rem">{run.labels.get("strategy", "Strategy")}'
        "</div>"
        f'<div class="sec-sub" style="margin-bottom:.6rem">{short_date(i.start)} → '
        f"{short_date(i.end)}" + (f" · {universe} stocks" if universe else "") + "</div>",
        unsafe_allow_html=True,
    )
    items = []
    if i.out_of_sample:
        items.append(("warn", "Out-of-sample · run once after the rules were frozen"))
    else:
        items.append(("ok", f"In-sample · ends by {short_date(i.in_sample_end)}"))
    if i.frictionless:
        items.append(("muted", "Frictionless: no costs, no slippage"))
    else:
        bps = run.backtest_config.get("execution", {}).get("slippage_bps")
        items.append(
            ("info", "Costs on (placeholder rates)" + (f" · {bps} bps slippage" if bps else ""))
        )
    universe_kind = (run.manifest.get("universe") or {}).get("kind", "")
    items.append(
        (
            "muted",
            "Point-in-time Nifty 100" if "point_in_time" in universe_kind else "Today's Nifty 100",
        )
    )
    items.append(("muted", f"commit {i.short_commit}"))
    if i.uncommitted_changes:
        items.append(("warn", "Code had uncommitted changes"))
    html(badges(items))


def kpis(run: Run) -> None:
    """Six headline tiles, each with the difference against equal weight and Nifty 100."""
    m = run.metrics
    s, ew, nf = m.get("strategy", {}), m.get("equal_weight", {}), m.get("nifty100", {})

    def d(key: str, other: dict) -> float | None:
        a, b = finite(s.get(key)), finite(other.get(key))
        return None if a is None or b is None else a - b

    def vs(key: str, fmt, better: bool | None) -> str:  # noqa: ANN001
        parts = []
        for name, other in (("EW", ew), ("Nifty", nf)):
            diff = d(key, other)
            if diff is not None:
                parts.append(delta_chip(diff, f"{fmt(diff)} {name}", better))
        return "".join(parts) or "&nbsp;"

    money = lambda v: ("+" if v >= 0 else "−") + inr(abs(v))  # noqa: E731
    tiles = [
        ("CAGR", pct(s.get("cagr")), vs("cagr", pp, True)),
        ("Sharpe · rf 0%", num(s.get("sharpe")), vs("sharpe", lambda v: f"{v:+.2f}", True)),
        ("Max drawdown", pct(s.get("max_drawdown")), vs("max_drawdown", pp, True)),
        ("Volatility", pct(s.get("annualized_volatility")), vs("annualized_volatility", pp, None)),
        ("End value", inr(s.get("end_value")), vs("end_value", money, True)),
        (
            "Costs paid",
            inr(s.get("total_costs")),
            f"{pct(s.get('annual_cost_drag'), 2)} a year · turnover "
            f"{pct(s.get('annual_turnover'), 0)}/yr",
        ),
    ]
    cols = st.columns(len(tiles), gap="small")
    for col, (label, value, sub) in zip(cols, tiles, strict=True):
        with col, card(f"kpi-{label}"):
            html(tile(label, value, sub))


header(run)
kpis(run)


# ----- charts ----------------------------------------------------------------------------------


def equity_chart(run: Run, series: list[str], log_scale: bool) -> go.Figure:
    """Equity curves of the chosen series in ₹ lakh, worst strategy drawdown shaded."""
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
    m = run.metrics.get("strategy", {})
    if "strategy" in series and m.get("max_drawdown_peak") and m.get("max_drawdown_trough"):
        fig.add_vrect(
            x0=m["max_drawdown_peak"],
            x1=m["max_drawdown_trough"],
            fillcolor="#8a9099",
            opacity=0.08,
            line_width=0,
            layer="below",
            annotation_text=f"worst drawdown {pct(m.get('max_drawdown'))}",
            annotation_position="top left",
            annotation_font=dict(size=11, color=INK_2),
        )
    style(fig, 420, "value, ₹ lakh" + (" (log)" if log_scale else ""))
    if log_scale:
        log_axis(fig)
    fig.update_xaxes(
        rangeselector=dict(
            buttons=[
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(count=3, label="3Y", step="year", stepmode="backward"),
                dict(count=5, label="5Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ],
            bgcolor="#f3f3f1",
            activecolor="#dfe8f5",
            font=dict(size=11, color=INK_2),
            x=1,
            xanchor="right",
            y=1.04,
            yanchor="bottom",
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
                line=dict(color=SERIES_COLORS.get(s), width=1.5),
                fill="tozeroy" if s == "strategy" else None,
                fillcolor="rgba(37,125,224,0.07)",
                hovertemplate="%{y:.1%}<extra>" + run.labels[s] + "</extra>",
            )
        )
    style(fig, 240, "from peak")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(showlegend=False, margin=dict(t=10))
    return fig


def heatmap_chart(grid: pd.DataFrame) -> go.Figure:
    """Years x months returns with the full-year return beside it, each on its own scale."""
    months = grid[list(range(1, 13))].to_numpy(dtype=float)
    year = grid[["Year"]].to_numpy(dtype=float)
    lim = np.nanmax(np.abs(months)) if np.isfinite(months).any() else 0.1
    ylim = np.nanmax(np.abs(year)) if np.isfinite(year).any() else 0.1
    years = [str(y) for y in grid.index]
    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.9, 0.1], horizontal_spacing=0.012, shared_yaxes=True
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
                xgap=3,
                ygap=3,
                text=np.where(np.isfinite(z), np.char.mod("%.1f", np.nan_to_num(z) * 100), ""),
                texttemplate="%{text}",
                textfont=dict(size=11),
                hovertemplate="%{y} %{x}: %{z:.2%}<extra></extra>",
            ),
            row=1,
            col=col,
        )
    style(fig, 50 + 32 * len(years), hover="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category", ticks="")
    fig.update_xaxes(side="top", type="category", ticks="", linecolor="white")
    fig.update_layout(margin=dict(t=30))
    return fig


def bars_by_year(run: Run, series: list[str]) -> go.Figure:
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
                hovertemplate="%{y:.1%}<extra>" + run.labels[s] + "</extra>",
            )
        )
    style(fig, 320, "calendar-year return")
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
                line=dict(color=SERIES_COLORS.get(s), width=1.5),
                hovertemplate="%{y:.1%}<extra>" + run.labels[s] + "</extra>",
            )
        )
    style(fig, 280, "trailing 12 months")
    fig.update_yaxes(tickformat=".0%")
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    return fig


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
    ("Turnover / rebalance", "avg_turnover_per_rebalance", lambda v: pct(v)),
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
    return pd.DataFrame(
        {
            run.labels[s]: {
                label: fmt(run.metrics.get(s, {}).get(key)) for label, key, fmt in METRIC_ROWS
            }
            for s in run.series
        }
    )


# ----- tabs ------------------------------------------------------------------------------------

st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
t_perf, t_ret, t_hold, t_trade, t_repro = st.tabs(
    ["Performance", "Returns", "Holdings", "Trading & costs", "Reproduce"]
)

with t_perf:
    with card("equity"):
        section("Growth of ₹10 lakh")
        show(equity_chart(run, series, log_scale))
        section("Drawdown", "Fall from the previous peak.")
        show(drawdown_chart(run, series))
    left, right = st.columns([1.5, 1], gap="medium")
    with left, card("metrics"):
        section("All metrics")
        st.dataframe(metrics_table(run), width="stretch", height=632)
    with right, card("bench-note"):
        section("Reading the benchmarks")
        html(
            '<div class="note"><b>Equal-weight universe</b> holds every stock in the same '
            "universe, through the same engine, costs and rebalance dates. The gap between it "
            "and the strategy is stock selection alone.<br><br><b>Nifty 100</b> is a price "
            "index: no dividends and no costs, while the stocks are dividend-adjusted, so it is "
            "handicapped by about 1-1.5% a year.<br><br><b>Sharpe</b> uses a 0% risk-free rate "
            "(project decision), so it is higher than an excess-return Sharpe.</div>"
        )

with t_ret:
    with card("heatmap"):
        top = st.columns([3, 1.2])
        with top[0]:
            section("Monthly returns, %", "Blue = gain, red = loss; the last column is the year.")
        pick = top[1].selectbox(
            "Series", run.series, format_func=lambda s: run.labels[s], label_visibility="collapsed"
        )
        grid = monthly_grid(run.monthly, pick)
        if grid.empty:
            st.info("This run has no monthly returns file.")
        else:
            show(heatmap_chart(grid))
            m = run.monthly[run.monthly["series"] == pick]["return"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Positive months", f"{(m > 0).mean():.0%}")
            c2.metric("Best month", pct(m.max()))
            c3.metric("Worst month", pct(m.min()))
            c4.metric("Median month", pct(m.median(), 2))
    left, right = st.columns(2, gap="medium")
    with left, card("years"):
        section("Calendar-year returns")
        show(bars_by_year(run, series))
    with right, card("rolling"):
        section("Trailing 12-month return")
        show(rolling_chart(run, series))

with t_hold:
    if run.rebalances.empty or "picks" not in run.rebalances:
        st.info("This run has no picks in rebalances.csv (only momentum runs record them).")
    else:
        book = holdings_by_rebalance(run.rebalances, run.trades)
        positions = positions_after_fills(run.trades)
        dates = list(book.index)
        with card("slider"):
            chosen = st.select_slider(
                "Rebalance · decided on this month-end close, traded at the next open",
                options=dates,
                value=dates[-1],
                format_func=lambda d: f"{d:%b %Y}",
            )
        row = book.loc[chosen]
        reb = run.rebalances.loc[chosen]
        left, right = st.columns([1, 1.6], gap="medium")
        with left, card("book"):
            section(
                f"Portfolio after {short_date(row['fill_date'])}",
                "Ranked by 12-1 momentum, strongest first. Equal weight each.",
            )
            held = (
                positions.loc[row["fill_date"]]
                if pd.notna(row["fill_date"]) and row["fill_date"] in positions.index
                else pd.Series(dtype=float)
            )
            rows = []
            for rank, sym in enumerate(row["picks"], start=1):
                qty = held.get(sym)
                qty_txt = "–" if qty is None or pd.isna(qty) else f"{qty:,.0f} sh"
                new = '<span class="tag-new">NEW</span>' if sym in row["added"] else ""
                rows.append(
                    f'<div class="pick"><span class="pick-rank">{rank:02d}</span>'
                    f'<span class="pick-sym">{sym}{new}</span>'
                    f'<span class="pick-qty">{qty_txt}</span></div>'
                )
            html("".join(rows) or "No picks (in cash).")
            if row["removed"]:
                st.caption("Sold out of: " + ", ".join(row["removed"]))
        with right:
            with card("reb-kpis"):
                c1, c2, c3 = st.columns(3)
                eligible = finite(reb.get("eligible"))
                c1.metric("Eligible stocks", "–" if eligible is None else f"{eligible:.0f}")
                c2.metric("Turnover", pct(reb.get("turnover")))
                c3.metric(
                    "Cost of this rebalance",
                    inr_full((reb.get("commission") or 0) + (reb.get("slippage") or 0)),
                )
            matrix = membership_matrix(run.rebalances)
            counts = matrix.notna().sum().sort_values(ascending=False)
            with card("most-held"):
                section("Most-held stocks", "Months in the portfolio over the whole run.")
                top = counts.head(15)
                fig = go.Figure(
                    go.Bar(
                        x=top.values[::-1],
                        y=top.index[::-1],
                        orientation="h",
                        marker=dict(color=SERIES_COLORS["strategy"], cornerradius=4),
                        text=top.values[::-1],
                        textposition="outside",
                        textfont=dict(size=10, color=INK_2),
                        cliponaxis=False,
                        hovertemplate="%{y}: %{x} months<extra></extra>",
                    )
                )
                style(fig, 22 * len(top) + 40, hover="closest")
                fig.update_xaxes(showticklabels=False, linecolor="white", ticks="")
                fig.update_yaxes(showgrid=False, tickfont=dict(size=11))
                fig.update_layout(margin=dict(t=4, r=30))
                show(fig)
        with card("who-when"):
            section(
                "Who was held when",
                "Each cell is a month the stock was picked; darker = higher momentum rank.",
            )
            order = counts.index[:30]
            sub = matrix[order].T
            zmax = max(2, int(np.nanmax(sub.to_numpy(dtype=float))))
            fig = go.Figure(
                go.Heatmap(
                    z=sub.to_numpy(dtype=float),
                    x=sub.columns,
                    y=sub.index,
                    # Rank 1 darkest: reverse the light -> dark sequential scale.
                    colorscale=[[1 - p, c] for p, c in reversed(SEQUENTIAL)],
                    zmin=1,
                    zmax=zmax,
                    xgap=1,
                    ygap=1,
                    colorbar=dict(title="rank", thickness=8, len=0.4, dtick=1, outlinewidth=0),
                    hovertemplate="%{y}, %{x|%b %Y}: rank %{z}<extra></extra>",
                )
            )
            style(fig, 17 * len(order) + 70, hover="closest")
            fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=10))
            fig.update_layout(margin=dict(t=10))
            show(fig)

with t_trade:
    reb = run.rebalances
    s = run.metrics.get("strategy", {})
    with card("cost-kpis"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total costs", inr_full(s.get("total_costs")))
        c2.metric("Fees / slippage", f"{inr(s.get('total_fees'))} / {inr(s.get('total_slippage'))}")
        c3.metric("Cost drag / year", pct(s.get("annual_cost_drag"), 2))
        c4.metric("Turnover / year", pct(s.get("annual_turnover"), 0))
        st.caption(
            "Frictionless run: costs are zero by construction."
            if run.info.frictionless
            else "Cost rates are placeholders until verified (docs/COSTS.md)."
        )
    if not reb.empty and "turnover" in reb:
        left, right = st.columns(2, gap="medium")
        with left, card("turnover"):
            section(
                "Turnover at each rebalance",
                "(bought + sold) / 2 / equity. The first bar is investing the cash.",
            )
            fig = go.Figure(
                go.Bar(
                    x=reb.index,
                    y=reb["turnover"],
                    marker=dict(color=SERIES_COLORS["strategy"], cornerradius=2),
                    hovertemplate="%{x|%b %Y}: %{y:.1%}<extra></extra>",
                )
            )
            avg = finite(s.get("avg_turnover_per_rebalance"))
            if avg is not None:
                fig.add_hline(
                    y=avg,
                    line_dash="dot",
                    line_color=INK_2,
                    annotation_text=f"average {avg:.0%}",
                    annotation_position="top left",
                    annotation_font=dict(size=11, color=INK_2),
                )
            style(fig, 280, hover="closest")
            fig.update_yaxes(tickformat=".0%")
            show(fig)
        with right, card("costs-year"):
            section("Costs by year", "Fees and slippage paid at the strategy's rebalances.")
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
            style(fig, 280, "₹")
            fig.update_layout(barmode="stack")
            fig.update_yaxes(tickformat=",.0f", gridcolor=GRID)
            show(fig)

    trades = run.trades
    with card("trades"):
        section("Trade log", "Every fill, with price, shares and costs.")
        if trades.empty:
            st.info("This run made no trades.")
        else:
            c1, c2, c3 = st.columns([2, 1, 2])
            symbols = c1.multiselect(
                "Symbols", sorted(trades["symbol"].unique()), placeholder="All"
            )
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
            st.caption(
                f"{len(view):,} fills · traded {inr(view['gross_value'].sum())} · fees "
                f"{inr_full(view['fees'].sum())} · slippage {inr_full(view['slippage'].sum())}"
            )
            st.dataframe(
                view.sort_values(["date", "side", "symbol"], ascending=[False, False, True]),
                width="stretch",
                hide_index=True,
                height=420,
                column_config={
                    "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                    "symbol": "Symbol",
                    "side": "Side",
                    "quantity": st.column_config.NumberColumn(
                        "Shares", format="%.2f" if run.info.frictionless else "%d"
                    ),
                    "fill_price": st.column_config.NumberColumn("Fill price ₹", format="%.2f"),
                    "gross_value": st.column_config.NumberColumn("Value ₹", format="%,.0f"),
                    "fees": st.column_config.NumberColumn("Fees ₹", format="%.2f"),
                    "slippage": st.column_config.NumberColumn("Slippage ₹", format="%.2f"),
                },
            )
            st.download_button(
                "Download these trades (CSV)",
                view.to_csv(index=False).encode(),
                file_name=f"{run.info.run_id}_trades.csv",
                mime="text/csv",
            )

with t_repro:
    left, right = st.columns([1, 1], gap="medium")
    with left, card("repro"):
        section(
            "Reproduce this run",
            "Same commit + same data files (SHA-256 in the manifest) = same result.",
        )
        commit = run.info.commit or "<commit>"
        command = run.manifest.get("command", "scripts/run_momentum.py")
        st.code(f"git checkout {commit}\nuv run python {command}", language="bash")
        if run.info.uncommitted_changes:
            st.warning("This run had uncommitted changes, so it does not match a commit exactly.")
        notes = run.manifest.get("notes", [])
        if notes:
            section("Caveats saved with this run")
            html('<div class="note">' + "<br>".join(f"• {n}" for n in notes) + "</div>")
    with right, card("files"):
        section("Saved settings", f"runs/{run.info.run_id}/")
        f1, f2 = st.tabs(["config.yaml", "manifest.json"])
        f1.code(yaml.safe_dump(run.config, sort_keys=False, allow_unicode=True), language="yaml")
        f2.code(json.dumps(run.manifest, indent=2, ensure_ascii=False), language="json")
    if run.images:
        with st.expander("Static charts saved with the run (PNG)"):
            for name, path in run.images.items():
                st.image(str(path), caption=name)
