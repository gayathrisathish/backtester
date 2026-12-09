"""Robustness: the Phase 8 checks, read from reports/evaluation.

Three questions, one tab each: does the result depend on one parameter setting (grid), on
cheap trading (costs x2), and how did it behave in the 2020 crash and rebound? The grid is
read as "how wide is the spread", never "which cell is best": the rules were fixed before it
was run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import (
    AXIS,
    DIVERGING,
    INK,
    INK_2,
    SEQUENTIAL,
    SERIES_COLORS,
    card,
    html,
    inr_full,
    missing,
    num,
    page_header,
    pct,
    pp,
    reports,
    section,
    short_date,
    show,
    style,
    tile,
)

reps = reports()

page_header(
    "Phase 8 · robustness checks",
    "Is the result robust?",
    "Three ways the result could be fragile: it might depend on one lucky setting, "
    "on cheap trading, or fall apart in a crash. Each was checked once, after the rules were "
    "fixed, and none of it was used to pick parameters.",
)

t_grid, t_costs, t_2020 = st.tabs(["Parameter grid", "Costs ×2", "2020 crash & rebound"])

# ----- grid ------------------------------------------------------------------------------------

GRID_METRICS = {
    "CAGR": ("cagr", ".1%", SEQUENTIAL, False),
    "CAGR minus equal weight": ("cagr_minus_ew", "+.1%", DIVERGING, True),
    "Sharpe (rf 0%)": ("sharpe", ".2f", SEQUENTIAL, False),
    "Max drawdown": ("max_drawdown", ".1%", SEQUENTIAL, False),
    "Turnover / year": ("annual_turnover", ".0%", SEQUENTIAL, False),
}

with t_grid:
    rep = reps.get("robustness-grid")
    if rep is None or "grid" not in rep.tables:
        missing("Robustness grid report", "uv run python scripts/run_robustness_grid.py")
    else:
        g = rep.tables["grid"]
        frozen = tuple(rep.manifest.get("frozen_setting", [12, 10]))
        period = rep.manifest.get("period", {})
        beat_ew = int((g["cagr_minus_ew"] > 0).sum())
        beat_nf = int((g["cagr_minus_nifty"] > 0).sum())
        cols = st.columns(4, gap="small")
        stats = [
            (
                "CAGR range",
                f"{pct(g['cagr'].min())} – {pct(g['cagr'].max())}",
                f"median {pct(g['cagr'].median())}",
            ),
            (
                "Sharpe range",
                f"{num(g['sharpe'].min())} – {num(g['sharpe'].max())}",
                f"median {num(g['sharpe'].median())}",
            ),
            (
                "Beat equal weight",
                f"{beat_ew} of {len(g)}",
                f"equal weight {pct(g['ew_cagr'].iloc[0])} CAGR",
            ),
            (
                "Beat Nifty 100",
                f"{beat_nf} of {len(g)}",
                f"Nifty 100 {pct(g['nifty_cagr'].iloc[0])} CAGR (price index)",
            ),
        ]
        for col, (label, value, sub) in zip(cols, stats, strict=True):
            with col, card(f"grid-{label}", height=118):
                html(tile(label, value, sub))

        left, right = st.columns([1.25, 1], gap="medium")
        with left, card("grid-heat"):
            head = st.columns([2, 1.3])
            with head[0]:
                section(
                    "Lookback × number of stocks",
                    f"{period.get('start', '')} to {period.get('end', '')}, with costs. "
                    "The outlined cell is the frozen rule (fixed before this ran).",
                )
            label = head[1].selectbox(
                "Metric", list(GRID_METRICS), label_visibility="collapsed", key="grid_metric"
            )
            key, fmt, scale, centred = GRID_METRICS[label]
            pivot = g.pivot(index="lookback_months", columns="top_n", values=key).sort_index(
                ascending=False
            )
            z = pivot.to_numpy(dtype=float)
            lim = np.nanmax(np.abs(z)) if centred else None
            fig = go.Figure(
                go.Heatmap(
                    z=z,
                    x=[f"top {n}" for n in pivot.columns],
                    y=[f"{lb}-1" for lb in pivot.index],
                    colorscale=scale,
                    zmin=-lim if centred else None,
                    zmax=lim if centred else None,
                    showscale=False,
                    xgap=4,
                    ygap=4,
                    texttemplate="%{z:" + fmt + "}",
                    textfont=dict(size=15),
                    hovertemplate="%{y} momentum, %{x}: %{z:" + fmt + "}<extra></extra>",
                )
            )
            if frozen in {(lb, n) for lb, n in zip(g["lookback_months"], g["top_n"], strict=True)}:
                xi = list(pivot.columns).index(frozen[1])
                yi = list(pivot.index).index(frozen[0])
                fig.add_shape(
                    type="rect",
                    x0=xi - 0.5,
                    x1=xi + 0.5,
                    y0=yi - 0.5,
                    y1=yi + 0.5,
                    line=dict(color=INK, width=2.5),
                )
            style(fig, 330, hover="closest")
            # "12-1" would otherwise be read as a date: force categories.
            fig.update_xaxes(
                side="top", ticks="", linecolor="white", tickfont=dict(size=12), type="category"
            )
            fig.update_yaxes(
                showgrid=False,
                ticks="",
                type="category",
                title_text="lookback (months)",
                tickfont=dict(size=12),
            )
            fig.update_layout(margin=dict(t=30))
            show(fig)
        with right, card("grid-scatter"):
            section("Risk and return of every setting", "Each dot is one grid cell.")
            fig = go.Figure()
            shapes = ("circle", "square", "diamond", "triangle-up", "x")
            for n, symbol in zip(sorted(g["top_n"].unique()), shapes, strict=False):
                sub = g[g["top_n"] == n]
                fig.add_trace(
                    go.Scatter(
                        x=sub["volatility"],
                        y=sub["cagr"],
                        mode="markers+text",
                        name=f"top {n}",
                        marker=dict(
                            size=11,
                            symbol=symbol,
                            color=SERIES_COLORS["strategy"],
                            line=dict(color="white", width=2),
                        ),
                        text=[f"{lb}-1" for lb in sub["lookback_months"]],
                        textposition="middle right",
                        textfont=dict(size=10, color=INK_2),
                        hovertemplate="%{text}, top "
                        + str(n)
                        + "<br>CAGR %{y:.1%}, vol %{x:.1%}<extra></extra>",
                    )
                )
            fig.add_hline(
                y=g["ew_cagr"].iloc[0],
                line_dash="dot",
                line_color=SERIES_COLORS["equal_weight"],
                annotation_text="equal weight",
                annotation_position="bottom right",
                annotation_font=dict(size=10, color=INK_2),
            )
            style(fig, 330, "CAGR", hover="closest")
            fig.update_xaxes(
                title_text="volatility (annualised)",
                tickformat=".0%",
                title_font=dict(size=11, color=INK_2),
            )
            fig.update_yaxes(tickformat=".0%")
            show(fig)

        with card("grid-table"):
            section("Every setting")
            table = pd.DataFrame(
                {
                    "Setting": [
                        f"{lb}-1, top {n}" + (" (frozen)" if (lb, n) == frozen else "")
                        for lb, n in zip(g["lookback_months"], g["top_n"], strict=True)
                    ],
                    "CAGR": g["cagr"] * 100,
                    "vs equal weight (pp)": g["cagr_minus_ew"] * 100,
                    "Sharpe": g["sharpe"],
                    "Max drawdown": g["max_drawdown"] * 100,
                    "Turnover / yr": g["annual_turnover"] * 100,
                    "Costs ₹": g["total_costs"],
                }
            )
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                column_config={
                    "CAGR": st.column_config.NumberColumn(format="%.1f%%"),
                    "vs equal weight (pp)": st.column_config.NumberColumn(format="%+.1f"),
                    "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                    "Max drawdown": st.column_config.NumberColumn(format="%.1f%%"),
                    "Turnover / yr": st.column_config.NumberColumn(format="%.0f%%"),
                    "Costs ₹": st.column_config.NumberColumn(format="%,.0f"),
                },
            )

# ----- costs -----------------------------------------------------------------------------------

with t_costs:
    rep = reps.get("cost-sensitivity")
    if rep is None or "costs" not in rep.tables:
        missing("Cost sensitivity report", "uv run python scripts/run_cost_sensitivity.py")
    else:
        c = rep.tables["costs"].sort_values("cost_multiplier").reset_index(drop=True)
        base, worst = c.iloc[0], c.iloc[-1]
        cols = st.columns(4, gap="small")
        stats = [
            (
                "CAGR",
                f"{pct(base['cagr'])} → {pct(worst['cagr'])}",
                pp(worst["cagr"] - base["cagr"]),
            ),
            (
                "Sharpe",
                f"{num(base['sharpe'])} → {num(worst['sharpe'])}",
                f"{worst['sharpe'] - base['sharpe']:+.2f}".replace("-", "−"),
            ),
            (
                "Cost drag / year",
                f"{pct(base['annual_cost_drag'], 2)} → {pct(worst['annual_cost_drag'], 2)}",
                "of the portfolio, every year",
            ),
            (
                "Lead over equal weight",
                f"{pp(base['cagr_minus_ew'])} → {pp(worst['cagr_minus_ew'])}",
                "equal weight pays the higher costs too",
            ),
        ]
        for col, (label, value, sub) in zip(cols, stats, strict=True):
            with col, card(f"cost-{label}", height=118):
                html(tile(label, value, sub))
        left, right = st.columns([1.3, 1], gap="medium")
        with left, card("cost-bars"):
            section(
                "CAGR at each cost level",
                "Same frozen rules; every cost rate and the slippage multiplied together.",
            )
            labels = [f"costs ×{m:g}" for m in c["cost_multiplier"]]
            fig = go.Figure()
            for col_name, name, colour in (
                ("cagr", "Momentum", SERIES_COLORS["strategy"]),
                ("ew_cagr", "Equal-weight universe", SERIES_COLORS["equal_weight"]),
                ("nifty_cagr", "Nifty 100 (no costs)", SERIES_COLORS["nifty100"]),
            ):
                fig.add_trace(
                    go.Bar(
                        x=labels,
                        y=c[col_name],
                        name=name,
                        marker=dict(
                            color=colour, cornerradius=4, line=dict(color="white", width=2)
                        ),
                        text=[pct(v) for v in c[col_name]],
                        textposition="outside",
                        textfont=dict(size=11, color=INK_2),
                        cliponaxis=False,
                        hovertemplate="%{y:.1%}<extra>" + name + "</extra>",
                    )
                )
            style(fig, 320, "CAGR", hover="closest")
            fig.update_layout(barmode="group", bargap=0.35)
            fig.update_yaxes(tickformat=".0%", rangemode="tozero")
            show(fig)
        with right, card("cost-why"):
            section("What it means")
            html(
                f'<div class="note">Doubling every cost takes <b>{pp(worst["cagr"] - base["cagr"])}'
                f"</b> off the CAGR: total costs go from <b>{inr_full(base['total_costs'])}</b> to "
                f"<b>{inr_full(worst['total_costs'])}</b> over the in-sample period. With turnover "
                f"of about {pct(base['annual_turnover'], 0)} a year, costs matter, but the edge "
                "over equal weight does not depend on them being cheap.<br><br>The rates are "
                "<b>placeholders</b> from a broker's published charges (docs/COSTS.md), not "
                "verified figures, which is exactly why this check exists.</div>"
            )

# ----- 2020 ------------------------------------------------------------------------------------

with t_2020:
    rep = reps.get("2020-check")
    if rep is None or "windows" not in rep.tables:
        missing("2020 check report", "uv run python scripts/analyze_2020.py")
    else:
        w = rep.tables["windows"]
        man = rep.manifest
        st.caption(
            f"Out-of-sample run `{man.get('run', '')}`. Crash found in the Nifty 100: peak "
            f"{short_date(man.get('peak'))}, low {short_date(man.get('trough'))}."
        )
        left, right = st.columns([1.3, 1], gap="medium")
        with left, card("windows"):
            section(
                "Fall and rebound",
                "Momentum's known weak spot: after a crash, last year's losers bounce hardest "
                "while it still holds last year's winners.",
            )
            names = [
                # "Rebound: trough + 3 months (to 23 Jun 2020)" -> three short lines.
                n.replace(": ", "<br>").replace(" (", "<br>(")
                for n in w["window"]
            ]
            fig = go.Figure()
            for s, name in (
                ("strategy", "Momentum"),
                ("equal_weight", "Equal weight"),
                ("nifty100", "Nifty 100"),
            ):
                fig.add_trace(
                    go.Bar(
                        x=names,
                        y=w[s],
                        name=name,
                        marker=dict(
                            color=SERIES_COLORS[s],
                            cornerradius=4,
                            line=dict(color="white", width=2),
                        ),
                        text=[pct(v) for v in w[s]],
                        textposition="outside",
                        textfont=dict(size=10, color=INK_2),
                        cliponaxis=False,
                        hovertemplate="%{y:.1%}<extra>" + name + "</extra>",
                    )
                )
            style(fig, 360, "return", hover="closest")
            fig.update_layout(barmode="group", bargap=0.25)
            fig.update_xaxes(tickfont=dict(size=10), tickangle=0)
            fig.update_yaxes(tickformat=".0%")
            fig.add_hline(y=0, line_color=AXIS, line_width=1)
            show(fig)
        with right, card("monthly-2020"):
            section("Each month of 2020, momentum minus equal weight")
            if "monthly" in rep.tables:
                m = rep.tables["monthly"]
                diff = m["strategy_minus_ew"]
                fig = go.Figure(
                    go.Bar(
                        x=m["month"].str[:3],
                        y=diff * 100,
                        marker=dict(
                            color=np.where(diff >= 0, SERIES_COLORS["strategy"], "#ec4647"),
                            cornerradius=3,
                        ),
                        text=[pp(v) for v in diff],
                        textposition="outside",
                        textfont=dict(size=9, color=INK_2),
                        cliponaxis=False,
                        hovertemplate="%{x}: %{y:+.1f} pp<extra></extra>",
                    )
                )
                style(fig, 360, hover="closest")
                fig.update_yaxes(tickformat="+.0f", ticksuffix=" pp")
                fig.add_hline(y=0, line_color=AXIS, line_width=1)
                show(fig)
        if "rebalances" in rep.tables:
            with card("picks-2020"):
                section("What it held through 2020", "Picks at each month-end signal.")
                r = rep.tables["rebalances"].copy()
                r["signal_date"] = pd.to_datetime(r["signal_date"]).dt.strftime("%b %Y")
                st.dataframe(
                    r[["signal_date", "picks", "added", "dropped", "turnover"]],
                    hide_index=True,
                    height=36 * (len(r) + 1) + 3,
                    width="stretch",
                    column_config={
                        "signal_date": "Signal",
                        "picks": st.column_config.TextColumn(
                            "Picks, strongest first", width="large"
                        ),
                        "added": "Added",
                        "dropped": "Dropped",
                        "turnover": st.column_config.NumberColumn("Turnover", format="percent"),
                    },
                )
