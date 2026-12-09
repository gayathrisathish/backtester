"""Survivorship: today's Nifty 100 list (v1) against point-in-time membership (v2), Phase 9.

Read from reports/survivorship. The two runs share rules, costs, capital and dates; only the
universe differs, so the gap between them is the survivorship bias, measured.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import (
    DISCOUNTED,
    INK_2,
    SERIES_COLORS,
    card,
    delta_chip,
    end_labels,
    find_run,
    get_run,
    html,
    inr_full,
    log_axis,
    missing,
    num,
    page_header,
    pct,
    pp,
    reports,
    section,
    show,
    style,
    tile,
)

reps = reports()

page_header(
    "Phase 9 · survivorship bias",
    "What today's index list hides",
    "Backtesting on today's Nifty 100 quietly picks from companies that later became big "
    "enough to join it. Version 2 rebuilds who was really in the index each month from NSE "
    "announcements, and reruns the same frozen rules. The gap is the bias.",
)

WINDOWS = {
    "Out-of-sample · 2019–2026": "survivorship-out-of-sample",
    "In-sample · 2015–2018": "survivorship-in-sample",
}
available = [k for k, v in WINDOWS.items() if v in reps]
if not available:
    missing("Survivorship reports", "uv run python scripts/run_survivorship.py --window in-sample")
    st.stop()

choice = st.segmented_control("Window", available, default=available[0], key="surv_window")
rep = reps[WINDOWS[choice or available[0]]]
gap = rep.tables.get("gap", pd.DataFrame())


def g(series: str, metric: str, col: str) -> float | None:
    """One cell of gap.csv (None if missing)."""
    row = gap[(gap["series"] == series) & (gap["metric"] == metric)]
    return None if row.empty or pd.isna(row.iloc[0][col]) else float(row.iloc[0][col])


# ----- tiles -----------------------------------------------------------------------------------

nm = rep.tables.get("v1_nonmember_picks")
share = nm["non_members"].sum() / nm["picks"].sum() if nm is not None and len(nm) else None
cov = rep.tables.get("coverage_by_date")
covered = (
    cov["members_with_bar"].sum() / cov["members"].sum() if cov is not None and len(cov) else None
)
nifty = g("Nifty 100 index", "CAGR", "v2")
tiles = [
    (
        "Momentum CAGR",
        f"{pct(g('Momentum', 'CAGR', 'v1'))} → {pct(g('Momentum', 'CAGR', 'v2'))}",
        delta_chip(-1, pp(-(g("Momentum", "CAGR", "v1_minus_v2") or 0)))
        + f"Nifty 100 {pct(nifty)}",
    ),
    (
        "Equal weight CAGR",
        f"{pct(g('Equal weight', 'CAGR', 'v1'))} → {pct(g('Equal weight', 'CAGR', 'v2'))}",
        delta_chip(-1, pp(-(g("Equal weight", "CAGR", "v1_minus_v2") or 0)))
        + "the universe's bias alone",
    ),
    (
        "Momentum Sharpe",
        f"{num(g('Momentum', 'Sharpe', 'v1'))} → {num(g('Momentum', 'Sharpe', 'v2'))}",
        "rf 0%",
    ),
    (
        "Picks not in the index",
        pct(share, 0) if share is not None else "–",
        "of today's-list picks weren't members on the day",
    ),
]
cols = st.columns(4, gap="small")
for col, (label, value, sub) in zip(cols, tiles, strict=True):
    with col, card(f"s-{label}", height=132):
        html(tile(label, value, sub))


# ----- curves ----------------------------------------------------------------------------------

v1_info, v2_info = find_run(rep.manifest.get("v1_run")), find_run(rep.manifest.get("v2_run"))
left, right = st.columns([1.5, 1], gap="medium")
with left, card("s-curves"):
    section(
        "Same rules, two universes",
        "Grey dashed = today's list (biased); blue = point-in-time list.",
    )
    if v1_info is None or v2_info is None:
        st.info("The two run folders named in this report are not in runs/.")
    else:
        v1, v2 = get_run(v1_info), get_run(v2_info)
        lines = [
            (v1.equity["strategy"], "Momentum, today's list", DISCOUNTED, "dash", 2),
            (v2.equity["strategy"], "Momentum, point-in-time", SERIES_COLORS["strategy"], None, 2),
            (v1.equity["equal_weight"], "Equal weight, today's list", DISCOUNTED, "dot", 1.4),
            (
                v2.equity["equal_weight"],
                "Equal weight, point-in-time",
                SERIES_COLORS["equal_weight"],
                None,
                1.6,
            ),
            (v2.equity["nifty100"], "Nifty 100", SERIES_COLORS["nifty100"], None, 1.6),
        ]
        fig = go.Figure()
        for eq, name, colour, dash, width in lines:
            fig.add_trace(
                go.Scatter(
                    x=eq.index,
                    y=eq / 1e5,
                    name=name,
                    mode="lines",
                    line=dict(color=colour, width=width, dash=dash),
                    hovertemplate="₹%{y:,.1f} L<extra>" + name + "</extra>",
                )
            )
        end_labels(
            fig,
            [
                (
                    lines[i][0].index[-1],
                    lines[i][0].iloc[-1] / 1e5,
                    f"₹{lines[i][0].iloc[-1] / 1e5:,.1f} L",
                    lines[i][2],
                )
                for i in (0, 1)
            ],
            log=True,
        )
        style(fig, 400, "value, ₹ lakh (log)")
        log_axis(fig)
        fig.update_layout(margin=dict(r=70), legend=dict(font=dict(size=11)))
        show(fig)

with right, card("s-bars"):
    section("CAGR, v1 vs v2", "The Nifty 100 index is identical in both: it needs no list.")
    fig = go.Figure()
    for col_name, name, colour in (
        ("v1", "Today's list", DISCOUNTED),
        ("v2", "Point-in-time", SERIES_COLORS["strategy"]),
    ):
        names = ["Momentum", "Equal weight", "Nifty 100 index"]
        y = [g(n, "CAGR", col_name) for n in names]
        fig.add_trace(
            go.Bar(
                x=[n.replace(" index", "") for n in names],
                y=y,
                name=name,
                marker=dict(color=colour, cornerradius=4, line=dict(color="white", width=2)),
                text=[pct(v) for v in y],
                textposition="outside",
                textfont=dict(size=11, color=INK_2),
                cliponaxis=False,
                hovertemplate="%{y:.1%}<extra>" + name + "</extra>",
            )
        )
    style(fig, 400, "CAGR", hover="closest")
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    show(fig)


# ----- where it comes from ---------------------------------------------------------------------

left, right = st.columns([1.5, 1], gap="medium")
with left, card("s-nonmembers"):
    section(
        "Picks that weren't in the index yet",
        "At each rebalance, how many of today's-list picks were not Nifty 100 members that day.",
    )
    if nm is not None and len(nm):
        fig = go.Figure(
            go.Bar(
                x=pd.to_datetime(nm["date"]),
                y=nm["non_members"],
                marker=dict(color=DISCOUNTED, cornerradius=2),
                customdata=nm["non_member_symbols"],
                hovertemplate="%{x|%b %Y}: %{y} of 10<br>%{customdata}<extra></extra>",
            )
        )
        style(fig, 260, "picks", hover="closest")
        fig.update_yaxes(range=[0, max(10, int(nm["picks"].max()))], dtick=2)
        show(fig)
with right, card("s-coverage"):
    section("What v2 still misses")
    html(
        '<div class="note">'
        + (
            f"<b>{covered:.1%}</b> of member-days on signal dates had a price bar; the rest "
            "(mostly companies that merged away or delisted) could not be picked, which leaves "
            "a small bias of unknown direction.<br><br>"
            if covered is not None
            else ""
        )
        + "Membership is an independent reconstruction from NSE press releases, not an "
        "official file, and starts in <b>2015</b>: the main 2010-2018 result has no v2 "
        "counterpart.</div>"
    )

with card("s-table"):
    section("Every metric", "Bias = v1 − v2; positive means today's list flattered the result.")
    t = gap.copy()

    def fmt(metric: str, v: float) -> str:
        if pd.isna(v):
            return "–"
        if metric.startswith("End value"):
            return inr_full(v)
        if metric == "Sharpe":
            return num(v)
        return pct(v, 1 if "Turnover" not in metric else 0)

    for c in ("v1", "v2"):
        t[c] = [fmt(m, v) for m, v in zip(t["metric"], t[c], strict=True)]
    t["v1_minus_v2"] = [
        "–"
        if pd.isna(v)
        else (inr_full(v) if m.startswith("End value") else f"{v:+.2f}" if m == "Sharpe" else pp(v))
        for m, v in zip(gap["metric"], gap["v1_minus_v2"], strict=True)
    ]
    st.dataframe(
        t.rename(
            columns={
                "series": "Series",
                "metric": "Metric",
                "v1": "v1 · today's list",
                "v2": "v2 · point-in-time",
                "v1_minus_v2": "Bias (v1 − v2)",
            }
        ),
        hide_index=True,
        width="stretch",
        height=36 * (len(t) + 1),
    )
