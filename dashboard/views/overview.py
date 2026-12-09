"""Overview: the project's result in one screen, every number read from saved runs/reports.

The story runs left to right: the in-sample result, the one-time out-of-sample run, and the
same out-of-sample run on a survivorship-free universe. Then the four checks (robustness,
costs, 2020, survivorship) and how the engine works. Nothing is typed in by hand: if a run or
report is missing, its piece of the page says so instead.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from common import (
    DISCOUNTED,
    INK_2,
    SERIES_COLORS,
    all_runs,
    card,
    delta_chip,
    end_labels,
    get_run,
    html,
    log_axis,
    page_header,
    pct,
    pp,
    reports,
    section,
    show,
    style,
    tile,
)

from backtester.runstore import RunInfo, finite, headline_runs

runs, _ = all_runs()
heads = headline_runs(runs)
reps = reports()

page_header(
    "NSE · Nifty 100 · event-driven backtest",
    "Cross-sectional momentum, tested honestly",
    "An event-driven engine replays daily bars one at a time, fills at the next open and "
    "charges Indian transaction costs and slippage. The demo strategy holds the 10 Nifty 100 "
    "stocks with the strongest 12-1 momentum, equal weight, rebalanced monthly, from ₹10 lakh. "
    "The point is the engine and an honest evaluation, not alpha.",
)

if not runs:
    st.info("No saved runs yet. Make the main run from the repo root, then reload this page.")
    st.code("uv run python scripts/run_momentum.py", language="bash")
    st.stop()


# ----- the result, step by step ----------------------------------------------------------------

STEPS = [
    ("in_sample", "In-sample", "Rules built and debugged here. Today's Nifty 100 list."),
    ("oos_v1", "Out-of-sample", "Rules frozen first, then run once. Today's Nifty 100 list."),
    (
        "oos_v2",
        "Without survivorship bias",
        "Same out-of-sample run, on the stocks really in the index each month.",
    ),
]


def metric(info: RunInfo | None, series: str, key: str) -> float | None:
    """One saved metric of one series of a run (None if the run or value is missing)."""
    if info is None:
        return None
    return finite(get_run(info).metrics.get(series, {}).get(key))


cols = st.columns(3, gap="medium")
for i, (col, (key, title, note)) in enumerate(zip(cols, STEPS, strict=True), start=1):
    info = heads.get(key)
    with col, card(f"step-{key}", height=192):
        head = f'<span class="step{" on" if i == len(STEPS) else ""}">{i}</span>{title}'
        if info is None:
            html(tile(head, "–", note="Run not saved yet."))
            continue
        cagr = metric(info, "strategy", "cagr")
        ew = metric(info, "equal_weight", "cagr")
        nifty = metric(info, "nifty100", "cagr")
        chip = (
            delta_chip(cagr - ew, pp(cagr - ew) + " vs equal weight")
            if cagr is not None and ew is not None
            else ""
        )
        html(
            tile(
                head,
                f"{pct(cagr)} <span style='font-size:.9rem;color:{INK_2};font-weight:500'>"
                "CAGR</span>",
                f"{chip}<br>{info.period_label} · EW {pct(ew)} · Nifty 100 {pct(nifty)}",
                note,
                big=True,
            )
        )

# Grouped bars: the same three numbers per step, so the drop is visible at a glance.
with card("ladder"):
    section(
        "CAGR at each step",
        "Momentum against its two benchmarks. The equal-weight universe uses the same stocks, "
        "engine, costs and rebalance dates, so the gap to it is stock selection alone.",
    )
    present = [(k, t) for k, t, _ in STEPS if k in heads]
    x = [f"{t}<br><span style='font-size:11px'>{heads[k].period_label}</span>" for k, t in present]
    fig = go.Figure()
    for s, name in (
        ("strategy", "Momentum"),
        ("equal_weight", "Equal-weight universe"),
        ("nifty100", "Nifty 100 (price index)"),
    ):
        y = [metric(heads[k], s, "cagr") for k, _ in present]
        fig.add_trace(
            go.Bar(
                x=x,
                y=y,
                name=name,
                marker=dict(
                    color=SERIES_COLORS[s], cornerradius=4, line=dict(color="white", width=2)
                ),
                text=[pct(v) for v in y],
                textposition="outside",
                textfont=dict(size=11, color=INK_2),
                cliponaxis=False,
                hovertemplate="%{y:.1%}<extra>" + name + "</extra>",
            )
        )
    style(fig, 330, hover="closest")
    fig.update_layout(barmode="group", bargap=0.32, bargroupgap=0.08)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.add_hline(y=0, line_color="#c9c9c9", line_width=1)
    show(fig)


# ----- the four checks -------------------------------------------------------------------------

st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
html('<div class="eyebrow">The checks behind the number</div>')
c1, c2, c3, c4 = st.columns(4, gap="medium")

with c1, card("find-grid", height=206):
    grid = reps.get("robustness-grid")
    if grid is not None and "grid" in grid.tables:
        g = grid.tables["grid"]
        beat = int((g["cagr_minus_ew"] > 0).sum())
        html(
            tile(
                "Robustness",
                f"{beat} of {len(g)}",
                "settings beat equal weight",
                f"Lookback 6/9/12 × top 5/10/20, in-sample: CAGR {pct(g['cagr'].min())} to "
                f"{pct(g['cagr'].max())}. The result doesn't hinge on one setting.",
            )
        )
    else:
        html(tile("Robustness", "–", note="Run scripts/run_robustness_grid.py."))

with c2, card("find-costs", height=206):
    costs = reps.get("cost-sensitivity")
    if costs is not None and "costs" in costs.tables and len(costs.tables["costs"]) > 1:
        c = costs.tables["costs"].sort_values("cost_multiplier")
        x1, x2 = c.iloc[0], c.iloc[-1]
        html(
            tile(
                f"Costs ×{x2['cost_multiplier']:g}",
                pp(x2["cagr"] - x1["cagr"]),
                "CAGR when costs double",
                f"{pct(x1['cagr'])} → {pct(x2['cagr'])}, still {pp(x2['cagr_minus_ew'])} over "
                "equal weight. Cost rates are placeholders.",
            )
        )
    else:
        html(tile("Costs ×2", "–", note="Run scripts/run_cost_sensitivity.py."))

with c3, card("find-2020", height=206):
    y2020 = reps.get("2020-check")
    if y2020 is not None and "windows" in y2020.tables:
        w = y2020.tables["windows"].set_index("window")
        fall = w[w.index.str.startswith("Fall")].iloc[0]
        rebound = w[w.index.str.startswith("Rebound")].iloc[0]
        html(
            tile(
                "2020 crash",
                pp(rebound["strategy_minus_ew"]),
                "vs equal weight, 3 months after the low",
                f"Fell {pct(fall['strategy'])} (equal weight {pct(fall['equal_weight'])}), then "
                + (
                    "rebounded harder: no momentum crash this time."
                    if rebound["strategy_minus_ew"] > 0
                    else "lagged the rebound: the classic momentum crash."
                ),
            )
        )
    else:
        html(tile("2020 crash", "–", note="Run scripts/analyze_2020.py."))

with c4, card("find-surv", height=206):
    surv = reps.get("survivorship-out-of-sample")
    if surv is not None and "gap" in surv.tables:
        gap = surv.tables["gap"]
        row = gap[(gap["series"] == "Momentum") & (gap["metric"] == "CAGR")].iloc[0]
        nm = surv.tables.get("v1_nonmember_picks")
        share = nm["non_members"].sum() / nm["picks"].sum() if nm is not None and len(nm) else None
        html(
            tile(
                "Survivorship bias",
                pp(row["v1_minus_v2"]),
                "CAGR added by using today's list",
                f"Out-of-sample, {pct(row['v1'])} on today's list vs {pct(row['v2'])} on the "
                "real one." + (f" {share:.0%} of picks weren't in the index yet." if share else ""),
            )
        )
    else:
        html(tile("Survivorship bias", "–", note="Run scripts/run_survivorship.py."))


# ----- same rules, two universes ---------------------------------------------------------------

if "oos_v1" in heads and "oos_v2" in heads:
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    with card("oos-curves"):
        v1, v2 = get_run(heads["oos_v1"]), get_run(heads["oos_v2"])
        section(
            "Out-of-sample: same rules, two universes",
            f"₹10 lakh on {heads['oos_v1'].start:%d %b %Y}. Today's list quietly includes the "
            "winners that joined the index later; the point-in-time list does not.",
        )
        lines = [
            (v1.equity["strategy"], "Momentum, today's list", DISCOUNTED, "dash"),
            (v2.equity["strategy"], "Momentum, point-in-time", SERIES_COLORS["strategy"], None),
            (v2.equity["nifty100"], "Nifty 100", SERIES_COLORS["nifty100"], None),
        ]
        fig = go.Figure()
        for eq, name, colour, dash in lines:
            fig.add_trace(
                go.Scatter(
                    x=eq.index,
                    y=eq / 1e5,
                    name=name,
                    mode="lines",
                    line=dict(color=colour, width=2, dash=dash),
                    hovertemplate="₹%{y:,.1f} L<extra>" + name + "</extra>",
                )
            )
        end_labels(
            fig,
            [
                (eq.index[-1], eq.iloc[-1] / 1e5, f"₹{eq.iloc[-1] / 1e5:,.1f} L", c)
                for eq, _, c, _ in lines
            ],
            log=True,
        )
        style(fig, 380, "value, ₹ lakh (log scale)")
        log_axis(fig)
        fig.update_layout(margin=dict(r=70))
        show(fig)


# ----- how it works ----------------------------------------------------------------------------

st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
left, right = st.columns([1.35, 1], gap="medium")
main = heads.get("in_sample")
slippage = (
    get_run(main).backtest_config.get("execution", {}).get("slippage_bps", "–") if main else "–"
)
with left, card("engine"):
    section(
        "How the engine works",
        "Four parts that only talk through events, so the strategy can never see a future bar.",
    )
    html(
        '<div class="flow">'
        '<span class="node">DataHandler</span><span class="evt">market →</span>'
        '<span class="node">Strategy</span><span class="evt">target weights →</span>'
        '<span class="node">Portfolio</span><span class="evt">orders →</span>'
        '<span class="node">Execution</span><span class="evt">fills → Portfolio</span>'
        "</div>"
        '<div class="note" style="margin-top:.8rem">Signals use the month-end close and fill at '
        "the next day's open, with brokerage, STT, exchange fees, stamp duty, GST and "
        f"{slippage} bps of slippage. Whole shares, no leverage, long only. "
        "Correctness tests: buy-and-hold matches "
        "a one-line pandas calculation, a look-ahead test, and cash + positions always "
        "reconcile.</div>",
    )
with right, card("caveats"):
    section("Read the numbers with these in mind")
    html(
        '<div class="note">• Cost rates are <b>placeholders</b> until verified.<br>'
        "• Sharpe uses a <b>0% risk-free rate</b>; T-bills paid ~4-8%.<br>"
        "• Nifty 100 is a <b>price index</b>: no dividends, ~1-1.5%/yr handicap.<br>"
        "• Point-in-time membership exists from <b>2015</b> only.<br>"
        "• Daily bars, market orders, no market impact. 2008 not covered.</div>"
    )
