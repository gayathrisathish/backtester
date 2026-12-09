"""Shared look and helpers for every dashboard page: palette, CSS, number formats, chart style.

Pages import from here so the whole app has one typography, one set of colours and one chart
style. Nothing here computes results: data logic lives in src/backtester/runstore.py (tested).
"""

from __future__ import annotations

import math
import os
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from backtester.config import REPO_ROOT, load_config
from backtester.runstore import Report, Run, RunInfo, finite, latest_reports, list_runs, load_run

# ----- palette ---------------------------------------------------------------------------------

# Series colours are the same as the saved PNGs (reporting.SERIES_COLORS), so a run looks the
# same everywhere. They are the first three slots of a colour-blind-checked categorical order;
# lines are also named in legends/tooltips so colour never carries identity alone.
SERIES_COLORS = {"strategy": "#257de0", "equal_weight": "#f47230", "nifty100": "#00b894"}
# Different RUNS on the compare page: a fixed order, never cycled (max 8 runs).
RUN_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
# A result we show but no longer believe (e.g. the survivorship-biased run) is drawn in grey,
# dashed, so the eye lands on the honest line first.
DISCOUNTED = "#9a9a9a"
FEES_COLOR, SLIPPAGE_COLOR = "#6a4ce2", "#f2a600"

INK, INK_2, INK_3 = "#16191d", "#5f6670", "#8a9099"  # primary / secondary / tertiary text
GRID, AXIS, LINE = "#ececec", "#c9c9c9", "#e6e6e3"
SURFACE, PLANE = "#ffffff", "#f6f6f4"  # card surface / page background (.streamlit/config.toml)
UP, DOWN = "#0b7a33", "#c0392b"  # text colour for better / worse deltas (always with a sign)
# Returns: losses red, gains blue, grey midpoint (never a hue in the middle).
DIVERGING = [[0.0, "#ec4647"], [0.5, "#efefef"], [1.0, "#257de0"]]
# One hue, light -> dark, for magnitudes (pick rank, grid cells).
SEQUENTIAL = [[0.0, "#e3effc"], [0.5, "#6aabf1"], [1.0, "#0f4a96"]]

SHORT_LABELS = {"strategy": "Strategy", "equal_weight": "Equal weight", "nifty100": "Nifty 100"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

# ----- page CSS --------------------------------------------------------------------------------

# Streamlit's theme (.streamlit/config.toml) sets colours, font and radius. This adds the few
# things a theme cannot: white cards on the off-white page, metric tiles, badges, the hero.
# Cards are st.container(border=True, key="card-...") and styled through Streamlit's stable
# "st-key-<key>" class, not through generated class names that change between versions.
CSS = f"""
<style>
  .block-container {{padding-top: 3.2rem; padding-bottom: 4rem; max-width: 1320px;}}
  h1, h2, h3, h4, h5 {{letter-spacing: -0.015em; color: {INK};}}
  [class*="st-key-card"] {{background: {SURFACE}; border-radius: 14px;
      box-shadow: 0 1px 2px rgba(16,24,40,0.04);}}
  .eyebrow {{font-size: 0.74rem; font-weight: 600; letter-spacing: 0.08em;
      text-transform: uppercase; color: {INK_3}; margin-bottom: 0.25rem;}}
  .page-title {{font-size: 2.05rem; font-weight: 680; color: {INK}; line-height: 1.15;
      letter-spacing: -0.025em; margin: 0 0 0.35rem 0;}}
  .page-lede {{font-size: 1.02rem; color: {INK_2}; max-width: 54rem; line-height: 1.55;
      margin-bottom: 1.4rem;}}
  .sec-title {{font-size: 1.02rem; font-weight: 640; color: {INK}; margin: 0;}}
  .sec-sub {{font-size: 0.84rem; color: {INK_2}; margin: 0.1rem 0 0.5rem 0; line-height: 1.45;}}

  .tile {{padding: 0.15rem 0.2rem;}}
  .tile-label {{font-size: 0.74rem; color: {INK_2}; font-weight: 600; letter-spacing: 0.04em;
      text-transform: uppercase;}}
  .tile-value {{font-size: 1.85rem; font-weight: 660; color: {INK}; line-height: 1.2;
      margin: 0.25rem 0 0.3rem; letter-spacing: -0.02em;}}
  .tile-value.big {{font-size: 2.6rem;}}
  .tile-sub {{font-size: 0.82rem; color: {INK_2}; line-height: 1.5;
      font-variant-numeric: tabular-nums;}}
  .tile-note {{font-size: 0.78rem; color: {INK_3}; margin-top: 0.45rem; line-height: 1.45;}}
  .delta {{display: inline-block; font-size: 0.76rem; font-weight: 600; border-radius: 6px;
      padding: 0.05rem 0.4rem; margin-right: 0.3rem; font-variant-numeric: tabular-nums;}}
  .delta-up {{color: {UP}; background: #e9f6ee;}}
  .delta-down {{color: {DOWN}; background: #fbecea;}}
  .delta-flat {{color: {INK_2}; background: #f0f0ee;}}
  .step {{display: inline-flex; align-items: center; justify-content: center; width: 1.45rem;
      height: 1.45rem; border-radius: 999px; background: #eef2f7; color: {INK_2};
      font-size: 0.74rem; font-weight: 650; margin-right: 0.45rem;}}
  .step.on {{background: {INK}; color: white;}}

  .badge {{display: inline-block; padding: 0.12rem 0.55rem; margin: 0 0.3rem 0.3rem 0;
      border-radius: 999px; font-size: 0.74rem; font-weight: 560; border: 1px solid;}}
  .badge-ok {{color: #0b5a2a; background: #edf7f0; border-color: #cde9d6;}}
  .badge-info {{color: #1d4f91; background: #eef4fc; border-color: #d3e3f7;}}
  .badge-warn {{color: #7a4a00; background: #fff6e5; border-color: #f2dcab;}}
  .badge-muted {{color: {INK_2}; background: #f3f3f1; border-color: {LINE};}}

  .note {{font-size: 0.8rem; color: {INK_2}; line-height: 1.5;}}
  .note b {{color: {INK};}}
  .flow {{display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem;
      font-size: 0.82rem; color: {INK_2};}}
  .flow .node {{border: 1px solid {LINE}; border-radius: 8px; padding: 0.3rem 0.6rem;
      background: #fafaf8; color: {INK}; font-weight: 560;}}
  .flow .evt {{font-size: 0.72rem; color: {INK_3};}}

  .pick {{display: flex; align-items: center; border-bottom: 1px solid #f0f0ee;
      padding: 0.42rem 0.1rem; font-variant-numeric: tabular-nums; font-size: 0.9rem;}}
  .pick:last-child {{border-bottom: none;}}
  .pick-rank {{color: {INK_3}; font-size: 0.78rem; width: 2rem;}}
  .pick-sym {{font-weight: 600; flex: 1; color: {INK};}}
  .pick-qty {{color: {INK_2}; font-size: 0.84rem;}}
  .tag-new {{color: #1d4f91; background: #eef4fc; border-radius: 5px; padding: 0 0.32rem;
      font-size: 0.68rem; margin-left: 0.45rem; font-weight: 650; letter-spacing: 0.03em;}}
  [data-testid="stMetricValue"] {{font-size: 1.45rem; font-weight: 640;}}
  [data-testid="stMetricLabel"] p {{font-size: 0.8rem; color: {INK_2};}}
  .stTabs [data-baseweb="tab-list"] {{gap: 1.2rem;}}
  .stTabs [data-baseweb="tab"] {{padding: 0.5rem 0.1rem; font-weight: 560;}}
</style>
"""


def apply_style() -> None:
    """Inject the page CSS. Called once per rerun from app.py."""
    st.markdown(CSS, unsafe_allow_html=True)


# ----- number formats --------------------------------------------------------------------------


def pct(x: float | None, digits: int = 1, sign: bool = False) -> str:
    """Format a fraction as a percentage; a dash when missing."""
    v = finite(x)
    if v is None:
        return "–"
    return f"{v:+.{digits}%}".replace("-", "−") if sign else f"{v:.{digits}%}".replace("-", "−")


def pp(x: float | None, digits: int = 1) -> str:
    """A difference of two percentages, in percentage points: +8.0 pp."""
    v = finite(x)
    return "–" if v is None else f"{v * 100:+.{digits}f} pp".replace("-", "−")


def num(x: float | None, digits: int = 2) -> str:
    """Format a number to ``digits`` decimals; a dash when missing."""
    v = finite(x)
    return "–" if v is None else f"{v:.{digits}f}".replace("-", "−")


def inr(x: float | None) -> str:
    """Rupees in lakh / crore, the way an Indian reader says them (₹72.0 L, ₹1.25 Cr)."""
    v = finite(x)
    if v is None:
        return "–"
    sign = "−" if v < 0 else ""
    v = abs(v)
    if v >= 1e7:
        return f"{sign}₹{v / 1e7:,.2f} Cr"
    if v >= 1e5:
        return f"{sign}₹{v / 1e5:,.1f} L"
    return f"{sign}₹{v:,.0f}"


def inr_full(x: float | None) -> str:
    """Full rupee amount with Indian digit grouping: ₹72,04,120."""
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
    return f"{'−' if neg else ''}₹{out}"


def short_date(d: object) -> str:
    """Format a date as e.g. 09 Dec 2026; a dash when missing."""
    return "–" if d is None or pd.isna(d) else f"{pd.Timestamp(d):%d %b %Y}"


# ----- small HTML pieces -----------------------------------------------------------------------


def card(key: str, height: int | str = "content"):  # noqa: ANN201  (a Streamlit container)
    """A white bordered card. ``key`` must be unique on the page."""
    return st.container(border=True, key=f"card-{key}", height=height)


def page_header(eyebrow: str, title: str, lede: str = "") -> None:
    """Eyebrow line, large title and a one-paragraph intro at the top of a page."""
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div><div class="page-title">{title}</div>'
        + (f'<div class="page-lede">{lede}</div>' if lede else ""),
        unsafe_allow_html=True,
    )


def section(title: str, sub: str = "") -> None:
    """A section heading inside a card, with an optional one-line explanation."""
    st.markdown(
        f'<div class="sec-title">{title}</div>'
        + (f'<div class="sec-sub">{sub}</div>' if sub else '<div style="height:.4rem"></div>'),
        unsafe_allow_html=True,
    )


def delta_chip(diff: float | None, text: str, higher_is_better: bool | None = True) -> str:
    """A small green/red chip such as "+8.0 pp". Neutral grey when better/worse doesn't apply."""
    d = finite(diff)
    if d is None:
        return ""
    kind = "flat"
    if higher_is_better is not None and d != 0:
        kind = "up" if (d > 0) == higher_is_better else "down"
    return f'<span class="delta delta-{kind}">{text}</span>'


def tile(label: str, value: str, sub: str = "", note: str = "", big: bool = False) -> str:
    """HTML of one metric tile: label, value, a context line and an optional footnote."""
    return (
        f'<div class="tile"><div class="tile-label">{label}</div>'
        f'<div class="tile-value{" big" if big else ""}">{value}</div>'
        + (f'<div class="tile-sub">{sub}</div>' if sub else "")
        + (f'<div class="tile-note">{note}</div>' if note else "")
        + "</div>"
    )


def badges(items: list[tuple[str, str]]) -> str:
    """Row of rounded badges; each item is (kind, text), kind in ok/info/warn/muted."""
    return "".join(f'<span class="badge badge-{k}">{escape(t)}</span>' for k, t in items)


def html(markup: str) -> None:
    """Render trusted HTML built by this app (never user or file text without escape())."""
    st.markdown(markup, unsafe_allow_html=True)


# ----- charts ----------------------------------------------------------------------------------

pio.templates["backtester"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, size=12, color=INK),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        colorway=RUN_COLORS,
        hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(color=INK, family=FONT)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, x=0, title_text="", font=dict(color=INK_2)
        ),
        xaxis=dict(
            showgrid=False,
            linecolor=AXIS,
            tickfont=dict(color=INK_2),
            ticks="outside",
            tickcolor=AXIS,
            ticklen=4,
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor=GRID,
            zeroline=False,
            tickfont=dict(color=INK_2),
            title=dict(font=dict(color=INK_2, size=11)),
            linecolor=AXIS,
        ),
        margin=dict(l=8, r=8, t=36, b=8),
    )
)
pio.templates.default = "plotly_white+backtester"


def style(fig: go.Figure, height: int, y_title: str = "", hover: str = "x unified") -> go.Figure:
    """Size a figure and set its y-axis title and hover mode (the template does the rest)."""
    fig.update_layout(height=height, hovermode=hover)
    fig.update_yaxes(title_text=y_title)
    return fig


def show(fig: go.Figure) -> None:
    """Render a Plotly figure full-width with a quiet toolbar."""
    # theme=None: use our template, not Streamlit's chart theme (which would override it).
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
    )


def log_axis(fig: go.Figure) -> None:
    """Log y-axis with 1-2-5 ticks (₹ lakh), instead of Plotly's crowded 6-7-8-9 minor labels."""
    ticks = [m * 10**e for e in range(-1, 5) for m in (1, 2, 5)]
    fig.update_yaxes(type="log", tickvals=ticks, tickformat=",~g")


def end_labels(
    fig: go.Figure, points: list[tuple[object, float, str, str]], log: bool = False
) -> None:
    """Label lines at their right end (x, y, text, colour).

    On a log axis Plotly places annotations in log10 units, hence ``log``.
    """
    for x, y, text, colour in points:
        fig.add_annotation(
            x=x,
            y=math.log10(y) if log else y,
            text=text,
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(size=11, color=colour),
        )


# ----- data access (cached) --------------------------------------------------------------------


def _repo_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else REPO_ROOT / p


def _config() -> dict:
    try:
        return load_config(REPO_ROOT / "config" / "backtest.yaml") or {}
    except OSError:
        return {}


def runs_dir() -> Path:
    """BACKTESTER_RUNS_DIR if set, else `reporting.runs_dir` from config/backtest.yaml."""
    env = os.environ.get("BACKTESTER_RUNS_DIR")
    if env:
        return Path(env).expanduser()
    return _repo_path(_config().get("reporting", {}).get("runs_dir", "runs"))


def reports_dirs() -> list[Path]:
    """Where the Phase 8/9 summaries are: BACKTESTER_REPORTS_DIR, else the two config paths."""
    env = os.environ.get("BACKTESTER_REPORTS_DIR")
    if env:
        return [Path(env).expanduser()]
    cfg = _config()
    return [
        _repo_path(cfg.get("evaluation", {}).get("reports_dir", "reports/evaluation")),
        _repo_path(cfg.get("survivorship", {}).get("reports_dir", "reports/survivorship")),
    ]


def _stamp(path: Path) -> float:
    """Newest modification time in a folder, so caches refresh when a run is saved."""
    if not path.is_dir():
        return 0.0
    return max([path.stat().st_mtime, *(p.stat().st_mtime for p in path.iterdir())])


@st.cache_data(show_spinner=False)
def _cached_runs(path: str, stamp: float) -> tuple[list[RunInfo], list[str]]:
    return list_runs(Path(path))


def all_runs() -> tuple[list[RunInfo], list[str]]:
    """Every readable saved run, newest first, plus folders that were skipped."""
    d = runs_dir()
    return _cached_runs(str(d), _stamp(d))


@st.cache_data(show_spinner=False)
def _cached_run(path: str, stamp: float) -> Run:
    return load_run(Path(path))


def get_run(info: RunInfo | Path | str) -> Run:
    """Load a run, re-reading it only if its files changed."""
    path = Path(info.path if isinstance(info, RunInfo) else info)
    return _cached_run(str(path), _stamp(path))


@st.cache_data(show_spinner=False)
def _cached_reports(paths: tuple[str, ...], stamps: tuple[float, ...]) -> dict[str, Report]:
    return latest_reports(*(Path(p) for p in paths))


def reports() -> dict[str, Report]:
    """Newest Phase 8/9 report of each kind (robustness-grid, 2020-check, ...)."""
    dirs = reports_dirs()
    return _cached_reports(tuple(map(str, dirs)), tuple(_stamp(d) for d in dirs))


def find_run(run_id: str | None) -> RunInfo | None:
    """The saved run with this id, if it exists."""
    return next((r for r in all_runs()[0] if r.run_id == run_id), None)


def missing(what: str, command: str | None = None) -> None:
    """A calm empty state: what is missing and the command that makes it."""
    st.info(f"{what} not found yet.")
    if command:
        st.code(command, language="bash")
