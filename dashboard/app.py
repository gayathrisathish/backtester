"""Backtest dashboard: the project's results, and every saved run behind them.

Start it from the repo root:

    uv run streamlit run dashboard/app.py

It is a VIEWER. It reads the run folders written by the scripts (docs/REPORTING.md) and the
Phase 8/9 summaries in reports/, and never runs a backtest, never reads price data and has no
parameter controls, so it cannot be used to tune the strategy.

Pages (top navigation, one file each in dashboard/views/):
  Overview      the story in one screen: in-sample -> out-of-sample -> survivorship-free
  Run explorer  one run in depth: performance, returns, holdings, trading & costs, reproduce
  Robustness    Phase 8: parameter grid, costs x2, the 2020 crash and rebound
  Survivorship  Phase 9: today's Nifty 100 list vs point-in-time membership
  Compare runs  any saved runs side by side

Shared look and data loading: dashboard/common.py. Data logic: src/backtester/runstore.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Pages import the shared helpers as `common`; make sure this folder is importable however
# the app is started (streamlit run, or Streamlit's test runner).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import apply_style  # noqa: E402

st.set_page_config(
    page_title="Momentum backtest · Nifty 100",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="collapsed",
)
apply_style()

VIEWS = Path(__file__).resolve().parent / "views"
PAGES = [
    st.Page(str(VIEWS / "overview.py"), title="Overview", default=True),
    st.Page(str(VIEWS / "explorer.py"), title="Run explorer", url_path="runs"),
    st.Page(str(VIEWS / "robustness.py"), title="Robustness", url_path="robustness"),
    st.Page(str(VIEWS / "survivorship.py"), title="Survivorship", url_path="survivorship"),
    st.Page(str(VIEWS / "compare.py"), title="Compare runs", url_path="compare"),
]
st.navigation(PAGES, position="top").run()
