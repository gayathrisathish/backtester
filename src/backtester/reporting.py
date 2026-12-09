"""Plots and saved runs: everything a finished backtest writes to disk.

A saved run is one folder that holds the exact settings AND the results, so any number in a
report can be traced back to the config that produced it (and re-run). The format is plain
CSV / JSON / YAML / PNG on purpose: a notebook, a spreadsheet or the planned Streamlit
dashboard can read it without importing the engine. docs/REPORTING.md lists every file.

    runs/<run_id>/
        manifest.json         what, when, which code (git commit) and which data (file hashes)
        config.yaml           the backtest config exactly as used (plus the data config)
        metrics.json          headline metrics per series: strategy, equal_weight, nifty100
        metrics.csv           the same as a table (one row per metric, one column per series)
        equity.csv            daily values of all three series, rebased to the same capital
        drawdown.csv          daily drawdown of all three series
        monthly_returns.csv   one row per month per series (long format)
        rebalances.csv        per signal date: turnover, costs, picks, eligible count
        trades.csv            every fill (date, symbol, side, quantity, price, costs)
        equity.png, drawdown.png, monthly_returns.png
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from backtester.config import REPO_ROOT  # noqa: E402
from backtester.events import FillEvent  # noqa: E402
from backtester.metrics import Metrics, drawdown_series, monthly_return_table, monthly_returns  # noqa: E402

# ----- look ---------------------------------------------------------------------------------

# Fixed colour per series, so the strategy is the same blue in every chart. The three hues
# were checked for colour-blind separation; every chart also names each line in a legend and
# at its end, so nothing relies on colour alone.
SERIES_COLORS = {"strategy": "#257de0", "equal_weight": "#f47230", "nifty100": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Diverging red -> grey -> blue for monthly returns: losses red, gains blue, ~0 neutral grey.
_DIVERGING = LinearSegmentedColormap.from_list("ret", ["#ec4647", "#efefef", "#257de0"])


def _style(ax: plt.Axes) -> None:
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")


def _end_labels(
    ax: plt.Axes, frame: pd.DataFrame, labels: Mapping[str, str], fmt: Callable[[float], str]
) -> None:
    """Name each line at its right end, nudged apart so labels never overlap."""
    ends = sorted(((frame[c].iloc[-1], c) for c in frame.columns), key=lambda t: t[0])
    lo, hi = ax.get_ylim()
    log = ax.get_yscale() == "log"
    to_axes = (
        (lambda v: (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)))
        if log
        else (lambda v: (v - lo) / (hi - lo))
    )
    last = -1.0
    for value, col in ends:
        y = max(to_axes(value), last + 0.06)
        last = y
        ax.annotate(
            f"{labels[col]}  {fmt(value)}",
            xy=(1.0, y),
            xycoords="axes fraction",
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )


def plot_equity(equity: pd.DataFrame, labels: Mapping[str, str], title: str, path: Path) -> Path:
    """Equity curves of every column on a log scale (equal % moves look equal)."""
    fig, ax = plt.subplots(figsize=(11, 5))
    for col in equity.columns:
        ax.plot(
            equity.index, equity[col] / 1e5, color=SERIES_COLORS.get(col), lw=2, label=labels[col]
        )
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("value, ₹ lakh (log scale)", color=TEXT_2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    _style(ax)
    _end_labels(ax, equity / 1e5, labels, lambda v: f"₹{v:,.1f}L")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.subplots_adjust(right=0.80)
    return _save(fig, path)


def plot_drawdown(
    drawdown: pd.DataFrame, labels: Mapping[str, str], title: str, path: Path
) -> Path:
    """Drawdown from the running peak for every column (0% = at a new high)."""
    fig, ax = plt.subplots(figsize=(11, 4))
    for col in drawdown.columns:
        ax.plot(
            drawdown.index,
            drawdown[col] * 100,
            color=SERIES_COLORS.get(col),
            lw=1.5,
            label=labels[col],
        )
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_ylabel("drawdown from peak", color=TEXT_2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    _style(ax)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        fontsize=9,
        ncols=len(drawdown.columns),
    )  # below the axes, so it never covers the deepest drawdowns
    fig.tight_layout()
    return _save(fig, path)


def plot_monthly_heatmap(table: pd.DataFrame, title: str, path: Path) -> Path:
    """Years x months grid of returns, each cell printed in %, plus the full-year return.

    The colour scale is symmetric around 0 so a gain and a loss of the same size are equally
    strong. The printed numbers mean the chart is also its own table.
    """
    months = [str(m) for m in range(1, 13)]
    values = table[months].to_numpy(dtype=float) * 100
    year = table["Year"].to_numpy(dtype=float) * 100
    limit = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1.0

    fig, (ax, ax_y) = plt.subplots(
        1, 2, figsize=(12, 0.45 * len(table) + 1.6), gridspec_kw={"width_ratios": [12, 1.4]}
    )
    ax.imshow(values, cmap=_DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    year_limit = np.nanmax(np.abs(year)) if np.isfinite(year).any() else 1.0
    ax_y.imshow(year[:, None], cmap=_DIVERGING, vmin=-year_limit, vmax=year_limit, aspect="auto")

    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for a, cols in ((ax, names), (ax_y, ["Year"])):
        a.set_xticks(range(len(cols)), cols)
        a.set_yticks(range(len(table)), [str(y) for y in table.index])
        a.tick_params(length=0, colors=TEXT_2, labelsize=9)
        a.xaxis.tick_top()
        for s in a.spines.values():
            s.set_visible(False)
    ax_y.set_yticklabels([])

    def write(a: plt.Axes, grid: np.ndarray, lim: float) -> None:
        for (r, c), v in np.ndenumerate(grid):
            if np.isfinite(v):
                strong = abs(v) > 0.6 * lim  # white text only on the darkest cells
                a.text(
                    c,
                    r,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if strong else TEXT,
                )

    write(ax, values, limit)
    write(ax_y, year[:, None], year_limit)
    ax.set_title(title + " (monthly return, %)", color=TEXT, loc="left", fontsize=11, pad=24)
    fig.tight_layout()
    return _save(fig, path)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----- saved runs ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    """Fingerprint of a data file: if it changes, re-running will not reproduce the results."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state(repo: Path = REPO_ROOT) -> dict[str, Any]:
    """Current commit and whether there are uncommitted changes (None outside a git repo)."""

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "uncommitted_changes": None if status is None else bool(status)}


def make_run_id(name: str, now: datetime | None = None) -> str:
    """Folder name: sortable timestamp, then a readable name (e.g. 2026-12-08_183000_momentum)."""
    now = now or datetime.now()
    return f"{now:%Y-%m-%d_%H%M%S}_{name}"


def trades_frame(fills: list[FillEvent]) -> pd.DataFrame:
    """The trade log as a table, one row per fill."""
    return pd.DataFrame(
        [
            {
                "date": f.date,
                "symbol": f.symbol,
                "side": f.side.name,
                "quantity": f.quantity,
                "fill_price": f.fill_price,
                "gross_value": f.gross_value,
                "fees": f.commission,
                "slippage": f.slippage,
            }
            for f in fills
        ],
        columns=[
            "date",
            "symbol",
            "side",
            "quantity",
            "fill_price",
            "gross_value",
            "fees",
            "slippage",
        ],
    )


def save_run(
    runs_dir: Path,
    run_id: str,
    *,
    config: Mapping[str, Any],
    equity: pd.DataFrame,
    labels: Mapping[str, str],
    metrics: Mapping[str, Metrics],
    rebalances: pd.DataFrame,
    trades: pd.DataFrame,
    manifest: Mapping[str, Any],
    title: str,
) -> Path:
    """Write one complete run folder and return its path. Refuses to overwrite a run.

    ``equity`` has one column per series (``strategy`` first), indexed by date, all starting
    from the same capital. ``metrics`` has the same keys. ``manifest`` is extra information
    (dates, notes, data hashes) merged into manifest.json.
    """
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    with (run_dir / "config.yaml").open("w") as f:
        yaml.safe_dump(dict(config), f, sort_keys=False, allow_unicode=True)

    full_manifest = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "series": {k: labels[k] for k in equity.columns},
        "git": git_state(),
        "python": platform.python_version(),
        "packages": {"pandas": pd.__version__, "numpy": np.__version__},
        **manifest,
    }
    _write_json(run_dir / "manifest.json", full_manifest)

    metric_dicts = {k: m.to_dict() for k, m in metrics.items()}
    _write_json(run_dir / "metrics.json", metric_dicts)
    pd.DataFrame(metric_dicts).rename_axis("metric").to_csv(run_dir / "metrics.csv")

    equity.rename_axis("date").to_csv(run_dir / "equity.csv", float_format="%.4f")
    drawdown = equity.apply(drawdown_series)
    drawdown.rename_axis("date").to_csv(run_dir / "drawdown.csv", float_format="%.6f")
    monthly = pd.concat(
        [
            monthly_returns(equity[c])
            .to_timestamp()
            .rename_axis("month")
            .reset_index()
            .assign(series=c)
            for c in equity.columns
        ]
    )[["month", "series", "return"]]
    monthly.to_csv(run_dir / "monthly_returns.csv", index=False, float_format="%.6f")
    rebalances.to_csv(run_dir / "rebalances.csv")
    trades.to_csv(run_dir / "trades.csv", index=False)

    capital = f"₹{equity.iloc[0, 0] / 1e5:,.0f} lakh"
    plot_equity(equity, labels, f"{title}: growth of {capital}", run_dir / "equity.png")
    plot_drawdown(drawdown, labels, f"{title}: drawdowns", run_dir / "drawdown.png")
    plot_monthly_heatmap(
        monthly_return_table(equity["strategy"]),
        labels["strategy"],
        run_dir / "monthly_returns.png",
    )
    return run_dir


def _write_json(path: Path, obj: Any) -> None:
    with path.open("w") as f:
        json.dump(obj, f, indent=2, default=str, ensure_ascii=False)
        f.write("\n")
