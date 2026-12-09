"""Phase 8 summaries: robustness grid and cost sensitivity tables, charts and write-ups.

These functions only turn already-computed run metrics into tables, PNGs and a short
markdown summary. They never run a backtest and never choose anything: the grid summary
reports the spread across ALL settings and marks the setting fixed in advance (the spec's
12-1, top 10), it does not highlight a "best" cell. Picking the best cell after looking would
be exactly the parameter tuning the project rules forbid.

Each summary goes in its own folder under ``evaluation.reports_dir`` (reports/evaluation/),
NOT under runs/: the dashboard treats every runs/ folder as one backtest. The individual
backtests behind a summary ARE saved in runs/ as normal run folders, and the summary lists
their run ids so every number can be traced.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from backtester.experiment import ExperimentResult  # noqa: E402
from backtester.reporting import TEXT, TEXT_2, _save, git_state, make_run_id  # noqa: E402

_SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#257de0"])
_DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])


def result_row(result: ExperimentResult) -> dict[str, Any]:
    """The numbers one run contributes to a summary table (fractions, rupees)."""
    s = result.metrics["strategy"]
    ew = result.metrics["equal_weight"]
    nifty = result.metrics["nifty100"]
    return {
        "run_id": result.run_dir.name,
        "cagr": s.cagr,
        "volatility": s.annualized_volatility,
        "sharpe": s.sharpe,
        "max_drawdown": s.max_drawdown,
        "annual_turnover": s.annual_turnover,
        "total_costs": s.total_costs,
        "annual_cost_drag": s.annual_cost_drag,
        "end_value": s.end_value,
        "ew_cagr": ew.cagr,
        "nifty_cagr": nifty.cagr,
        "cagr_minus_ew": s.cagr - ew.cagr,
        "cagr_minus_nifty": s.cagr - nifty.cagr,
    }


# ----- robustness grid ------------------------------------------------------------------------


def grid_table(results: Mapping[tuple[int, int], ExperimentResult]) -> pd.DataFrame:
    """One row per (lookback_months, top_n) cell, sorted by lookback then top N."""
    rows = [
        {"lookback_months": lb, "top_n": n, **result_row(r)}
        for (lb, n), r in sorted(results.items())
    ]
    return pd.DataFrame(rows)


def grid_spread(table: pd.DataFrame) -> pd.DataFrame:
    """Min, median and max across all cells, and how many cells beat equal weight / Nifty."""
    cols = ["cagr", "sharpe", "max_drawdown", "annual_turnover", "cagr_minus_ew"]
    spread = table[cols].agg(["min", "median", "max"]).T
    spread["range"] = spread["max"] - spread["min"]
    return spread


def plot_grid(table: pd.DataFrame, baseline: tuple[int, int], title: str, path: Path) -> Path:
    """Four heatmaps (CAGR, Sharpe, max drawdown, CAGR minus equal weight), lookback x top N.

    Every cell prints its value, so the chart is also a table. The frozen setting is outlined
    and labelled; no cell is marked "best".
    """
    lookbacks = sorted(table["lookback_months"].unique())
    tops = sorted(table["top_n"].unique())
    panels = [
        ("cagr", "CAGR", "{:.1%}", False),
        ("sharpe", "Sharpe (rf 0%)", "{:.2f}", False),
        ("max_drawdown", "Max drawdown", "{:.1%}", False),
        ("cagr_minus_ew", "CAGR minus equal weight", "{:+.1%}", True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (col, name, fmt, diverging) in zip(axes, panels, strict=True):
        grid = (
            table.pivot(index="lookback_months", columns="top_n", values=col)
            .reindex(index=lookbacks, columns=tops)
            .to_numpy(dtype=float)
        )
        if diverging:
            lim = np.nanmax(np.abs(grid)) or 1.0
            ax.imshow(grid, cmap=_DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
        else:
            ax.imshow(grid, cmap=_SEQUENTIAL, aspect="auto")
        for (r, c), v in np.ndenumerate(grid):
            if np.isfinite(v):
                ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=10, color=TEXT)
        ax.set_xticks(range(len(tops)), [f"top {n}" for n in tops])
        ax.set_yticks(range(len(lookbacks)), [f"{lb} mo" for lb in lookbacks])
        ax.tick_params(length=0, colors=TEXT_2, labelsize=9)
        ax.set_title(name, color=TEXT, fontsize=10, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        if baseline[0] in lookbacks and baseline[1] in tops:
            r, c = lookbacks.index(baseline[0]), tops.index(baseline[1])
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, lw=2.2, edgecolor=TEXT))
    axes[0].set_ylabel("lookback (skip 1 month)", color=TEXT_2)
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    note = "Outlined: the setting fixed in advance by the spec (not chosen from this grid)."
    fig.text(0.01, 0.01, note, color=TEXT_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    return _save(fig, path)


# ----- cost sensitivity -----------------------------------------------------------------------


def cost_table(results: Mapping[float, ExperimentResult]) -> pd.DataFrame:
    """One row per cost multiplier (1.0 = config costs, 2.0 = doubled)."""
    rows = [{"cost_multiplier": k, **result_row(r)} for k, r in sorted(results.items())]
    table = pd.DataFrame(rows)
    if 1.0 in results:
        base = table.loc[table["cost_multiplier"] == 1.0].iloc[0]
        table["cagr_change_vs_1x"] = table["cagr"] - base["cagr"]
        table["sharpe_change_vs_1x"] = table["sharpe"] - base["sharpe"]
    return table


def plot_costs(table: pd.DataFrame, title: str, path: Path) -> Path:
    """Strategy CAGR and equal-weight CAGR at each cost multiplier, side by side."""
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(table))
    w = 0.38
    bars_s = ax.bar(x - w / 2, table["cagr"] * 100, w, color="#257de0", label="Momentum")
    bars_e = ax.bar(x + w / 2, table["ew_cagr"] * 100, w, color="#f47230", label="Equal weight")
    for bars in (bars_s, bars_e):
        for b in bars:
            ax.annotate(
                f"{b.get_height():.1f}%",
                (b.get_x() + b.get_width() / 2, b.get_height()),
                ha="center", va="bottom", fontsize=9, color=TEXT,
                xytext=(0, 2), textcoords="offset points",
            )  # fmt: skip
    ax.set_xticks(x, [f"costs x{m:g}" for m in table["cost_multiplier"]])
    ax.set_ylabel("CAGR, %", color=TEXT_2)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.tick_params(colors=TEXT_2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


# ----- writing a summary folder ---------------------------------------------------------------


def pct(x: float | None, signed: bool = False) -> str:
    """Format a fraction as a percentage for report tables; '-' for missing values."""
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def markdown_table(df: pd.DataFrame) -> str:
    """A small DataFrame as a GitHub markdown table (no extra dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.to_numpy()) + " |")
    return "\n".join(lines)


def save_summary(
    reports_dir: Path,
    name: str,
    *,
    tables: Mapping[str, pd.DataFrame],
    summary_md: str,
    manifest: Mapping[str, Any],
) -> Path:
    """Create ``reports_dir/<timestamp>_<name>/`` with CSV tables, summary.md, manifest.json.

    Returns the folder; plots are added to it by the caller. Never overwrites.
    """
    out = reports_dir / make_run_id(name)
    out.mkdir(parents=True, exist_ok=False)
    for fname, table in tables.items():
        table.to_csv(out / fname, index=False, float_format="%.6f")
    (out / "summary.md").write_text(summary_md)
    with (out / "manifest.json").open("w") as f:
        json.dump(
            {"summary": name, "git": git_state(), **manifest},
            f, indent=2, default=str, ensure_ascii=False,
        )  # fmt: skip
        f.write("\n")
    return out


def run_ids(results: Sequence[ExperimentResult]) -> list[str]:
    """Run-folder names of the given experiment results, for summaries and manifests."""
    return [r.run_dir.name for r in results]
