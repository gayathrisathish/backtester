"""Performance metrics, computed with pandas AFTER a backtest has finished (never in the loop).

Every function takes a daily equity curve: a pandas Series of portfolio values indexed by
date, one value per trading day at the close. The same functions are applied to the strategy
and to both benchmarks, so all three are measured in exactly the same way.

Conventions (also written into every saved run's metrics, so a reader never has to guess):

- Daily returns are close-to-close changes of the equity curve. The first day is the base, so
  a curve with N days has N-1 returns.
- CAGR uses calendar time: (end / start) ** (1 / years) - 1 with years = days / 365.25. It does
  not depend on how many trading days a year happens to have.
- Volatility and Sharpe annualise daily numbers with ``periods_per_year`` trading days
  (config: 252, the usual convention; NSE has ~245-250 a year, a ~1% difference in
  volatility).
- Sharpe = mean daily excess return / standard deviation of daily returns * sqrt(periods).
  The risk-free rate is 0% (decided in CLAUDE.md), which flatters Sharpe compared with
  using Indian T-bill yields of ~4-8%; the report says so.
- Max drawdown = worst fall from a running peak, as a negative fraction (-0.35 = -35%).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.25  # calendar days, for CAGR


def _check(equity: pd.Series) -> pd.Series:
    if len(equity) < 2:
        raise ValueError("need at least two equity values")
    if not equity.index.is_monotonic_increasing:
        raise ValueError("equity index must be sorted by date")
    if (equity <= 0).any():
        raise ValueError("equity must stay positive")
    return equity.astype(float)


def daily_returns(equity: pd.Series) -> pd.Series:
    """Close-to-close returns of the equity curve (the first day has none)."""
    equity = _check(equity)
    return equity.pct_change().iloc[1:]


def years_between(equity: pd.Series) -> float:
    """Calendar years from the first to the last date of the curve."""
    days = (pd.Timestamp(equity.index[-1]) - pd.Timestamp(equity.index[0])).days
    return days / DAYS_PER_YEAR


def total_return(equity: pd.Series) -> float:
    """End value / start value - 1."""
    equity = _check(equity)
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def cagr(equity: pd.Series) -> float:
    """Compound annual growth rate over calendar time."""
    equity = _check(equity)
    years = years_between(equity)
    if years <= 0:
        raise ValueError("equity curve must span more than one calendar day")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def annualized_volatility(equity: pd.Series, periods_per_year: int = 252) -> float:
    """Standard deviation of daily returns (sample, ddof=1) times sqrt(periods_per_year)."""
    return float(daily_returns(equity).std(ddof=1) * math.sqrt(periods_per_year))


def sharpe_ratio(
    equity: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252
) -> float:
    """Annualised Sharpe ratio of daily returns.

    ``risk_free_rate`` is an annual rate, turned into the equivalent daily rate by
    compounding: (1 + rf) ** (1 / periods) - 1. With rf = 0 this is mean / std * sqrt(252).
    Returns NaN if the returns never vary (Sharpe is undefined then).
    """
    rets = daily_returns(equity)
    rf_daily = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = rets - rf_daily
    std = rets.std(ddof=1)
    if not std > 0:
        return float("nan")
    return float(excess.mean() / std * math.sqrt(periods_per_year))


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Fall from the running peak on each day: 0 at a new high, negative below it."""
    equity = _check(equity)
    return equity / equity.cummax() - 1.0


@dataclass(frozen=True)
class Drawdown:
    """The worst peak-to-trough fall and when it happened.

    ``recovery`` is the first day back at or above the old peak, or None if the curve never
    got back there before the end of the data.
    """

    max_drawdown: float
    peak: pd.Timestamp
    trough: pd.Timestamp
    recovery: pd.Timestamp | None

    @property
    def days_to_recover(self) -> int | None:
        """Calendar days from the peak to the recovery (None if not recovered)."""
        return None if self.recovery is None else (self.recovery - self.peak).days


def max_drawdown(equity: pd.Series) -> Drawdown:
    """Worst drawdown of the curve, with its peak, trough and recovery dates."""
    dd = drawdown_series(equity)
    trough = dd.idxmin()
    equity = equity.astype(float)
    # The peak is the last running-maximum day before the trough.
    peak = equity.loc[:trough].idxmax()
    after = equity.loc[trough:]
    recovered = after[after >= equity.loc[peak]]
    recovery = pd.Timestamp(recovered.index[0]) if len(recovered) else None
    return Drawdown(float(dd.min()), pd.Timestamp(peak), pd.Timestamp(trough), recovery)


def monthly_returns(equity: pd.Series) -> pd.Series:
    """Return of each calendar month, from the last close of the previous month.

    The first month is measured from the first value of the curve (the start of the run),
    so a partial first or last month is a partial-month return, not dropped.
    """
    equity = _check(equity)
    month_end = equity.groupby(equity.index.to_period("M")).last()
    base = pd.concat(
        [pd.Series([equity.iloc[0]], index=[month_end.index[0] - 1]), month_end.iloc[:-1]]
    )
    rets = month_end.to_numpy() / base.to_numpy() - 1.0
    return pd.Series(rets, index=month_end.index, name="return")


def monthly_return_table(equity: pd.Series) -> pd.DataFrame:
    """Years as rows, months 1-12 as columns, plus a compounded "Year" column.

    Months the curve does not cover are NaN. This is the table behind the heatmap.
    """
    rets = monthly_returns(equity)
    table = pd.DataFrame(
        {"year": rets.index.year, "month": rets.index.month, "return": rets.to_numpy()}
    ).pivot(index="year", columns="month", values="return")
    table = table.reindex(columns=range(1, 13))
    table["Year"] = (1.0 + table[list(range(1, 13))]).prod(axis=1, min_count=1) - 1.0
    table.columns = [str(c) for c in table.columns]
    return table


@dataclass(frozen=True)
class Metrics:
    """The headline numbers for one equity curve (strategy or benchmark).

    Trading fields (turnover, costs) are None for the Nifty 100 index, which is not traded.
    Fractions, not percentages: 0.12 = 12%.
    """

    start: str
    end: str
    years: float
    start_value: float
    end_value: float
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe: float
    max_drawdown: float
    max_drawdown_peak: str
    max_drawdown_trough: str
    max_drawdown_recovery: str | None
    rebalances: int | None = None
    avg_turnover_per_rebalance: float | None = None
    annual_turnover: float | None = None
    total_fees: float | None = None
    total_slippage: float | None = None
    total_costs: float | None = None
    costs_pct_of_initial_capital: float | None = None
    annual_cost_drag: float | None = None

    def to_dict(self) -> dict[str, float | int | str | None]:
        """Plain dict with NaN turned into None, so it is valid JSON."""
        out = asdict(self)
        return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in out.items()}


def compute_metrics(
    equity: pd.Series,
    rebalances: pd.DataFrame | None = None,
    initial_capital: float | None = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> Metrics:
    """All headline metrics for one curve.

    ``rebalances`` is ``Portfolio.rebalance_frame()`` (columns turnover, commission, slippage).
    Pass it for anything traded through the engine; leave it out for the index.

    Turnover: the average per rebalance, and the annual figure = sum of every rebalance's
    turnover / years (e.g. 12 rebalances of 30% = 360% a year). The very first rebalance
    invests the starting cash, which counts as 50% turnover by the Phase 5 definition, so it
    is included: it is a real trade that really paid costs.

    Costs: fees (brokerage, taxes, exchange and depository charges) plus slippage, in rupees,
    and as a share of starting capital. ``annual_cost_drag`` = total costs / average equity /
    years: roughly how much return per year the costs took.
    """
    equity = _check(equity)
    dd = max_drawdown(equity)
    years = years_between(equity)
    fields: dict = {
        "start": f"{equity.index[0]:%Y-%m-%d}",
        "end": f"{equity.index[-1]:%Y-%m-%d}",
        "years": years,
        "start_value": float(equity.iloc[0]),
        "end_value": float(equity.iloc[-1]),
        "total_return": total_return(equity),
        "cagr": cagr(equity),
        "annualized_volatility": annualized_volatility(equity, periods_per_year),
        "sharpe": sharpe_ratio(equity, risk_free_rate, periods_per_year),
        "max_drawdown": dd.max_drawdown,
        "max_drawdown_peak": f"{dd.peak:%Y-%m-%d}",
        "max_drawdown_trough": f"{dd.trough:%Y-%m-%d}",
        "max_drawdown_recovery": None if dd.recovery is None else f"{dd.recovery:%Y-%m-%d}",
    }
    if rebalances is not None:
        capital = float(initial_capital if initial_capital is not None else equity.iloc[0])
        fees = float(rebalances["commission"].sum())
        slip = float(rebalances["slippage"].sum())
        costs = fees + slip
        fields.update(
            rebalances=int(len(rebalances)),
            avg_turnover_per_rebalance=(
                float(rebalances["turnover"].mean()) if len(rebalances) else 0.0
            ),
            annual_turnover=float(rebalances["turnover"].sum()) / years,
            total_fees=fees,
            total_slippage=slip,
            total_costs=costs,
            costs_pct_of_initial_capital=costs / capital,
            annual_cost_drag=costs / float(np.mean(equity)) / years,
        )
    return Metrics(**fields)
