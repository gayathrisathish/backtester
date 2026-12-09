"""Phase 7 metrics, each checked against a hand calculation or a direct pandas formula."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from backtester.metrics import (
    annualized_volatility,
    cagr,
    compute_metrics,
    daily_returns,
    drawdown_series,
    max_drawdown,
    monthly_return_table,
    monthly_returns,
    sharpe_ratio,
    total_return,
)


def curve(values, start="2010-01-01", freq="B"):
    return pd.Series(
        values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float
    )


def test_total_return_and_cagr_by_hand():
    # Exactly 2 calendar years (731 days = 2.0014 years of 365.25 days) and a doubling.
    eq = pd.Series([100.0, 200.0], index=pd.to_datetime(["2010-01-01", "2012-01-02"]))
    assert total_return(eq) == pytest.approx(1.0)
    years = 731 / 365.25
    assert cagr(eq) == pytest.approx(2 ** (1 / years) - 1)


def test_cagr_of_steady_growth_matches_the_growth_rate():
    days = pd.date_range("2010-01-01", "2020-01-01", freq="D")
    years = (days - days[0]).days / 365.25
    eq = pd.Series(1_000_000 * 1.10**years, index=days)
    assert cagr(eq) == pytest.approx(0.10, rel=1e-9)


def test_volatility_and_sharpe_match_pandas_formula():
    rng = np.random.default_rng(0)
    eq = curve(1e6 * np.cumprod(1 + rng.normal(0.0005, 0.01, 500)))
    r = eq.pct_change().dropna()
    assert annualized_volatility(eq) == pytest.approx(r.std() * math.sqrt(252))
    assert sharpe_ratio(eq) == pytest.approx(r.mean() / r.std() * math.sqrt(252))
    rf_daily = 1.06 ** (1 / 252) - 1
    assert sharpe_ratio(eq, 0.06) == pytest.approx((r - rf_daily).mean() / r.std() * math.sqrt(252))
    assert sharpe_ratio(eq, 0.06) < sharpe_ratio(eq)  # a risk-free rate lowers Sharpe
    assert annualized_volatility(eq, 250) == pytest.approx(r.std() * math.sqrt(250))


def test_sharpe_is_nan_when_returns_never_vary():
    assert math.isnan(sharpe_ratio(curve([100.0, 100.0, 100.0])))


def test_max_drawdown_dates_and_depth():
    #            peak 120 -> trough 60 (-50%) -> back to 120 on the 7th value
    eq = curve([100, 120, 90, 60, 80, 110, 120, 130])
    dd = max_drawdown(eq)
    assert dd.max_drawdown == pytest.approx(-0.5)
    assert dd.peak == eq.index[1]
    assert dd.trough == eq.index[3]
    assert dd.recovery == eq.index[6]
    assert dd.days_to_recover == (eq.index[6] - eq.index[1]).days
    assert drawdown_series(eq).max() == 0.0
    assert drawdown_series(eq).iloc[3] == pytest.approx(-0.5)


def test_max_drawdown_without_recovery():
    dd = max_drawdown(curve([100, 150, 120, 140]))
    assert dd.max_drawdown == pytest.approx(-0.2)
    assert dd.recovery is None and dd.days_to_recover is None


def test_monthly_returns_chain_to_the_total_return():
    rng = np.random.default_rng(1)
    eq = curve(1e6 * np.cumprod(1 + rng.normal(0.0004, 0.01, 400)), start="2010-01-15")
    m = monthly_returns(eq)
    assert str(m.index[0]) == "2010-01"  # partial first month kept, measured from the start
    assert m.iloc[0] == pytest.approx(eq[:"2010-01-31"].iloc[-1] / eq.iloc[0] - 1)
    assert m.iloc[1] == pytest.approx(eq[:"2010-02-28"].iloc[-1] / eq[:"2010-01-31"].iloc[-1] - 1)
    assert (1 + m).prod() - 1 == pytest.approx(total_return(eq))


def test_monthly_table_years_and_compounded_year_column():
    eq = curve(1e6 * np.cumprod(np.full(400, 1.001)), start="2010-03-01")
    table = monthly_return_table(eq)
    assert list(table.columns) == [*[str(m) for m in range(1, 13)], "Year"]
    assert np.isnan(table.loc[2010, "1"]) and np.isnan(table.loc[2010, "2"])  # before the start
    year_2010 = eq[:"2010-12-31"].iloc[-1] / eq.iloc[0] - 1
    assert table.loc[2010, "Year"] == pytest.approx(year_2010)


def test_compute_metrics_trading_fields():
    eq = curve(np.linspace(1e6, 1.2e6, 505))  # ~2 years of business days
    reb = pd.DataFrame(
        {"turnover": [0.5, 0.2, 0.3], "commission": [100.0, 50.0, 50.0], "slippage": [10.0] * 3}
    )
    m = compute_metrics(eq, reb, initial_capital=1e6)
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    assert m.rebalances == 3
    assert m.avg_turnover_per_rebalance == pytest.approx(1 / 3)
    assert m.annual_turnover == pytest.approx(1.0 / years)
    assert m.total_fees == 200 and m.total_slippage == 30 and m.total_costs == 230
    assert m.costs_pct_of_initial_capital == pytest.approx(230 / 1e6)
    assert m.annual_cost_drag == pytest.approx(230 / eq.mean() / years)
    assert m.max_drawdown == 0.0 and m.max_drawdown_recovery is not None


def test_index_metrics_have_no_trading_fields_and_are_valid_json():
    m = compute_metrics(curve([100.0, 100.0, 100.0]))
    d = m.to_dict()
    assert d["total_costs"] is None and d["annual_turnover"] is None
    assert d["sharpe"] is None  # NaN becomes null, so the file is strict JSON
    json.loads(json.dumps(d, allow_nan=False))


def test_bad_curves_are_rejected():
    with pytest.raises(ValueError):
        daily_returns(curve([100.0]))
    with pytest.raises(ValueError):
        total_return(curve([100.0, 0.0]))
    with pytest.raises(ValueError):
        cagr(curve([100.0, 110.0])[::-1])
