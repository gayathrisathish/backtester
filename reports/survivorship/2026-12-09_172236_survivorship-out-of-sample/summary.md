# Survivorship bias, out-of-sample (2019-01-01 to 2026-11-30)

- v1 run (today's Nifty 100 list): `2026-12-09_160519_oos-momentum-12-1-top10`, 2019-01-01 to 2026-11-30
- v2 run (point-in-time membership): `2026-12-09_172236_surv-v2-momentum-12-1-top10`, 2019-01-01 to 2026-11-30
- Same frozen rules, costs, capital and trading days; only the universe differs.

## The gap (bias = v1 - v2)

| Series | Metric | v1 (today's list) | v2 (point-in-time) | v1 - v2 (bias) |
|---|---|---|---|---|
| Momentum | CAGR | 33.5% | 8.1% | +25.5 pts |
| Momentum | Volatility (ann.) | 25.0% | 24.2% | +0.8 pts |
| Momentum | Sharpe | 1.31 | 0.45 | +0.86 |
| Momentum | Max drawdown | -40.2% | -43.2% | +2.9 pts |
| Momentum | Turnover / year | 350% | 372% | -22 pts |
| Momentum | Costs / year | 1.5% | 1.8% | -0.3 pts |
| Momentum | End value (₹) | 9,863,384 | 1,848,805 | +8,014,579 |
| Equal weight | CAGR | 26.0% | 14.9% | +11.2 pts |
| Equal weight | Volatility (ann.) | 17.7% | 16.9% | +0.8 pts |
| Equal weight | Sharpe | 1.43 | 0.93 | +0.50 |
| Equal weight | Max drawdown | -36.6% | -36.3% | -0.3 pts |
| Equal weight | Turnover / year | 32% | 35% | -3 pts |
| Equal weight | Costs / year | 0.3% | 0.4% | -0.1 pts |
| Equal weight | End value (₹) | 6,244,212 | 2,998,104 | +3,246,108 |
| Nifty 100 index | CAGR | 11.8% | 11.8% | +0.0 pts |
| Nifty 100 index | Volatility (ann.) | 17.2% | 17.2% | +0.0 pts |
| Nifty 100 index | Sharpe | 0.75 | 0.75 | +0.00 |
| Nifty 100 index | Max drawdown | -38.1% | -38.1% | +0.0 pts |
| Nifty 100 index | Turnover / year | - | - | - |
| Nifty 100 index | Costs / year | - | - | - |
| Nifty 100 index | End value (₹) | 2,422,700 | 2,422,700 | +0 |

CAGR, v1 minus v2: momentum +25.5 pts, equal weight +11.2 pts. Positive = today's list overstated the return. The equal-weight gap is the bias of the universe alone (no stock picking); the momentum gap is how much of it reached the strategy's result.

## Where the v1 bias comes from

404 of v1's 940 picks (43.0%) were stocks that were NOT in the Nifty 100 on the day they were picked: they are in v1 only because they are in today's list. Details: `v1_nonmember_picks.csv`.

## What v2 still misses (data coverage)

- On the signal dates there were 9,428 member-days; 9,297 (98.6%) had a price bar. The rest could not be picked.
- Ex-members with NO Yahoo price data in this window (4): HDFC, MINDTREE, PEL, TATAMTRDVR.
- Members with partial data (2): SIEMENS, SOLARINDS.
- Stocks with no data are mostly companies that merged away or delisted. Their absence leaves a little survivorship bias in v2, in an unknown direction (a merger is often at a premium; a delisting is often a collapse). Details: `coverage_by_symbol.csv`, `coverage_by_date.csv`.

## Caveats

- Point-in-time membership is an independent reconstruction from NSE press releases (data/constituents/pit/SOURCE.md), not an official file.
- Starts 2015: there is no point-in-time list for 2010-2014, so the main 2010-2018 in-sample result has no v2 counterpart.
- Same caveats as every run: placeholder cost rates, Sharpe at 0% risk-free, Nifty 100 is a price index (no dividends).
- v1 is the saved one-time run 2026-12-09_160519_oos-momentum-12-1-top10; it was not re-run.
