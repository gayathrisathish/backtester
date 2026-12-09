# Survivorship bias, in-sample (2015-01-01 to 2018-12-31)

- v1 run (today's Nifty 100 list): `2026-12-09_172206_surv-v1-momentum-12-1-top10`, 2015-01-01 to 2018-12-31
- v2 run (point-in-time membership): `2026-12-09_172207_surv-v2-momentum-12-1-top10`, 2015-01-01 to 2018-12-31
- Same frozen rules, costs, capital and trading days; only the universe differs.

## The gap (bias = v1 - v2)

| Series | Metric | v1 (today's list) | v2 (point-in-time) | v1 - v2 (bias) |
|---|---|---|---|---|
| Momentum | CAGR | 21.2% | 16.7% | +4.5 pts |
| Momentum | Volatility (ann.) | 19.5% | 19.4% | +0.1 pts |
| Momentum | Sharpe | 1.10 | 0.91 | +0.19 |
| Momentum | Max drawdown | -21.2% | -25.7% | +4.4 pts |
| Momentum | Turnover / year | 312% | 364% | -51 pts |
| Momentum | Costs / year | 1.5% | 1.7% | -0.2 pts |
| Momentum | End value (₹) | 2,154,841 | 1,854,833 | +300,008 |
| Equal weight | CAGR | 11.0% | 5.4% | +5.7 pts |
| Equal weight | Volatility (ann.) | 15.2% | 14.4% | +0.8 pts |
| Equal weight | Sharpe | 0.78 | 0.44 | +0.34 |
| Equal weight | Max drawdown | -20.1% | -20.7% | +0.7 pts |
| Equal weight | Turnover / year | 38% | 42% | -3 pts |
| Equal weight | Costs / year | 0.6% | 0.7% | -0.1 pts |
| Equal weight | End value (₹) | 1,520,259 | 1,232,296 | +287,963 |
| Nifty 100 index | CAGR | 7.6% | 7.6% | +0.0 pts |
| Nifty 100 index | Volatility (ann.) | 13.7% | 13.7% | +0.0 pts |
| Nifty 100 index | Sharpe | 0.61 | 0.61 | +0.00 |
| Nifty 100 index | Max drawdown | -21.5% | -21.5% | +0.0 pts |
| Nifty 100 index | Turnover / year | - | - | - |
| Nifty 100 index | Costs / year | - | - | - |
| Nifty 100 index | End value (₹) | 1,339,290 | 1,339,290 | +0 |

CAGR, v1 minus v2: momentum +4.5 pts, equal weight +5.7 pts. Positive = today's list overstated the return. The equal-weight gap is the bias of the universe alone (no stock picking); the momentum gap is how much of it reached the strategy's result.

## Where the v1 bias comes from

201 of v1's 470 picks (42.8%) were stocks that were NOT in the Nifty 100 on the day they were picked: they are in v1 only because they are in today's list. Details: `v1_nonmember_picks.csv`.

## What v2 still misses (data coverage)

- On the signal dates there were 4,732 member-days; 4,536 (95.9%) had a price bar. The rest could not be picked.
- Ex-members with NO Yahoo price data in this window (9): ABIRLANUVO, CAIRN, GSKCONS, HDFC, IDFC, INGVYSYABK, PEL, RELCAPITAL, TATAMTRDVR.
- Members with partial data (0): none.
- Stocks with no data are mostly companies that merged away or delisted. Their absence leaves a little survivorship bias in v2, in an unknown direction (a merger is often at a premium; a delisting is often a collapse). Details: `coverage_by_symbol.csv`, `coverage_by_date.csv`.

## Caveats

- Point-in-time membership is an independent reconstruction from NSE press releases (data/constituents/pit/SOURCE.md), not an official file.
- Starts 2015: there is no point-in-time list for 2010-2014, so the main 2010-2018 in-sample result has no v2 counterpart.
- Same caveats as every run: placeholder cost rates, Sharpe at 0% risk-free, Nifty 100 is a price index (no dividends).
