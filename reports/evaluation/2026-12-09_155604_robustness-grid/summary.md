# Robustness grid, in-sample 2010-01-01 to 2018-12-31

Momentum with costs, 88 stocks. Frozen rules: lookback 12, top 10 (fixed by the spec before this grid was run).
Equal-weight universe CAGR 17.7%, Nifty 100 (price index) 8.9%.

| setting | CAGR | Sharpe | MaxDD | Turnover | vs_EW |
|---|---|---|---|---|---|
| 6-1, top 5 | 22.4% | 0.99 | -32.4% | 585% | +4.7% |
| 6-1, top 10 | 21.8% | 1.15 | -25.0% | 491% | +4.1% |
| 6-1, top 20 | 18.0% | 1.10 | -23.7% | 391% | +0.3% |
| 9-1, top 5 | 24.5% | 1.12 | -35.5% | 466% | +6.8% |
| 9-1, top 10 | 22.6% | 1.22 | -30.8% | 397% | +4.9% |
| 9-1, top 20 | 19.6% | 1.19 | -27.9% | 329% | +1.9% |
| 12-1, top 5 | 27.7% | 1.26 | -27.3% | 373% | +10.0% |
| 12-1, top 10 (frozen) | 25.7% | 1.37 | -26.6% | 337% | +7.9% |
| 12-1, top 20 | 24.7% | 1.47 | -22.1% | 268% | +7.0% |

- CAGR ranges from 18.0% to 27.7% (median 22.6%).
- Sharpe ranges from 0.99 to 1.47.
- 9 of 9 settings beat the equal-weight universe; 9 of 9 beat the Nifty 100 price index.

Read this as: do the conclusions depend on one setting? Not: which setting is best.
Same caveats as every run: survivorship bias (today's constituents), placeholder costs, Sharpe at 0% risk-free, Nifty 100 without dividends.

Run folders: 2026-12-09_155557_grid-momentum-6-1-top5, 2026-12-09_155557_grid-momentum-6-1-top10, 2026-12-09_155558_grid-momentum-6-1-top20, 2026-12-09_155559_grid-momentum-9-1-top5, 2026-12-09_155600_grid-momentum-9-1-top10, 2026-12-09_155601_grid-momentum-9-1-top20, 2026-12-09_155602_grid-momentum-12-1-top5, 2026-12-09_155602_grid-momentum-12-1-top10, 2026-12-09_155603_grid-momentum-12-1-top20
