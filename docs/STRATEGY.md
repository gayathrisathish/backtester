# Phase 6: the momentum strategy

Code: `CrossSectionalMomentum` and `month_end_dates` in `src/backtester/strategy.py`.
Settings: the `momentum` section and `warmup_start` in `config/backtest.yaml`.
Run: `uv run python scripts/run_momentum.py` (in-sample only; refuses dates after 2018).

## The rule, step by step

On the last trading day of each month (the signal is taken at that day's close, orders fill at
the next trading day's open):

1. **Momentum** for each stock = close at the month-end 1 month ago / close at the month-end
   12 months ago - 1. The most recent month is skipped because one-month winners tend to
   give some of it back (short-term reversal), which would muddy a 12-month trend signal.
2. **Eligible** stocks only:
   - it has a bar today (it is trading now; also drops stocks whose data has ended);
   - it has a price on or before the month-end 12 months ago (a full lookback);
   - at most `max_missing_days` (5) trading days without a bar from that month-end to today.
3. **Rank** by momentum, highest first. Ties go to the alphabetically first symbol, only so
   that two runs always give the same answer.
4. **Hold** the top 10 at equal weight (1/10 each). If fewer than 10 are eligible, the
   ones there are share the money equally; if none is, the portfolio goes to cash.
   Everything not picked is sold. There is no "only buy if momentum is positive" filter:
   the spec is pure relative momentum, so in a falling market it still holds the 10 least-bad.

The engine then does the rest exactly as in Phase 5: sells first, then buys, whole shares,
fees and slippage, turnover and costs recorded per rebalance.

## Design choices (and why)

| Choice | Why |
|---|---|
| Month-ends from the trading calendar: a day is a month-end if the next trading day is in another month | Holidays are handled for free (e.g. if the 30th is a holiday, the 29th is the month-end). |
| The strategy is given the calendar (dates only) up front | Knowing "today is the last trading day of the month" needs tomorrow's date. That is realistic: NSE publishes its holiday list in advance. Only an unscheduled closure would be "known" early. Prices still come only through the DataHandler. |
| The calendar's final day is never a month-end | Without a next day we cannot know the month is over, and an order could not fill anyway. So with `end: 2018-12-31` the last rebalance is end of November 2018. |
| Momentum measured month-end to month-end, not "252 and 21 trading days" | Matches how the academic 12-1 signal is defined (monthly returns) and lines up exactly with the rebalance dates. |
| "Close at a month-end" = the stock's last close on or before that day | Covers a stock with no bar on that exact day. The missing-days check keeps that close at most a few days old. |
| Warm-up: `warmup_start: 2009-01-01`, `start: 2010-01-01` | 2009 bars are loaded as history the strategy can read but are never replayed, so nothing trades in 2009 and the equity curve starts on 1 Jan 2010. The first signal is the end of January 2010 (the first month-end with 12 month-ends behind it), so the portfolio is in cash for January 2010. |
| `max_missing_days` = 5, also in `config/data.yaml` | Same rule as the Phase 1 eligibility plot, already confirmed; a test checks the two stay equal. |
| Stocks that list after the backtest end are left out by the run script | Today's Nifty 100 includes companies that listed after 2018; they have no bars to replay and could never be picked. |

## How it is tested (`tests/test_momentum.py`)

- Scores, eligibility and picks are compared on every month-end with an independent pandas
  calculation (pivot table + forward fill), for (12,1,10), (6,1,5) and (9,0,3), on a tidy and a
  messy synthetic universe and, on your Mac, the real in-sample data.
- Skip month: a stock whose whole rise is in the last month scores 0 and is not picked; with
  `skip_months: 0` (control) it wins.
- Look-ahead: every stock's prices after a cut-off date are scrambled; no score, signal,
  order or fill on or before the cut-off changes.
- Timing: signals only on month-ends, fills on the next trading day.
- Eligibility edge cases: late listers, a 3-week data hole, a stock whose data stops, a missing
  bar on the month-end itself, fewer than 10 eligible, none eligible.
- Mutation check while building: deliberately breaking the skip month, the lookback length,
  the missing-days rule, the "trading today" rule, the ranking order, or letting the
  DataHandler leak one future bar each made several tests fail.
