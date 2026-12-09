# Event-driven backtester for NSE equities

[![tests](https://github.com/gayathrisathish/backtester/actions/workflows/tests.yml/badge.svg)](https://github.com/gayathrisathish/backtester/actions/workflows/tests.yml)

An event-driven backtesting engine in Python, demonstrated with a long-only cross-sectional
momentum strategy on Nifty 100 stocks, 2010 to November 2026.

**The engine is the product.** The strategy is there to show that the engine is correct
and realistic, not to find alpha. I froze the rules, ran the out-of-sample period once, and
then rebuilt the universe point-in-time. The headline result is a negative one, and I think
it is the most useful thing in the repository:

> With today's Nifty 100 list, momentum returned **33.5% a year** out-of-sample (2019 to
> Nov 2026). With the stocks that were actually in the index at each date, it returned
> **8.1% a year**, less than the Nifty 100 index itself (11.8%). **Survivorship bias
> explained most of the apparent edge.**

The write-up of the findings is in [docs/WRITEUP.md](docs/WRITEUP.md).

---

## Contents

- [What it does](#what-it-does)
- [Architecture](#architecture)
- [How the engine is proven correct](#how-the-engine-is-proven-correct)
- [The strategy](#the-strategy)
- [Results](#results)
- [Design decisions](#design-decisions)
- [Known limitations](#known-limitations)
- [How to run it](#how-to-run-it)
- [Repository layout](#repository-layout)

## What it does

- Replays daily bars for about 100 NSE stocks one day at a time, the way a live system sees
  the market. A strategy can only see data up to "today".
- Fills market orders at the next day's open, with slippage, Indian delivery-trade charges
  (brokerage, STT, exchange and SEBI fees, stamp duty, GST, DP charge) and whole-share
  rounding. It never uses leverage.
- Turns a strategy's target weights (`{symbol: weight}`) into rebalancing orders, sells first
  and then buys, and tracks cash, positions, equity, turnover and costs.
- Benchmarks every run against the Nifty 100 index and an equal-weight portfolio of the same
  universe, run through the same engine with the same costs.
- Saves every run (config, metrics, equity curve, trades, plots, git commit, data hashes) to its
  own folder, and a Streamlit dashboard presents the results: an overview of the whole
  evaluation, every run in depth, the robustness and survivorship checks, and run comparison.
- Has a guard that refuses to read out-of-sample prices until the rules are frozen, and logs the
  one out-of-sample attempt.

## Architecture

Four components talk only through events on a single FIFO queue. The main loop
(`src/backtester/backtest.py`) is the only place that knows the order of operations.

```mermaid
flowchart LR
    D[DataHandler<br/>releases one day of bars] -- MarketEvent --> S[Strategy<br/>month-end: target weights]
    D -- MarketEvent --> X
    S -- "SignalEvent (target weights)" --> P[Portfolio<br/>weights to orders,<br/>cash, positions, equity]
    P -- OrderEvent --> X[ExecutionHandler<br/>simulated broker:<br/>next open + slippage + fees]
    X -- FillEvent --> P
```

One trading day, in order:

1. `DataHandler.update_bars()` releases today's bars and emits a `MarketEvent`.
2. The `ExecutionHandler` fills orders from **earlier** days at today's **open**: sells
   first, then buys, limited to the cash available plus those sell proceeds.
3. The `Strategy` looks at bars up to today's **close**. On a rebalance date it emits a
   `SignalEvent` with the whole target portfolio.
4. The `Portfolio` turns that into `OrderEvent`s. They wait in the broker until tomorrow.
5. Any stock whose data has stopped is sold at its last close, and the cash waits for the
   next rebalance.
6. The `Portfolio` marks everything to today's close and records equity.

| File | Role |
|---|---|
| `events.py` | `MarketEvent`, `SignalEvent`, `OrderEvent`, `FillEvent` as frozen dataclasses |
| `data.py` | `HistoricDataHandler`: synced daily bars; `get_latest_bars(symbol, n)` never returns a future bar |
| `strategy.py` | `BuyAndHold`, `EqualWeight`, `CrossSectionalMomentum` |
| `portfolio.py` | Target weights to orders, cash and positions, equity curve, per-rebalance turnover and costs |
| `execution.py`, `costs.py` | Simulated broker, slippage, Indian charges, whole shares |
| `metrics.py`, `benchmarks.py`, `reporting.py` | CAGR, volatility, Sharpe, drawdown, turnover, costs; benchmarks; plots and saved runs |
| `experiment.py`, `evaluation.py`, `freeze.py`, `crash_check.py` | Phase 8 tooling: robustness grid, cost sensitivity, rule freeze and one-time out-of-sample guard, 2020 check |
| `membership.py`, `survivorship.py` | Point-in-time index membership and the v1 vs v2 bias report |
| `prep/` | Download, cleaning, trading calendar, eligibility (data preparation, run once) |

pandas is used to load and prepare data and to compute metrics, but **not inside the event
loop**. The loop works on plain Python objects, which keeps it easy to follow and close to how
a live system would receive data.

## How the engine is proven correct

The strategy results are only worth as much as these tests. There are 375 tests in total.
The ones that need the real price data are skipped on a fresh clone (45 of them). GitHub
Actions runs the linter and all the tests on every push and pull request to `main`
([`.github/workflows/tests.yml`](.github/workflows/tests.yml)); the price data is not in the
repository, so those 45 skip there too and the other 330 must pass. Each
correctness test runs twice: frictionless, and with costs, slippage and whole shares.

| Test | What it proves |
|---|---|
| Buy-and-hold vs pandas (`test_correctness_buy_and_hold.py`) | One stock bought and held through the engine ends at exactly the value a one-line pandas calculation gives, for a toy series and for every real stock. With costs, it matches the pandas value after the same fees. |
| Look-ahead (`test_correctness_lookahead.py`) | Every stock's prices after a cut-off date are scrambled; nothing the strategy saw, signalled or traded before the cut-off changes. A deliberately cheating strategy is caught by the same test, so the test can fail. |
| Accounting (`test_correctness_accounting.py`) | Cash and positions rebuild exactly from the trade log on every day. With flat prices, equity is flat without costs and falls by exactly the fees with them. |
| Multi-asset (`test_correctness_multi_asset.py`) | Equal weight of identical stocks equals buy-and-hold of one; sells always come before buys; fills are at the next open; rebalance records add up; a stock whose data stops is sold at its last close; a late lister joins at the next rebalance. |
| Momentum (`test_momentum.py`) | Scores, eligibility and picks on every month-end match an independent pandas calculation, including on messy synthetic data with gaps, late listers and delistings. |

While building, I broke the engine on purpose (leaking one future bar, dropping the skip
month, changing the lookback, reversing the ranking) to check that the tests fail.

## The strategy

Cross-sectional momentum, long-only, from the plan before any code was written:

- **Signal:** 12-1 momentum, the return from the month-end 12 months ago to the month-end
  1 month ago. The latest month is skipped because one-month winners tend to give some of it
  back (short-term reversal).
- **Eligible:** trading today, has a price 12 months back, at most 5 missing days since then.
- **Pick:** the top 10 by momentum, at equal weight. Everything else is sold.
- **Rebalance:** monthly. The signal uses the last trading day's close and the trades fill at
  the next day's open.
- **Capital:** ₹10,00,000. **Costs:** placeholder Indian delivery charges plus 10 bps slippage
  ([docs/COSTS.md](docs/COSTS.md)).

All parameters live in [`config/backtest.yaml`](config/backtest.yaml). Details in
[docs/STRATEGY.md](docs/STRATEGY.md).

## Results

All numbers are after costs, with Sharpe at a 0% risk-free rate. The Nifty 100 is a price
index (no dividends), while the stocks use dividend-adjusted prices, so the index is
handicapped by about 1-1.5% a year. The equal-weight benchmark uses the same stocks, engine,
costs and rebalance dates as the strategy, so the gap between those two is stock selection
alone. **Cost rates are placeholders, not verified figures.**

### 1. In-sample, 2010-2018, today's Nifty 100 list (v1)

This is the period I built and debugged on. 88 of today's stocks have data here.

| | CAGR | Volatility | Sharpe | Max drawdown | Turnover / yr | Costs / yr |
|---|---|---|---|---|---|---|
| Momentum 12-1, top 10 | 25.7% | 18.3% | 1.37 | -26.6% | 337% | 1.5% |
| Equal-weight universe | 17.7% | 15.4% | 1.16 | -23.2% | 36% | 0.5% |
| Nifty 100 (price index) | 8.9% | 15.5% | 0.64 | -29.8% | - | - |

![In-sample equity curve](runs/2026-12-09_120520_momentum-12-1-top10/equity.png)

**Robustness instead of tuning.** The same rules at lookback {6, 9, 12} × top {5, 10, 20}:
all 9 settings beat the equal-weight universe, with CAGR 18.0% to 27.7% (median 22.6%) and
Sharpe 0.99 to 1.47. The frozen setting (12-1, top 10) was fixed in the plan from day one and
was not picked from this grid. It happens to sit in the upper part of it. Table:
[robustness grid summary](reports/evaluation/2026-12-09_155604_robustness-grid/summary.md).

**Cost sensitivity.** With every fee and the slippage doubled, CAGR falls from 25.7% to 23.7%
and Sharpe from 1.37 to 1.28. The strategy still beats equal weight by 6.6 points.
Costs take about 1.5% a year at normal rates, because turnover is high (the portfolio
replaces more than a quarter of itself each month).
[Cost sensitivity summary](reports/evaluation/2026-12-09_170222_cost-sensitivity/summary.md).

### 2. Out-of-sample, 2019 to Nov 2026, run once (v1)

The rules were frozen in [`evaluation/frozen_rules.json`](evaluation/frozen_rules.json)
(fingerprints of the rules, code and data) before any 2019+ price was read. The run happened
once, as logged in [`evaluation/oos_log.json`](evaluation/oos_log.json).

| | CAGR | Volatility | Sharpe | Max drawdown | Turnover / yr | Costs / yr |
|---|---|---|---|---|---|---|
| Momentum 12-1, top 10 | 33.5% | 25.0% | 1.31 | -40.2% | 350% | 1.5% |
| Equal-weight universe | 26.0% | 17.7% | 1.43 | -36.6% | 32% | 0.3% |
| Nifty 100 (price index) | 11.8% | 17.2% | 0.75 | -38.1% | - | - |

**2020 crash and rebound.** Long-only momentum can crash when last year's losers rebound
sharply. That did not happen here. From the peak on 17 Jan 2020 to the trough on 23 Mar,
momentum fell 37.9%, against 36.5% for equal weight and 38.1% for the index. In the 3 months
after the trough it gained 50.7%, against 40.7% for equal weight. Over calendar 2020 the
returns were 38.4%, 30.3% and 14.9%.
[2020 check](reports/evaluation/2026-12-09_164830_2020-check/summary.md).

At this point the strategy looked excellent. The next step showed why it should not be
believed.

### 3. Survivorship bias: today's list (v1) vs point-in-time membership (v2)

v1 picks only from the stocks in the Nifty 100 **today**. Those are partly in the index
*because* they went up, so v1 quietly knows the future. v2 rebuilds who was actually in the
index on each signal date, from a public reconstruction of NSE's index-change announcements
([data/constituents/pit/SOURCE.md](data/constituents/pit/SOURCE.md)). That data starts in 2015,
so the comparison covers 2015-2018 and 2019 to Nov 2026. The rules, costs, capital and dates
are the same in both. Only the universe differs.

| CAGR (Sharpe) | 2015-2018, v1 | 2015-2018, v2 | 2019-Nov 2026, v1 | 2019-Nov 2026, v2 |
|---|---|---|---|---|
| Momentum 12-1, top 10 | 21.2% (1.10) | **16.7% (0.91)** | 33.5% (1.31) | **8.1% (0.45)** |
| Equal-weight universe | 11.0% (0.78) | 5.4% (0.44) | 26.0% (1.43) | 14.9% (0.93) |
| Nifty 100 (price index) | 7.6% (0.61) | 7.6% (0.61) | 11.8% (0.75) | 11.8% (0.75) |

![Survivorship bias, out-of-sample](reports/survivorship/2026-12-09_172236_survivorship-out-of-sample/v1_vs_v2.png)

- Out-of-sample, the bias was **25.5 points of CAGR** for momentum and 11.2 points for equal
  weight. With point-in-time membership, momentum underperformed the index (8.1% vs 11.8%)
  and had a -43.2% drawdown.
- 404 of v1's 940 out-of-sample picks (43%) were stocks that were **not** in the Nifty 100 on
  the day they were picked. Momentum amplifies the bias because it concentrates in exactly the
  stocks that later rose into the index.
- v2 is not perfect. Some former members have no Yahoo data (HDFC, MINDTREE, PEL and
  TATAMTRDVR out-of-sample), so a little bias of unknown direction remains.
- There is no point-in-time list for 2010-2014, so the main 2010-2018 in-sample result has no v2
  counterpart. It should be read as inflated.

Reports: [in-sample](reports/survivorship/2026-12-09_172208_survivorship-in-sample/summary.md),
[out-of-sample](reports/survivorship/2026-12-09_172236_survivorship-out-of-sample/summary.md),
method in [docs/SURVIVORSHIP.md](docs/SURVIVORSHIP.md).

### What I conclude

- The engine does what it claims. The tests above pin it to independent pandas
  calculations, and it cannot see the future.
- On a survivorship-free universe, simple monthly 12-1 momentum on the Nifty 100 did **not**
  beat the index after costs from 2019 to November 2026. The large v1 numbers were mostly
  produced by the universe and not by the strategy.
- Measuring a bias is more useful than a backtest that ignores it. Without Phase 9, this
  repository would be advertising a 33% CAGR strategy.

## Design decisions

Each decision has a one-line reason. More detail is in the `docs/` file for each phase.

**Engine**

| Decision | Why |
|---|---|
| Event-driven, one bar at a time, not vectorised | It makes look-ahead structurally hard, it allows realistic fills and costs, and the same design could point at live data. |
| One FIFO queue and one main loop; components return events and never touch the queue | The order of operations is visible in one file, and each component can be tested alone. |
| Single-threaded `deque`, not `queue.Queue` | Results are deterministic, and thread locks would add nothing. |
| Events as frozen dataclasses | They are immutable records with type hints, so a handler cannot change an event another handler will read. |
| `get_latest_bars` returns a copy of the past only | A strategy cannot reach a future bar even by accident. |
| Fills at the next bar's open, never at the signal's close | The decision uses the close, so trading at that same close would be impossible in reality. |
| Strategy emits target weights (`{symbol: weight}`), the Portfolio makes the orders | The strategy says *what* to hold, and the sizing, rounding and cash rules live in one place. |
| Sells before buys; buys scaled down to the cash available | No leverage and no negative cash, as with a real cash account. |
| Buys sized in rupees, sells in shares | The fill price is unknown when the order is decided, and you can never sell a share you don't own. |
| Whole shares; leftover cash stays in cash | NSE trades whole shares only. |
| A stock whose data stops is sold at its last close, and the cash waits for the next rebalance | It is the closest honest approximation of a delisting or merger exit, as decided up front. |
| pandas outside the loop only | The loop stays simple and close to live; pandas does what it is good at (loading, metrics). |

**Data**

| Decision | Why |
|---|---|
| yfinance adjusted prices (`auto_adjust=True`) | Splits and bonuses would otherwise look like crashes, and returns include dividends. |
| Download once to Parquet and never inside a backtest | Yahoo revises adjusted history, so a frozen snapshot makes runs reproducible. |
| Yahoo's automatic "repair" off; suspicious moves flagged, not deleted | Problems show up in my own report (`reports/data_quality.csv`), and real 40% moves are kept. |
| Trading calendar built from the data | It handles NSE holidays and special sessions without keeping a holiday list. |
| 2009 used as warm-up only; trading from Jan 2010 | The 12-month lookback needs a year of history, and an eligibility plot showed 74+ eligible stocks by 2010. |

**Strategy and evaluation**

| Decision | Why |
|---|---|
| 12-1 momentum, top 10, equal weight, monthly | It is the textbook definition, fixed in the plan before any result was seen. |
| Skip the most recent month | It avoids the short-term reversal effect. |
| Month-ends from the trading calendar | Holidays are handled automatically, and the strategy only knows dates in advance, which NSE publishes. |
| Long-only | Overnight shorting of Indian cash equities is not practical for an individual. |
| No absolute-momentum or cash filter | The spec is pure relative momentum, and adding filters after seeing results would be tuning. |
| In-sample 2010-2018, out-of-sample 2019 to Nov 2026, run once | Without a held-out period, any backtest is overfit by the person writing it. |
| A freeze file with SHA-256 of rules, code and data, plus a logged one-time guard | It proves the out-of-sample run used the frozen rules, and stops quiet reruns. |
| Robustness grid, not optimisation | The question is whether the conclusion depends on one setting, not which setting is best. |
| Costs doubled as a sensitivity test | The cost rates are approximations, so it shows how much the result depends on them. |
| Equal-weight universe as the main benchmark | Same stocks and engine, so the difference is stock selection alone. |
| Point-in-time universe (v2) and a reported v1-v2 gap | Survivorship bias is the largest known flaw of v1, so I measured it instead of only mentioning it. |
| Sharpe at 0% risk-free | Decided up front and stated in every output. It flatters Sharpe compared with Indian T-bill rates. |
| Every run saves its config, metrics, trades, commit and data hashes | Any number in this README can be traced to a folder in `runs/` or `reports/`. |

## Known limitations

- **Survivorship bias in v1.** The main in-sample result uses today's Nifty 100 list and is
  inflated. v2 corrects it from 2015 only, and still misses a few former members that Yahoo
  has no data for.
- **2008 is not covered.** The backtest starts in 2010, so the global financial crisis is not
  in the main results.
- **Simplified costs.** Today's charge schedule is applied to the whole history (stamp duty
  and exchange fees were different before), the rates are unverified placeholders, there is no
  income tax on gains, and slippage is a fixed 10 bps with no market impact or order book.
- **Daily bars, market orders, long-only.** There are no intraday fills, limit orders or shorts.
- **Free data.** yfinance has gaps, occasional bad ticks, and adjusted prices that are not
  prices anyone actually traded at, which makes whole-share rounding slightly off in early
  years. Demergers may be adjusted imperfectly.
- **The index benchmark has no dividends,** which understates it by about 1-1.5% a year.
- **The point-in-time membership is a third-party reconstruction** from NSE press releases,
  not an official file. I checked three announcements by hand.
- **Order of the evaluation steps.** The robustness grid was run before the rules were frozen
  and the out-of-sample run. The doubled-cost test was run (in-sample only) after the
  out-of-sample run, and none of them changed the rules, which were fixed in the plan.
- **The strategy knows the trading calendar in advance** (needed to spot the last trading day
  of a month), so an unscheduled market closure would be "known"
  early. This is a small but real stretch.

## How to run it

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv installs it). The data download
needs internet access to Yahoo Finance and niftyindices.com.

```bash
git clone https://github.com/gayathrisathish/backtester.git
cd backtester
uv sync                                         # creates .venv and installs everything

uv run pytest                                   # the tests (real-data tests skip until step 1)

# 1. Data, once (all settings in config/data.yaml)
uv run python scripts/download_data.py          # constituents, prices, index -> data/raw/
uv run python scripts/clean_data.py             # cleaning, calendar, quality report -> data/clean/
uv run python scripts/plot_eligibility.py       # eligible-stock count -> reports/

# 2. Backtests (all settings in config/backtest.yaml), each saved to runs/<time>_<name>/
uv run python scripts/run_buy_and_hold.py       # engine demo on one stock
uv run python scripts/run_momentum.py           # the strategy, in-sample 2010-2018
uv run python scripts/run_robustness_grid.py    # 9 settings, in-sample
uv run python scripts/run_cost_sensitivity.py   # costs x1 and x2, in-sample

# 3. Look at the results (runs/ and reports/ are in git, so this works without the data)
uv run streamlit run dashboard/app.py           # opens http://localhost:8501
```

The out-of-sample steps (`freeze_rules.py`, `run_out_of_sample.py`, `analyze_2020.py`) and the
survivorship steps (`download_v2_data.py`, `clean_v2_data.py`, `run_survivorship.py`) are
described in [docs/EVALUATION.md](docs/EVALUATION.md) and
[docs/SURVIVORSHIP.md](docs/SURVIVORSHIP.md). The out-of-sample run has already been made
once, and the script refuses to run it again without `--force-rerun --reason '...'`, which is
logged.

Lint and format: `uv run ruff check . && uv run ruff format .`

## Repository layout

```
config/          backtest.yaml (every parameter), data.yaml (tickers, paths, cleaning thresholds)
src/backtester/  the engine, strategies, metrics, reporting and evaluation tooling
  prep/          download, cleaning, trading calendar, eligibility
scripts/         command-line entry points (one per step above)
dashboard/       Streamlit app: app.py (navigation), common.py (look), views/ (one file per page)
tests/           pytest suite; correctness tests are test_correctness_*.py
data/            Parquet files (not in git) and constituent lists
runs/            one folder per backtest run: config, metrics, equity, trades, plots
reports/         data quality, eligibility, robustness grid, cost sensitivity, 2020, survivorship
evaluation/      frozen rules and the one-time out-of-sample logs
docs/            one document per phase: DATA, COSTS, STRATEGY, REPORTING, DASHBOARD,
                 EVALUATION, SURVIVORSHIP, and the WRITEUP
```
