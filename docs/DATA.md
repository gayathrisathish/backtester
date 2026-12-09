# Data (Phase 1)

How the price data is obtained, stored and checked, and why.

## Running it

From the repo root on your Mac:

```bash
uv run python scripts/download_data.py    # once: constituents + prices + index -> data/raw/
uv run python scripts/clean_data.py       # checks, calendar, report -> data/clean/, reports/
uv run python scripts/plot_eligibility.py # eligible-stock count 2009-2018 -> reports/
```

All settings (dates, tickers, paths, thresholds) are in `config/data.yaml`.

## Files

| File | What it is | In git? |
|---|---|---|
| `data/constituents/nifty100_current.csv` | Official current Nifty 100 list from niftyindices.com, saved unchanged | Should be (defines the v1 universe); not committed yet |
| `data/raw/prices.parquet` | Stock bars exactly as downloaded, long format: date, symbol, open, high, low, close, volume | No |
| `data/raw/index_nifty100.parquet` | Nifty 100 index bars (`^CNX100`) | No |
| `data/raw/download_meta.json` | When the snapshot was taken, library versions, tickers that failed | No |
| `data/clean/*.parquet` | Cleaned prices, cleaned index, trading calendar | No |
| `reports/data_quality.csv` | Every row dropped or flagged, and why | Yes |
| `reports/eligible_stocks.{png,csv}` | Eligible-stock count per month-end, 2009-2018 | Yes |
| `data/constituents/pit/` | Phase 9: point-in-time Nifty 100 membership from 2015 (source and licence in its SOURCE.md) | Yes |
| `data/raw/prices_v2_extra.parquet`, `data/clean/prices_v2.parquet` | Phase 9: prices of past members not in today's list; v1 prices + those (docs/SURVIVORSHIP.md) | No |
| `reports/data_quality_v2.csv` | Phase 9: cleaning report for the extra stocks | Yes |

Long format (one row per date and stock) is used because it fits in one file, is easy to filter,
and grows naturally as stocks list or delist.

## Decisions

**Adjusted prices, not raw.** We download with `auto_adjust=True`, so open/high/low/close are
adjusted for splits, bonus issues and dividends. Without this, a 1:1 bonus issue looks like a 50%
crash and would wreck the momentum signal. Including dividends means returns are close to total
return, which is what an investor actually earns. The cost: past adjusted prices are not prices
anyone really traded at, so whole-share rounding and per-share costs in early years are slightly
off. That is a small, stated limitation. (Decided in CLAUDE.md; recorded here with the reason.)

**Yahoo's automatic "repair" is off.** yfinance can silently patch suspected bad data. We keep it
off so problems show up in our own report, where we can see and explain them.

**Download once, freeze the snapshot.** Yahoo revises adjusted history every time a stock pays a
dividend, so downloading again later gives slightly different numbers. The raw files are only
overwritten with `--force`, and `load_prices` (what backtests use) never downloads; it fails with
the command to run instead.

**Trading calendar built from the data.** A date is a trading day if at least half of the stocks
listed at that time have a bar on it. This handles NSE holidays (which change every year) and
special weekend sessions (Diwali Muhurat trading, the Saturday Budget session of 1 Feb 2025)
without maintaining a holiday list. The calendar is cross-checked against the index's own dates.

**Cleaning policy.**

| Check | Action | Why |
|---|---|---|
| Missing close, or any OHLC price zero or negative | Drop row | Not a usable price; better treated as missing than guessed |
| Row on a non-trading day | Drop row | Stray vendor row |
| Close-to-close move above 40% | Flag only | Real moves this large happen (e.g. Yes Bank, March 2020); deleting them would bias results |
| One-day spike above 25% that reverses next day | Flag only | Classic bad-tick pattern, but needs a human look |
| High/low outside open/close | Flag only | Usually rounding from adjustment |
| Zero volume | Flag only | Often a stale row |
| Missing trading day inside a stock's life | Report only, never filled | How to treat gaps is an engine/strategy rule (eligibility filter; exit at last price) |

Flagged rows should be reviewed by hand in `reports/data_quality.csv`. Thresholds are in
`config/data.yaml`; they are review triggers, not tuned parameters.

**Eligibility for the plot.** A stock counts on a month-end if it trades that day, has at least 12
months of history, and is missing at most `max_missing_days` trading days in those 12 months. The
plot stops at 2018-12-31 so the out-of-sample years stay unseen.

## Known issues to watch for

- Survivorship bias: the universe is today's list (v1). Stocks that left the index are missing.
  Phase 9 measures it with point-in-time membership (docs/SURVIVORSHIP.md).
- Recent listings (for example LIC, Eternal/Zomato, Jio Financial, Swiggy, Hyundai India) have no
  early history, so they only become eligible 12 months after listing.
- Demergers (such as Jio Financial from Reliance in 2023) may be handled imperfectly in Yahoo's
  adjusted data. Check flagged jumps around such dates.
- Symbols that changed name may be missing early history on Yahoo. Check `failed_tickers` in
  `download_meta.json` and short histories in the eligibility CSV.
