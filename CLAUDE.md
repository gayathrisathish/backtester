# CLAUDE.md

## Project
Event-driven backtesting engine with a cross-sectional momentum strategy on Nifty 100 stocks.
Full spec: docs/PROJECT.md. Build order and progress: TODO.md. Read both before starting work.

## Environment
- macOS, Apple M4, native arm64 Python 3.12 via `uv`
- Run tests: `uv run pytest`
- Lint/format: `uv run ruff check . && uv run ruff format .`

## Code conventions
- src layout: src/backtester/{events,data,strategy,portfolio,execution,metrics}.py
- Type hints everywhere; dataclasses for events; docstrings on public classes/functions
- pandas only for loading/preparing data and computing metrics, NOT inside the event loop
- All parameters (dates, costs, lookback, top N, capital) live in config/*.yaml, never hardcoded

## Decisions already made
- Initial capital: ₹10,00,000
- Prices: yfinance adjusted OHLC (auto_adjust=True), stored in data/*.parquet; never download inside a backtest
- Fills: next bar's open, plus slippage and costs
- Risk-free rate for Sharpe: 0% (state this in output)
- If a held stock stops having data: exit at last available price, hold cash until next rebalance
- Cost rates in config are PLACEHOLDERS until I verify them — do not present them as accurate

## Working rules
- Work one TODO.md phase at a time. Stop at the end of each phase so I can review before moving on.
- Write or update tests in the same step as the code they cover. Phase 3 tests must pass before Phase 4+.
- Never look at or run backtests on the out-of-sample period (2019 onward) unless I explicitly say so.
- Never tune strategy parameters to improve results.
- If a decision isn't covered by docs/PROJECT.md or this file, ask me instead of guessing.
- Explain non-obvious design choices briefly in comments or in your summary — I need to be able to
  explain every part of this code in interviews.
- Tick off items in TODO.md as they're completed.