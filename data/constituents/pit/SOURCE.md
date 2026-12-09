# Point-in-time Nifty 100 membership (v2 universe)

These files are copied unchanged from an independent, public reconstruction of Nifty 100 membership:

- Repository: https://github.com/marketcalls/india-index-pit-universe
- Commit: `10bd1e25f93327b8b2d5f199ffcdc23bfe4c9b97` (build of 30 Nov 2026, fetched 2026-12-09)
- Licence: MIT (copy in `LICENSE` here, as the licence requires)

| File here | File there | What it is |
|---|---|---|
| `nifty100_intervals.csv` | `broad/intervals/NIFTY100.csv` | One row per membership spell: `current_symbol`, `symbol_at_entry`, `start` (included), `end` (excluded; empty = still a member), company |
| `nifty100_changes.csv` | `broad/changes/NIFTY100.csv` | Every dated add or remove, each with the NSE Indices press release it came from |

## How it was built (summary of their README)

1. Start from the official Nifty 100 list of 30 Nov 2026.
2. Undo every change announced in NSE Indices press releases since June 2014, newest first.
   Withdrawn announcements are left out, such as the February 2020 review that was cancelled after COVID.
3. Map every company to today's NSE ticker (for example `ZOMATO` becomes `ETERNAL` and
   `MCDOWELL-N` becomes `UNITDSPR`).
4. Compare the result with every archived official constituent file (Wayback Machine copies of niftyindices.com, from 2015 on).
   For the Nifty 100 there are 10 exact matches and no mismatches. Also check that Nifty 100 = Nifty 50 + Nifty Next 50 on every change date.

**Coverage starts on 1 January 2015.** For 2010-2014 there is no point-in-time list, so the
v1 vs v2 comparison runs over 2015 onward only (decided 2026-12-09).

It is not official exchange data. Spot checks against the cited press releases are in
`docs/SURVIVORSHIP.md`.

## How this repo uses it

`backtester.membership.Membership.from_csv` reads `nifty100_intervals.csv`. Two things are dropped:

- **Demerger dummy lines** (`symbol_at_entry` starting with `DUMMY`). When a company demerges, NSE briefly adds the spun-off part at zero price until it lists, then removes it.
  These lines are index bookkeeping, not stocks anyone could buy.
- Nothing else. The Tata Motors DVR line (`TATAMTRDVR`, an extra security, 2016-2024) is kept.
  It is a real, tradable share.

Symbols are today's tickers (`current_symbol`), which is also what Yahoo Finance uses for
renamed companies. A company that merged away or delisted keeps its last ticker (for example `HDFC`).
Yahoo often has no data for those, which `docs/SURVIVORSHIP.md` reports as coverage.
