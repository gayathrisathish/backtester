# Phase 9: survivorship bias (v1 vs v2)

## The problem in one paragraph

Every run so far picks from **today's** Nifty 100 list (v1). Run over 2010-2026, that list
already knows which companies will still be big in 2026. Stocks that were in the index back
then and later fell out, merged away or collapsed (since 2015: Yes Bank, Reliance
Communications, Zee Entertainment, HDFC Ltd, Mindtree and others) are missing. Stocks that were small then but are in today's list are
included years before they were index members. Both effects push v1's returns up. That is
survivorship bias. v2 removes most of it: on each signal date, only the stocks that were
actually in the Nifty 100 **on that day** can be picked.

## Where the membership history comes from

NSE does not publish a ready-made "who was in the index on date X" file. It publishes
press releases announcing each change ("X is excluded, Y is included, effective DATE").
Rebuilding membership means collecting every one of those and replaying them backwards
from today's list.

That work has been done, in the open, by
[marketcalls/india-index-pit-universe](https://github.com/marketcalls/india-index-pit-universe)
(MIT licence). Their method:
1. Parse every NSE Indices press release since June 2014, leaving out withdrawn announcements.
2. Undo the changes, newest first, starting from the official list of 30 Nov 2026.
3. Check the result against every archived official constituent file. For the Nifty 100 that is
   10 exact matches and no mismatches. Also check that Nifty 100 = Nifty 50 + Nifty Next 50
   on every change date.

The Nifty 100 files are copied into `data/constituents/pit/`. `SOURCE.md` there records the commit
and licence. I didn't take their validation on trust. I checked three press releases by hand
against the file, and the test `test_committed_file_matches_hand_checked_press_releases`
pins them down:

| Press release | Effective | Out | In | Matches the file |
|---|---|---|---|---|
| ind_prs21022018 | 2 Apr 2018 | GSKCONS, GLAXO, GLENMARK, TATAPOWER, TORNTPHARM | ABCAPITAL, GICRE, GRASIM, L&TFH, SBILIFE | yes |
| ind_prs28082018 | 28 Sep 2018 | CUMMINSIND, EMAMILTD, PFC, PNB, RECLTD | BANDHANBNK, BIOCON, HDFCLIFE, ICICIGI, NIACL | yes |
| ind_prs17022023_1 | 31 Mar 2023 | BANDHANBNK, BIOCON, GLAND, MPHASIS, PAYTM | ABB, AWL, CANBK, PAGEIND, VBL | yes |

**The history starts on 1 January 2015.** There is no point-in-time list for 2010-2014, so
the main 2010-2018 in-sample result has no v2 counterpart. The comparison covers two
windows (your decision, 2026-12-09):

| Window | v1 | v2 |
|---|---|---|
| In-sample, 2015-2018 (2014 = lookback history) | run fresh | run fresh |
| Out-of-sample, 2019-Nov 2026 (2018 = lookback history) | the saved one-time run, **not re-run** | run once, logged |

## Steps on your Mac (from `~/code/backtester`)

```
git checkout phase-9-survivorship && git pull      # or main, once the PR is merged
uv run pytest                                       # everything should pass

uv run python scripts/download_v2_data.py           # ~90 ex-members from Yahoo, a few minutes
uv run python scripts/clean_v2_data.py              # same checks as Phase 1 -> data/clean/prices_v2.parquet
uv run python scripts/run_survivorship.py --window in-sample
uv run python scripts/run_survivorship.py --window out-of-sample    # type RUN; once

git add evaluation/survivorship_oos_log.json reports/ runs/
git commit -m "Survivorship bias measurement (v1 vs v2)"
git push
```

Each `run_survivorship.py` call prints the gap table and writes
`reports/survivorship/<time>_survivorship-<window>/`:

| File | What it is |
|---|---|
| `summary.md` | The result in words: the gap, where it comes from, what v2 still misses |
| `gap.csv` | v1, v2 and v1 - v2 for momentum, equal weight and the Nifty 100, per metric |
| `v1_nonmember_picks.csv` | For each v1 rebalance, which picks were NOT index members that day (the bias at work) |
| `coverage_by_symbol.csv` | Every stock that was a member in the window: member days, days with a price, `full` / `partial` / `none` |
| `coverage_by_date.csv` | Per signal date: members, members with a price, who is missing, eligible counts in v1 and v2 |
| `v1_vs_v2.png` | Equity curves: v1 solid, v2 dashed, Nifty 100 once (it is the same in both) |
| `manifest.json` | Which runs, which window, git commit |

The v1 and v2 backtests themselves are normal run folders in `runs/`
(`surv-v1-...`, `surv-v2-...`), so the dashboard can show them. The out-of-sample v2 run is
hidden behind the "Show runs past the in-sample end" toggle, like the one-time run.

## How to read the result

- **bias = v1 - v2.** A positive CAGR gap means today's list overstated the return.
- **Equal-weight gap** = the bias of the universe alone, with no stock picking.
- **Momentum gap** = how much of it reached the strategy. It can be bigger than the
  equal-weight gap: momentum buys recent winners, and "stocks that are in today's list" is
  partly the same thing as "stocks that went up". It can also be smaller.
- **The Nifty 100 index is identical in v1 and v2.** An index is point-in-time by
  construction, so it never had this bias. That means every v1 "strategy beats the index"
  comparison was tilted in the strategy's favour. v2 is the fair comparison.

## What v2 still cannot fix (data coverage)

Yahoo Finance usually has no data for a company that no longer trades. Ex-members that merged
away or delisted are therefore missing from v2 as well, and can never be picked. In the
2015+ history these are likely HDFC (merged into HDFC Bank, 2023), Mindtree (into LTIMindtree, 2022),
Cairn India (into Vedanta, 2017), Aditya Birla Nuvo (into Grasim, 2017), GSK Consumer (into HUL,
2020), ING Vysya (into Kotak, 2015), IDFC (into IDFC First, 2024), Piramal Enterprises (2025),
Reliance Capital (stopped trading 2024) and the Tata Motors DVR (2024).
`download_v2_data.py` prints the actual list. The report shows how many member-days on signal dates had no price.

So v2 still has a little survivorship bias, and its direction is unclear: a merger usually
happens at a premium, while a delisting is often a collapse. Say this plainly next to the
number. Don't patch it with guessed prices. Renamed companies (Zomato to Eternal, Mcdowell
to United Spirits, L&T Finance) are not a problem: the file uses today's ticker, which is
what Yahoo lists the full history under.

## Design choices

| Choice | Why |
|---|---|
| Membership is checked **on the signal date** (the month-end close) | That is when the decision is made. NSE announces changes about 4 weeks ahead, so this was public knowledge on the day, not look-ahead. A change effective on date E counts from E. |
| Price history from **before** a stock joined is used for its momentum | Prices were public. Only membership is "as of the day". Otherwise a new member could not be ranked for 12 months. |
| A stock that **leaves mid-month** is held until the next month-end, then sold | The strategy only trades monthly. Selling on the exclusion date would be a new rule. |
| The equal-weight benchmark gets the **same** point-in-time universe | So momentum minus equal weight still measures stock selection only. |
| v2 prices go in a **separate file** (`prices_v2.parquet` = v1 prices + ex-members) | The v1 files, and their fingerprints in the freeze record, never change. The calendar is not rebuilt, so v1 and v2 trade on identical days. |
| Demerger **dummy** lines are dropped | NSE adds a spun-off part at zero price for a few days. It is index bookkeeping, not a stock anyone could buy. |
| Out-of-sample: v1 is the **saved** one-time run, not re-run | The one-time run stays one time. The script checks that the v1 price file is byte-for-byte the one that run used, and that the v2 file was built from it. |
| Out-of-sample v2 checks the **rules** fingerprint only, not the code fingerprint | Phase 9 had to add the universe option to the engine, so the code fingerprint changed. v1 does not use that option (a test shows "everyone is a member" reproduces v1 exactly). The rules (momentum, costs, capital, dates) must still match the freeze exactly. |
| The out-of-sample v2 run is **once**, logged in `evaluation/survivorship_oos_log.json` | Same idea as Phase 8: logged before any 2019+ price is read, and a second run needs `--force-rerun --reason`. If the run finishes but the report fails, `--rebuild-report <run id>` rebuilds it without running anything. |

Side effect to know about: `scripts/run_out_of_sample.py` would now refuse with "engine code
changed since the freeze". That is expected and fine, because the one-time run is already done.
The freeze record still proves the rules were fixed before any out-of-sample number existed.

## Code

`src/backtester/membership.py` (spells, `Membership.is_member`, plain Python for the event
loop), the `universe=` option in `CrossSectionalMomentum` and `EqualWeight`
(`strategy.py`), `equal_weight_benchmark` and `run_momentum_experiment`.
`src/backtester/survivorship.py` (gap and coverage tables, plot, summary).
Scripts: `download_v2_data.py`, `clean_v2_data.py`, `run_survivorship.py`. Settings:
`survivorship` in `config/backtest.yaml`, the v2 paths in `config/data.yaml`. Tests:
`tests/test_survivorship.py` (synthetic prices, plus the committed membership file).
