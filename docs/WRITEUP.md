# My momentum strategy made 33% a year. Then I fixed the universe.

*Building an event-driven backtester for Indian equities, and what an honest evaluation found.*

I built a backtesting engine in Python and tested a simple strategy on Nifty 100 stocks with it.
Out-of-sample, from 2019 to November 2026, the strategy turned ₹10 lakh into about ₹99 lakh,
or 33.5% a year against 11.8% for the index. Then I rebuilt the stock universe the way it
actually looked at each point in time, and the same strategy, with the same frozen rules, made
**8.1% a year. That is less than the index.**

This post is about how I got both numbers and why I trust the second one.

## Why build an engine at all?

Most backtests people share are a few lines of pandas: compute a signal, shift it by a day,
multiply by returns. That is fast, but it is easy to leak the future by accident. One wrong
`shift`, a rolling window that includes today, or a stock list chosen with hindsight is enough.

I wanted a system that makes those mistakes hard, so I wrote an **event-driven** engine. It
replays the market one trading day at a time, and four components talk only through events:

```
DataHandler --MarketEvent--> Strategy --SignalEvent--> Portfolio --OrderEvent--> Broker --FillEvent--> Portfolio
```

- The **DataHandler** releases one day of bars at a time. The strategy can only ask for bars
  up to "today".
- The **Strategy** decides on the day's close and emits target weights, such as "10% each in
  these ten stocks".
- The **Portfolio** turns those weights into orders, sells first and then buys, with whole
  shares and no leverage.
- The **Broker** fills at the **next day's open**, with 10 bps of slippage and Indian
  delivery charges: brokerage, STT, exchange and SEBI fees, stamp duty, GST and the DP charge.

This structure makes look-ahead difficult. The strategy simply does not have tomorrow's data.

## Proving the engine is correct

Before running any strategy I wrote tests whose job is to catch a broken engine:

- **Buy-and-hold vs pandas.** One stock bought and held through the whole engine must end at
  the same value as a one-line pandas calculation, for every stock in the universe, with and
  without costs.
- **Look-ahead.** I scramble every price after a cut-off date and check that nothing the
  strategy did before that date changes. A deliberately cheating strategy fails this test,
  which shows that the test can fail.
- **Accounting.** Cash and positions rebuild exactly from the trade log every day. With flat
  prices, equity stays flat, or falls by exactly the fees when costs are on.

I also broke the code on purpose (leaking one future bar, reversing the ranking, dropping the
skip month) and checked that the tests caught each break.

## The strategy

The strategy is textbook **12-1 cross-sectional momentum**. Every month-end, rank stocks by
their return from 12 months ago to 1 month ago, buy the top 10 at equal weight, and trade at the
next morning's open. It is long-only and monthly. I fixed every parameter in the plan before
writing any code. The point was to exercise the engine, not to find a clever signal.

The evaluation followed one rule: **look at 2010-2018 as much as I like, then freeze the rules
and run 2019 to November 2026 exactly once.** The freeze is a file holding SHA-256
fingerprints of the rules, code and data, and the out-of-sample script logs its single run and
refuses a second one.

## The first results looked great

In-sample (2010-2018), the strategy made **25.7% a year** (Sharpe 1.37), against 17.7% for
an equal-weight portfolio of the same stocks and 8.9% for the Nifty 100 price index.

I checked whether that depended on my settings. All nine combinations of lookback {6, 9, 12}
and portfolio size {5, 10, 20} beat equal weight, with CAGR from 18% to 28%. Doubling every
cost cut the CAGR by 2 points, from 25.7% to 23.7%. Costs were about 1.5% a year, because
momentum trades a lot (about 340% turnover a year).

Then the one out-of-sample run gave **33.5% a year** (Sharpe 1.31), against 26.0% for equal
weight and 11.8% for the index. It even handled the 2020 crash. It fell about as much as the
market (-38% from peak to trough) and rebounded faster, at +51% in the three months after the
trough against +41% for equal weight. The momentum crash I was looking for, where last year's
losers rip upward and a momentum portfolio gets left behind, did not happen here.

By most backtesting standards this was a success, and that is why I was suspicious.

## The problem: today's list knows the future

My universe was **today's** Nifty 100. A stock is in today's index partly *because* its price
went up. Picking from that list in 2019 means picking from companies that I already know
went on to be large. The companies that fell out of the index, merged away or collapsed are
not on the list at all. This is **survivorship bias**, and every backtest that starts from a
current index list has it.

To measure it, I rebuilt point-in-time membership: which stocks were actually in the Nifty 100
on each date. I used a public reconstruction of NSE's index-change announcements, which starts
in 2015, and I checked three of the announcements by hand. I then reran the **same frozen rules**
with only one change: on each signal date, the strategy could pick only that day's index
members. I ran the out-of-sample version once and logged it, like the original.

| CAGR, after costs | Today's list (v1) | Point-in-time (v2) | Bias |
|---|---|---|---|
| Momentum, 2015-2018 | 21.2% | 16.7% | 4.5 pts |
| Momentum, 2019-Nov 2026 | 33.5% | **8.1%** | **25.5 pts** |
| Equal weight, 2019-Nov 2026 | 26.0% | 14.9% | 11.2 pts |
| Nifty 100 index, 2019-Nov 2026 | 11.8% | 11.8% | none |

Out-of-sample, **43% of the stocks the v1 strategy bought were not in the index on the day it
bought them.** They were only candidates because I already knew they would join later.
Momentum makes the bias worse, not better: it is designed to find stocks that have been going
up, and stocks that have been going up are exactly the ones about to be promoted into the
index.

With the bias removed, momentum returned 8.1% a year with a 43% drawdown, against 11.8% for
just holding the index.

The v2 result is not perfect either. Yahoo has no data for some former members (HDFC before its
merger, Mindtree, Piramal and Tata Motors' DVR shares), so a little bias remains, and I
cannot say in which direction. The point-in-time data also does not reach back to 2010, so the
main 2010-2018 result has no corrected version and should be read as inflated.

## What I take from it

1. **The engine is the deliverable.** It is tested against independent calculations, it
   cannot see the future, and it reproduces every run from a saved config, commit and data
   hash.
2. **Simple momentum on the Nifty 100 did not beat the index from 2019 to 2026** once the
   universe was honest. That is a modest, unexciting result, and I believe it more than the
   33%.
3. **Measure the bias, don't just mention it.** "Survivorship bias acknowledged" is a common
   footnote. Here it was worth 25 points of CAGR a year. Without that one extra step, I would
   be presenting a strategy that only worked because the stock list came from the future.

## Limitations

The cost rates are placeholders based on one broker's published charges, applied to the whole
history. Slippage is a fixed 10 bps with no market impact. The data is free yfinance data, the
bars are daily, the orders are market orders only, and the strategy is long-only. The Nifty 100
benchmark is a price index without dividends. 2008 is not covered. The full list is in the
[README](../README.md#known-limitations).

*Code, tests, saved runs and every number above:
[github.com/gayathrisathish/backtester](https://github.com/gayathrisathish/backtester).*
