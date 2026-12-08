# Costs, slippage and whole shares (Phase 4)

How the simulated broker turns an order into a fill, and what it charges. All numbers live in
the `execution` section of `config/backtest.yaml`; the code in `src/backtester/costs.py` and
`src/backtester/execution.py` only applies them.

> **The rates are PLACEHOLDERS.** They approximate one broker's published schedule on one date
> and have not been independently verified. Do not quote them as exact.

## Fees on a delivery trade

| Component | Rate used | Buy | Sell | Source |
|---|---|---|---|---|
| Brokerage | 0.1% of value, capped at ₹20 per order | ✓ | ✓ | Typical discount-broker delivery pricing; chosen as slightly conservative (Zerodha charges ₹0 for delivery) |
| STT (Securities Transaction Tax) | 0.1% | ✓ | ✓ | Zerodha charges page |
| NSE transaction charge | 0.00307% | ✓ | ✓ | Zerodha charges page |
| SEBI turnover fee | ₹10 per crore (0.0001%) | ✓ | ✓ | Zerodha charges page |
| Stamp duty | 0.015% | ✓ | | Zerodha charges page |
| GST | 18% of (brokerage + NSE charge + SEBI fee) | ✓ | ✓ | Zerodha charges page |
| DP (depository) charge | ₹15.34 flat per stock sold, GST included | | ✓ | Zerodha charges page (₹3.50 CDSL + ₹9.50 broker + GST) |

Source: [zerodha.com/charges](https://zerodha.com/charges), equity delivery column, read on
8 Dec 2026. GST is not charged on STT or stamp duty, which are themselves taxes.

Worked example, a ₹1,00,000 buy: brokerage ₹20 (0.1% would be ₹100, capped) + STT ₹100 +
NSE ₹3.07 + SEBI ₹0.10 + stamp duty ₹15 + GST ₹4.17 = **₹142.34**, about 0.14%. A ₹1,00,000
sell is ₹142.68 (no stamp duty, plus the ₹15.34 DP charge). A full round trip costs about
0.29% before slippage. `tests/test_costs.py` checks these numbers.

## Slippage

Every fill is `slippage_bps` basis points worse than the day's open (1 bp = 0.01%): buys pay
`open × (1 + bps/10,000)`, sells receive `open × (1 − bps/10,000)`. The default is 10 bps.
It stands in for the bid-ask spread and the price moving while a market order executes. Nifty
100 stocks are liquid, so a small fixed number is reasonable for ~₹1 lakh orders; it is a
placeholder, and Phase 8 reruns the backtest with costs doubled to show how much it matters.

## Whole shares

NSE trades whole shares only (`whole_shares: true`).

- **Buys** are sized in rupees by the Portfolio, because the fill price (tomorrow's open) is
  unknown when the order is decided. The broker buys the largest whole number of shares whose
  price **plus fees** fits in that rupee amount, so cash can never go negative. The few
  hundred rupees left over stay in cash.
- **Sells** are sized in shares and rounded down, so we never sell a share we do not own.
- An order too small for one share (say ₹500 for a ₹2,000 stock) does not trade; the broker
  keeps it in `unfilled_orders`.

## Simplifications (state these in the README)

- **Today's rates for the whole backtest.** Several charges were different in 2010–2018 (for
  example, stamp duty was set state by state until July 2020, and exchange charges have been
  revised several times). Using one current schedule is an approximation.
- No market impact: slippage does not grow with order size.
- DP charge is applied per sell order. Real brokers charge it once per stock per day, which is
  the same thing here because the engine sends at most one order per stock per day.
- No income tax on gains (STCG/LTCG): this is a pre-tax backtest.

## Switching it off

`ExecutionSettings()` with no arguments is the frictionless Phase 2 broker (no fees, no
slippage, fractional shares). The Phase 3 tests that compare against plain pandas run both
ways. To run the demo without costs: `uv run python scripts/run_buy_and_hold.py --frictionless`.
