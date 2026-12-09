"""Transaction costs for Indian equity DELIVERY trades (buy today, hold overnight or longer).

Every rate comes from config/backtest.yaml, never from this file. The rates there are
PLACEHOLDERS (an approximation of one broker's published schedule on one date; see
docs/COSTS.md) and today's rates are applied to the whole 2010-2018 backtest, even though some
of them were different back then.

What a delivery trade pays, per order:

    brokerage      broker's fee: a percentage of the trade value, capped at a flat amount
    STT            Securities Transaction Tax: on buys AND sells for delivery
    exchange fee   NSE transaction charge: a percentage of the trade value
    SEBI fee       regulator's turnover fee: ₹10 per crore
    stamp duty     on buys only
    GST            18% on (brokerage + exchange fee + SEBI fee), not on the taxes
    DP charge      depository fee, a flat amount per stock sold (charged on sells only)

Slippage is NOT here: it changes the fill price, not the fee (see execution.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from backtester.events import Side


@dataclass(frozen=True)
class CostBreakdown:
    """The fee for one trade, split by component, in rupees. ``total`` is what is charged."""

    brokerage: float = 0.0
    stt: float = 0.0
    exchange: float = 0.0
    sebi: float = 0.0
    stamp_duty: float = 0.0
    gst: float = 0.0
    dp_charge: float = 0.0

    @property
    def total(self) -> float:
        """Sum of every charge on the fill, in rupees."""
        return (
            self.brokerage
            + self.stt
            + self.exchange
            + self.sebi
            + self.stamp_duty
            + self.gst
            + self.dp_charge
        )


@dataclass(frozen=True)
class CostModel:
    """Fee schedule for one order. Rates are fractions: 0.001 means 0.1%.

    The default (all zeros) is "free trading", which the Phase 3 tests use to compare the
    engine against plain pandas arithmetic.
    """

    brokerage_rate: float = 0.0
    brokerage_max: float = 0.0  # cap per order in rupees; 0 means no brokerage at all
    stt_rate: float = 0.0  # charged on buys and sells (delivery)
    exchange_rate: float = 0.0
    sebi_rate: float = 0.0
    stamp_duty_rate: float = 0.0  # charged on buys only
    gst_rate: float = 0.0  # on brokerage + exchange + SEBI fees
    dp_charge_per_sell: float = 0.0  # flat, per stock sold (GST already included)

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 0:
                raise ValueError(f"{name} cannot be negative, got {value}")

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> CostModel:
        """Build from the ``execution.costs`` section of config/backtest.yaml.

        Unknown or missing keys raise, so a typo in the config cannot silently mean 0.
        """
        fields = set(cls.__dataclass_fields__)
        if set(cfg) != fields:
            raise ValueError(
                f"cost config keys must be exactly {sorted(fields)}; "
                f"missing {sorted(fields - set(cfg))}, unknown {sorted(set(cfg) - fields)}"
            )
        return cls(**{k: float(v) for k, v in cfg.items()})

    def breakdown(self, side: Side, value: float) -> CostBreakdown:
        """Fees for one order of ``value`` rupees (shares x fill price)."""
        if value <= 0:
            return CostBreakdown()
        brokerage = min(self.brokerage_rate * value, self.brokerage_max)
        exchange = self.exchange_rate * value
        sebi = self.sebi_rate * value
        return CostBreakdown(
            brokerage=brokerage,
            stt=self.stt_rate * value,
            exchange=exchange,
            sebi=sebi,
            stamp_duty=self.stamp_duty_rate * value if side is Side.BUY else 0.0,
            gst=self.gst_rate * (brokerage + exchange + sebi),
            dp_charge=self.dp_charge_per_sell if side is Side.SELL else 0.0,
        )

    def cost(self, side: Side, value: float) -> float:
        """Total fee in rupees for one order of ``value`` rupees."""
        return self.breakdown(side, value).total

    def max_buy_value(self, budget: float) -> float:
        """The largest trade value v (rupees of shares) with v + buy fees(v) <= ``budget``.

        Buy fees are a straight percentage of value, except brokerage, which is capped. So
        there are two cases, each a one-line equation:
          below the cap:  v * (1 + all rates)                         = budget
          at the cap:     v * (1 + rates without brokerage) + capped  = budget
        """
        if budget <= 0:
            return 0.0
        g = self.gst_rate
        other = (
            self.stt_rate + self.stamp_duty_rate + (self.exchange_rate + self.sebi_rate) * (1 + g)
        )
        value = budget / (1 + other + self.brokerage_rate * (1 + g))
        if self.brokerage_rate * value > self.brokerage_max:
            value = (budget - self.brokerage_max * (1 + g)) / (1 + other)
        return max(value, 0.0)

    def max_buy_shares(self, budget: float, price: float) -> int:
        """The most whole shares whose price PLUS fees fits in ``budget`` rupees.

        This is how a rupee-sized buy becomes a whole-share order without cash going negative.
        The final checks guard against floating-point rounding at the boundary.
        """
        if budget <= 0 or price <= 0:
            return 0
        shares = math.floor(self.max_buy_value(budget) / price)

        def fits(n: int) -> bool:
            return n * price + self.cost(Side.BUY, n * price) <= budget

        while shares > 0 and not fits(shares):
            shares -= 1
        while fits(shares + 1):
            shares += 1
        return shares
