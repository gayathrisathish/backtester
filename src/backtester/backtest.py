"""The event queue and main loop that wire the four components together.

Each trading day:

1. The DataHandler releases the day's bars for every stock and emits a MarketEvent.
2. The ExecutionHandler fills orders from earlier days at today's OPEN (FillEvents), sells
   first, then buys limited to the cash the portfolio has plus those sell proceeds.
3. The Strategy looks at bars up to today's CLOSE and may emit a SignalEvent (a target
   portfolio).
4. Events are processed first-in, first-out: fills are booked before signals are sized, so
   the Portfolio sizes new orders from up-to-date positions. Orders wait in the
   ExecutionHandler until a later bar.
5. The Portfolio orders out any holding whose data has stopped (filled next day at that
   stock's last close).
6. Once the queue is empty, the Portfolio records end-of-day equity at today's close.

Components never touch the queue themselves; they return events and the loop queues them.
That keeps each one testable on its own and makes the order of operations visible in one
place (this file).
"""

from __future__ import annotations

from collections import deque

from backtester.data import DataHandler
from backtester.events import Event, FillEvent, MarketEvent, OrderEvent, SignalEvent
from backtester.execution import ExecutionHandler
from backtester.portfolio import Portfolio
from backtester.strategy import Strategy


class Backtest:
    """Runs one backtest from the first to the last day the DataHandler provides."""

    def __init__(
        self,
        data: DataHandler,
        strategy: Strategy,
        portfolio: Portfolio,
        execution: ExecutionHandler,
    ) -> None:
        self.data = data
        self.strategy = strategy
        self.portfolio = portfolio
        self.execution = execution
        # A deque is a plain FIFO queue. queue.Queue would add thread locking we do not need:
        # the loop is single-threaded by design, so the order of events is deterministic.
        self._queue: deque[Event] = deque()

    def run(self) -> Portfolio:
        """Replay every trading day and return the portfolio with its equity curve."""
        while (market := self.data.update_bars()) is not None:
            self._queue.append(market)
            self._drain()
            # After the day's own events, so these exits never race a sell that was already
            # waiting for the same stock (that one filled earlier today, at the same price).
            self._queue.extend(self.portfolio.exit_ended_positions(market.date))
            self._drain()
            self.portfolio.mark_to_market(market.date)
        return self.portfolio

    def _drain(self) -> None:
        while self._queue:
            self._dispatch(self._queue.popleft())

    def _dispatch(self, event: Event) -> None:
        match event:
            case MarketEvent():
                # Fills first (today's open happens before today's close), then signals.
                # The broker gets the cash balance as buying power, as a real broker would.
                self._queue.extend(self.execution.on_market(event, self.portfolio.cash))
                self._queue.extend(self.strategy.on_market(event, self.data))
            case FillEvent():
                self.portfolio.on_fill(event)
            case SignalEvent():
                self._queue.extend(self.portfolio.on_signal(event))
            case OrderEvent():
                self.execution.on_order(event)
            case _:
                raise TypeError(f"unknown event {event!r}")
