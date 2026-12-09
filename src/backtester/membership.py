"""Point-in-time index membership: which stocks were in the Nifty 100 on a given day (Phase 9).

The v1 universe is TODAY's Nifty 100 list. Run that list over the past and the backtest
already knows which companies will still be large in 2026. It leaves out every stock that
was in the index then and later dropped out or merged away. That is survivorship bias, and
it flatters the results.

The v2 universe asks, on each signal date, "was this stock in the Nifty 100 on THIS day?".
The answer comes from membership spells (start included, end excluded) rebuilt from NSE's
index-change announcements; data/constituents/pit/SOURCE.md says where the file comes from.
A change with effective date E counts from the trading session of E. NSE announces changes
about four weeks before they take effect, so knowing membership on the signal date is
information a real investor had on that day. It is not look-ahead.

``Membership.is_member`` is plain Python (a dict lookup and a few date comparisons) because
the strategy calls it inside the event loop, where pandas is not used (CLAUDE.md).
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

# Demerger placeholders: NSE adds the spun-off part at zero price until it lists, then drops
# it. They are index bookkeeping, not stocks anyone could buy, so they are never members here.
DUMMY_PREFIX = "DUMMY"


class Universe(Protocol):
    """Anything that can say whether a symbol may be held on a date (used by strategies)."""

    def is_member(self, symbol: str, on: date) -> bool:
        """True if ``symbol`` belongs to the universe on ``on``."""
        ...


@dataclass(frozen=True)
class Spell:
    """One continuous stretch of index membership: ``start`` included, ``end`` excluded.

    ``end`` is None while the stock is still a member. A stock that left and re-joined has
    one spell per stretch.
    """

    symbol: str
    start: date
    end: date | None = None

    def __post_init__(self) -> None:
        if self.end is not None and self.end <= self.start:
            raise ValueError(f"{self.symbol}: spell end {self.end} is not after start {self.start}")

    def contains(self, on: date) -> bool:
        """True if the stock was an index member on ``on`` (start inclusive, end exclusive)."""
        return self.start <= on and (self.end is None or on < self.end)


class Membership:
    """Point-in-time membership of one index, built from spells.

    ``coverage_start`` is the first day the spells are known to be complete (1 January 2015
    for the Nifty 100 file). Asking about an earlier day raises an error instead of quietly
    answering "not a member": before that date the file simply does not know.
    """

    def __init__(self, spells: Iterable[Spell], coverage_start: date, name: str = "") -> None:
        self.name = name
        self.coverage_start = coverage_start
        self._spells: dict[str, list[Spell]] = {}
        for spell in spells:
            self._spells.setdefault(spell.symbol, []).append(spell)
        if not self._spells:
            raise ValueError("no membership spells given")
        for symbol, spells_ in self._spells.items():
            spells_.sort(key=lambda s: s.start)
            for a, b in zip(spells_, spells_[1:], strict=False):
                if a.end is None or a.end > b.start:
                    raise ValueError(
                        f"{symbol}: overlapping spells starting {a.start} and {b.start}"
                    )

    @classmethod
    def from_csv(cls, path: Path, name: str = "") -> Membership:
        """Read an intervals file (columns current_symbol, symbol_at_entry, start, end).

        Symbols are today's tickers (``current_symbol``), the same naming as the v1 list and
        Yahoo Finance. Demerger dummy lines are dropped (see ``DUMMY_PREFIX``). Coverage
        starts at the earliest spell start, which is where the reconstruction begins.
        """
        if not path.exists():
            raise FileNotFoundError(f"{path} not found (see data/constituents/pit/SOURCE.md)")
        spells: list[Spell] = []
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["symbol_at_entry"].strip().upper().startswith(DUMMY_PREFIX):
                    continue
                end = row["end"].strip()
                spells.append(
                    Spell(
                        symbol=row["current_symbol"].strip(),
                        start=date.fromisoformat(row["start"].strip()),
                        end=date.fromisoformat(end) if end else None,
                    )
                )
        coverage_start = min(s.start for s in spells)
        return cls(spells, coverage_start, name=name or path.stem)

    @property
    def symbols(self) -> tuple[str, ...]:
        """Every symbol that was ever a member (in the covered period), sorted."""
        return tuple(sorted(self._spells))

    def spells(self, symbol: str) -> list[Spell]:
        """All membership spells of ``symbol``, oldest first."""
        return list(self._spells.get(symbol, []))

    def _check(self, on: date) -> None:
        if on < self.coverage_start:
            raise ValueError(
                f"membership of {self.name or 'the index'} is only known from "
                f"{self.coverage_start}; asked about {on}"
            )

    def is_member(self, symbol: str, on: date) -> bool:
        """True if ``symbol`` was in the index on day ``on`` (changes count from their date)."""
        self._check(on)
        return any(s.contains(on) for s in self._spells.get(symbol, ()))

    def members(self, on: date) -> set[str]:
        """Every member on day ``on``."""
        self._check(on)
        return {sym for sym, spells in self._spells.items() if any(s.contains(on) for s in spells)}

    def symbols_between(self, start: date, end: date) -> list[str]:
        """Symbols that were members on at least one day in [start, end], sorted."""
        self._check(start)
        return sorted(
            sym
            for sym, spells in self._spells.items()
            if any(s.start <= end and (s.end is None or s.end > start) for s in spells)
        )
