"""Event-driven ingestion: a time-ordered event loop and an as-of evidence store.

The store only ever contains events already processed by the loop, so a decision at time t can
structurally never see news published on or after t (same-day news is processed *after* the tick).
"""

from __future__ import annotations

import heapq
import itertools
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from cora.data.news import anonymise


@dataclass(frozen=True)
class NewsEvent:
    ts: pd.Timestamp
    ticker: str
    headline: str


@dataclass(frozen=True)
class DecisionTick:
    ts: pd.Timestamp


_PRIORITY = {DecisionTick: 0, NewsEvent: 1}


class AsOfNewsStore:
    def __init__(self) -> None:
        self._by_ticker: dict[str, list[tuple[pd.Timestamp, str]]] = defaultdict(list)
        self.clock: pd.Timestamp | None = None

    def add(self, ev: NewsEvent) -> None:
        self._by_ticker[ev.ticker].append((ev.ts, anonymise(ev.headline, ev.ticker)))

    def asof(self, ticker: str, ts: pd.Timestamp, lookback_bdays: int) -> list[str]:
        if self.clock is not None and ts > self.clock:
            raise RuntimeError("as-of query is ahead of the event clock (look-ahead)")
        start = ts - pd.tseries.offsets.BDay(lookback_bdays)
        return [h for t, h in self._by_ticker.get(ticker, []) if start <= t < ts]


class EventLoop:
    def __init__(self) -> None:
        self._heap: list[tuple[pd.Timestamp, int, int, Any]] = []
        self._seq = itertools.count()
        self._handlers: dict[type, list[Callable[[Any], None]]] = defaultdict(list)

    def subscribe(self, etype: type, handler: Callable[[Any], None]) -> None:
        self._handlers[etype].append(handler)

    def push(self, ev: Any) -> None:
        heapq.heappush(self._heap, (ev.ts, _PRIORITY[type(ev)], next(self._seq), ev))

    def run(self) -> int:
        n = 0
        while self._heap:
            _, _, _, ev = heapq.heappop(self._heap)
            for h in self._handlers[type(ev)]:
                h(ev)
            n += 1
        return n


def replay_news(news: pd.DataFrame, ticks: list[pd.Timestamp],
                on_tick: Callable[[pd.Timestamp, AsOfNewsStore], None]) -> AsOfNewsStore:
    """Replay news and decision ticks in time order, calling on_tick with the as-of store."""
    store, loop = AsOfNewsStore(), EventLoop()

    def handle_news(ev: NewsEvent) -> None:
        store.add(ev)

    def handle_tick(ev: DecisionTick) -> None:
        store.clock = ev.ts
        on_tick(ev.ts, store)

    loop.subscribe(NewsEvent, handle_news)
    loop.subscribe(DecisionTick, handle_tick)
    for r in news.itertuples(index=False):
        loop.push(NewsEvent(pd.Timestamp(r.date), r.ticker, r.headline))
    for t in ticks:
        loop.push(DecisionTick(pd.Timestamp(t)))
    loop.run()
    return store
