from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MAX_DEPTH = 20
SPOOF_TOP_N = 3
SPOOF_WINDOW_MS = 300.0
SPOOF_CANCEL_RATIO = 0.60
DEFAULT_BUCKET_VOLUME = 10_000.0
VPIN_THRESHOLD = 0.68
SPREAD_WIDEN_MULT = 2.5


def _sorted_prices(store: dict[float, float], reverse: bool, depth: int) -> list[float]:
    ordered = sorted((p for p, s in store.items() if s > 0), reverse=reverse)
    return ordered[:depth]


class LimitOrderBook:
    """Incremental top-N bid/ask book. All updates are point-in-time: an event at
    ts only influences features computed at ts or later."""

    def __init__(self, depth: int = MAX_DEPTH) -> None:
        self.depth = depth
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self._bid_prices: list[float] = []
        self._ask_prices: list[float] = []
        self.last_update_ts: float | None = None

    def apply(self, side: str, price: float, size: float, ts: float) -> None:
        store = self.bids if side == "bid" else self.asks
        reverse = side == "bid"
        if size == 0:
            store.pop(price, None)
        else:
            # Negative sizes are retained so invariant checks can flag them.
            store[price] = float(size)
        if side == "bid":
            self._bid_prices = _sorted_prices(self.bids, True, self.depth)
        else:
            self._ask_prices = _sorted_prices(self.asks, False, self.depth)
        self.last_update_ts = float(ts)

    def best_bid(self) -> float | None:
        return self._bid_prices[0] if self._bid_prices else None

    def best_ask(self) -> float | None:
        return self._ask_prices[0] if self._ask_prices else None

    def mid_price(self) -> float | None:
        b, a = self.best_bid(), self.best_ask()
        if b is None or a is None:
            return None
        return (b + a) / 2.0

    def spread(self) -> float | None:
        b, a = self.best_bid(), self.best_ask()
        if b is None or a is None:
            return None
        return a - b

    def top_levels(self, side: str, n: int) -> list[tuple[float, float]]:
        prices = self._bid_prices if side == "bid" else self._ask_prices
        store = self.bids if side == "bid" else self.asks
        return [(p, store[p]) for p in prices[:n]]

    def obi(self, n: int) -> float:
        bid_levels = self.top_levels("bid", n)
        ask_levels = self.top_levels("ask", n)
        bid_size = sum(s for _, s in bid_levels)
        ask_size = sum(s for _, s in ask_levels)
        total = bid_size + ask_size
        if total <= 0:
            return 0.0
        return (bid_size - ask_size) / total

    def weighted_side(self, side: str) -> tuple[float, float]:
        levels = self.top_levels(side, self.depth)
        total_size = sum(s for _, s in levels)
        if total_size <= 0:
            return 0.0, 0.0
        return sum(p * s for p, s in levels) / total_size, total_size

    def micro_price(self) -> float | None:
        wb, tb = self.weighted_side("bid")
        wa, ta = self.weighted_side("ask")
        if tb <= 0 or ta <= 0:
            return None
        return (wb * ta + wa * tb) / (tb + ta)

    def check_invariants(self) -> list[str]:
        errors: list[str] = []
        b, a = self.best_bid(), self.best_ask()
        if b is not None and a is not None and b >= a:
            errors.append(f"crossed book: bid {b} >= ask {a}")
        for p, s in self.bids.items():
            if s < 0:
                errors.append(f"negative bid size at {p}: {s}")
        for p, s in self.asks.items():
            if s < 0:
                errors.append(f"negative ask size at {p}: {s}")
        return errors


@dataclass
class MicrostructureFeatures:
    ts: float
    obi_l1: float
    obi_l5: float
    obi_l20: float
    mid_price: float | None
    micro_price: float | None
    microprice_edge_bps: float
    spread: float | None
    ofi_l1: float
    vpin_toxicity: float
    spoof_alert: bool
    regime: str | None = None


class FeatureEngine:
    """Computes causal microstructure features strictly from events with
    event_ts <= current_ts. No future information is ever used."""

    def __init__(
        self,
        depth: int = MAX_DEPTH,
        bucket_volume: float = DEFAULT_BUCKET_VOLUME,
        vpin_window: int = 10,
    ) -> None:
        self.book = LimitOrderBook(depth)
        self.bucket_volume = bucket_volume
        self.vpin_window = vpin_window
        self.running_vol = 0.0
        self.bucket_buy = 0.0
        self.bucket_sell = 0.0
        self.vpin_ratios: deque[float] = deque(maxlen=vpin_window)
        self.prev_bid_p: float | None = None
        self.prev_bid_q: float | None = None
        self.prev_ask_p: float | None = None
        self.prev_ask_q: float | None = None
        # Spoof detection: (ts, cancelled_size) on top-3 levels within window.
        self.cancel_window: deque[tuple[float, float]] = deque()
        self.last_trade_ts: float | None = None
        self.last_top3_depth: float | None = None

    def _update_vpin(self, aggressor_side: str, size: float) -> None:
        self.running_vol += size
        if aggressor_side == "buy":
            self.bucket_buy += size
        else:
            self.bucket_sell += size
        if self.running_vol >= self.bucket_volume:
            total = self.bucket_buy + self.bucket_sell
            ratio = abs(self.bucket_buy - self.bucket_sell) / total if total > 0 else 0.0
            self.vpin_ratios.append(ratio)
            self.running_vol = 0.0
            self.bucket_buy = 0.0
            self.bucket_sell = 0.0

    def _update_spoof(self, ts: float, side: str, price: float, prev_size: float, new_size: float, event_type: str) -> None:
        cutoff = ts - SPOOF_WINDOW_MS
        while self.cancel_window and self.cancel_window[0][0] < cutoff:
            self.cancel_window.popleft()
        if event_type == "cancel" and prev_size is not None and new_size is not None and new_size < prev_size:
            cancelled = prev_size - new_size
            if cancelled > 0:
                self.cancel_window.append((ts, cancelled))
        if event_type == "trade":
            self.last_trade_ts = ts

    def _spoof_alert(self, ts: float) -> bool:
        if self.last_top3_depth is None or self.last_top3_depth <= 0:
            return False
        cancelled = sum(size for _, size in self.cancel_window)
        if cancelled / self.last_top3_depth <= SPOOF_CANCEL_RATIO:
            return False
        # No trade executed inside the cancellation window: pure liquidity pull.
        if self.last_trade_ts is not None and self.last_trade_ts >= ts - SPOOF_WINDOW_MS:
            return False
        return True

    def compute(self, ts: float, event_type: str, side: str, price: float, size: float) -> MicrostructureFeatures:
        """Apply one event and return the causal feature vector at ts."""
        prev_bid_p, prev_bid_q = self.prev_bid_p, self.prev_bid_q
        prev_ask_p, prev_ask_q = self.prev_ask_p, self.prev_ask_q

        if event_type in ("add", "cancel"):
            prev_size = self.book.bids.get(price) if side == "bid" else self.book.asks.get(price)
            self.book.apply(side, price, size, ts)
            new_size = self.book.bids.get(price) if side == "bid" else self.book.asks.get(price)
            self._update_spoof(ts, side, price, prev_size, new_size, event_type)
        elif event_type == "trade":
            # Trades hit the aggressive side; update the opposite book level size.
            book_side = "ask" if side == "buy" else "bid"
            prev_size = self.book.bids.get(price) if book_side == "bid" else self.book.asks.get(price)
            self.book.apply(book_side, price, size, ts)
            new_size = self.book.bids.get(price) if book_side == "bid" else self.book.asks.get(price)
            self._update_spoof(ts, side, price, prev_size, new_size, event_type)
            self._update_vpin(side, size)

        self.prev_bid_p, self.prev_bid_q = self.book.best_bid(), (
            self.book.bids.get(self.book.best_bid()) if self.book.best_bid() is not None else None
        )
        self.prev_ask_p, self.prev_ask_q = self.book.best_ask(), (
            self.book.asks.get(self.book.best_ask()) if self.book.best_ask() is not None else None
        )

        top3 = self.book.top_levels("bid", SPOOF_TOP_N) + self.book.top_levels("ask", SPOOF_TOP_N)
        self.last_top3_depth = sum(s for _, s in top3) if top3 else None

        bid_p, ask_p = self.book.best_bid(), self.book.best_ask()
        mid = self.book.mid_price()
        spread = self.book.spread()
        micro = self.book.micro_price()
        if micro is not None and mid is not None and mid > 0:
            edge_bps = (micro - mid) / mid * 10_000.0
        else:
            edge_bps = 0.0

        ofi_l1 = 0.0
        if prev_bid_p is not None and prev_ask_p is not None:
            bid_ofi = (
                (self.prev_bid_q or 0.0) - (prev_bid_q or 0.0)
                if self.prev_bid_p is not None and prev_bid_p is not None and self.prev_bid_p >= prev_bid_p
                else -(prev_bid_q or 0.0)
            )
            ask_ofi = (
                (self.prev_ask_q or 0.0) - (prev_ask_q or 0.0)
                if self.prev_ask_p is not None and prev_ask_p is not None and self.prev_ask_p <= prev_ask_p
                else -(prev_ask_q or 0.0)
            )
            ofi_l1 = bid_ofi - ask_ofi

        vpin = float(np.mean(self.vpin_ratios)) if self.vpin_ratios else 0.0
        spoof = self._spoof_alert(ts)

        return MicrostructureFeatures(
            ts=ts,
            obi_l1=self.book.obi(1),
            obi_l5=self.book.obi(5),
            obi_l20=self.book.obi(self.book.depth),
            mid_price=mid,
            micro_price=micro,
            microprice_edge_bps=edge_bps,
            spread=spread,
            ofi_l1=ofi_l1,
            vpin_toxicity=vpin,
            spoof_alert=spoof,
        )
