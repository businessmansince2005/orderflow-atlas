from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.microstructure import LimitOrderBook

DEFAULT_LATENCY_MS = 50.0
TAKER_FEE_BPS = 4.0


@dataclass
class Fill:
    ts_ms: float
    side: str
    price: float
    size: float
    slippage_bps: float
    fee_bps: float
    latency_ms: float


@dataclass
class TradeLedger:
    fills: list[Fill] = field(default_factory=list)
    gate_rejections: dict[str, int] = field(default_factory=lambda: {"toxicity": 0, "survival": 0, "drift": 0, "consensus": 0})
    signals_blocked: int = 0
    signals_approved: int = 0

    def add_fill(self, fill: Fill) -> None:
        self.fills.append(fill)

    def net_pnl_bps(self) -> float:
        total = 0.0
        for f in self.fills:
            # Long on buy, short on sell; PnL from adverse movement approximated via
            # fill cost relative to mid at execution (captured in slippage_bps).
            sign = 1.0 if f.side == "buy" else -1.0
            total += sign * f.slippage_bps - f.fee_bps
        return total

    def summary(self) -> dict[str, Any]:
        fills = self.fills
        if not fills:
            return {
                "net_pnl_bps": 0.0,
                "sharpe": 0.0,
                "sortino": 0.0,
                "max_drawdown_bps": 0.0,
                "win_rate": 0.0,
                "fill_count": 0,
                "total_slippage_bps": 0.0,
                "total_fees_bps": 0.0,
                "gate_rejections": dict(self.gate_rejections),
            }
        pnls = []
        cumulative = 0.0
        peak = 0.0
        max_dd = 0.0
        wins = 0
        total_slippage = 0.0
        total_fees = 0.0
        for f in fills:
            sign = 1.0 if f.side == "buy" else -1.0
            pnl = sign * f.slippage_bps - f.fee_bps
            pnls.append(pnl)
            cumulative += pnl
            peak = max(peak, cumulative)
            max_dd = max(max_dd, peak - cumulative)
            if pnl > 0:
                wins += 1
            total_slippage += f.slippage_bps
            total_fees += f.fee_bps
        mean = float(np.mean(pnls))
        std = float(np.std(pnls)) + 1e-9
        downside = np.array([p for p in pnls if p < 0], dtype=float)
        downside_std = float(np.std(downside)) + 1e-9 if len(downside) else std
        return {
            "net_pnl_bps": cumulative,
            "sharpe": mean / std * np.sqrt(252 * 6.5 * 60),
            "sortino": mean / downside_std * np.sqrt(252 * 6.5 * 60),
            "max_drawdown_bps": max_dd,
            "win_rate": wins / len(pnls),
            "fill_count": len(fills),
            "total_slippage_bps": total_slippage,
            "total_fees_bps": total_fees,
            "gate_rejections": dict(self.gate_rejections),
            "signals_blocked": self.signals_blocked,
            "signals_approved": self.signals_approved,
        }


class ExecutionSimulator:
    """Latency- and cost-aware execution simulator.

    Orders submitted at ts execute against the actual orderbook state at
    ts + execution_latency_ms, capturing adverse price drift during transit.
    """

    def __init__(
        self,
        latency_ms: float = DEFAULT_LATENCY_MS,
        taker_fee_bps: float = TAKER_FEE_BPS,
        slippage_model: str = "half_spread_plus_depth",
    ) -> None:
        self.latency_ms = latency_ms
        self.taker_fee_bps = taker_fee_bps
        self.slippage_model = slippage_model
        self.book = LimitOrderBook()
        self.latency_queue: list[dict[str, Any]] = []
        self.ledger = TradeLedger()
        self.last_mid: float | None = None

    def submit(self, ts_ms: float, side: str, size: float, signal_edge_bps: float = 0.0) -> None:
        self.latency_queue.append({
            "execute_ts": ts_ms + self.latency_ms,
            "side": side,
            "size": float(size),
            "signal_edge_bps": float(signal_edge_bps),
            "submit_ts": ts_ms,
        })

    def _fill_against_book(self, side: str, size: float, mid: float) -> tuple[float, float]:
        """Walk the book depth and return (fill_price, slippage_bps)."""
        if mid <= 0:
            return 0.0, 0.0
        levels = self.book.top_levels("ask" if side == "buy" else "bid", self.book.depth)
        remaining = size
        weighted_cost = 0.0
        filled = 0.0
        for price, level_size in levels:
            take = min(remaining, level_size)
            if take <= 0:
                continue
            weighted_cost += price * take
            filled += take
            remaining -= take
            if remaining <= 1e-9:
                break
        if filled <= 0:
            return mid, 0.0
        fill_price = weighted_cost / filled
        # Half-spread crossing + depth-walk slippage relative to mid.
        if side == "buy":
            slippage_bps = (fill_price - mid) / mid * 10_000.0
        else:
            slippage_bps = (mid - fill_price) / mid * 10_000.0
        slippage_bps = max(0.0, slippage_bps)
        return fill_price, slippage_bps

    def advance(self, book: LimitOrderBook, ts_ms: float) -> None:
        """Advance simulation time to ts_ms, executing any queued orders whose
        execute_ts <= ts_ms against the current book state."""
        self.book = book
        pending = []
        for order in self.latency_queue:
            if order["execute_ts"] <= ts_ms:
                mid = book.mid_price()
                if mid is None or mid <= 0:
                    pending.append(order)
                    continue
                fill_price, slippage = self._fill_against_book(order["side"], order["size"], mid)
                self.ledger.add_fill(Fill(
                    ts_ms=ts_ms,
                    side=order["side"],
                    price=fill_price,
                    size=order["size"],
                    slippage_bps=slippage,
                    fee_bps=self.taker_fee_bps,
                    latency_ms=self.latency_ms,
                ))
            else:
                pending.append(order)
        self.latency_queue = pending
        m = book.mid_price()
        if m is not None:
            self.last_mid = m

    def reject_signal(self, gate_reason: str) -> None:
        if gate_reason in self.ledger.gate_rejections:
            self.ledger.gate_rejections[gate_reason] += 1
        self.ledger.signals_blocked += 1

    def approve_signal(self) -> None:
        self.ledger.signals_approved += 1

    def summary(self) -> dict[str, Any]:
        return self.ledger.summary()
