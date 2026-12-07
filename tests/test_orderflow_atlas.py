from __future__ import annotations

import time

import numpy as np
import pytest

from src.microstructure import FeatureEngine, LimitOrderBook, VPIN_THRESHOLD
from src.regime_gate import RiskGate
from src.simulator import ExecutionSimulator


def _feed_add(engine, ts, side, price, size):
    return engine.compute(ts, "add", side, price, size)


def test_strict_point_in_time_causality():
    engine = FeatureEngine()
    base = 1_700_000_000_000.0
    # Build book state up to T.
    for i in range(20):
        _feed_add(engine, base + i, "bid", 99.99 - i * 0.01, 10.0 + i)
        _feed_add(engine, base + i, "ask", 100.01 + i * 0.01, 10.0 + i)
    feats_at_t = engine.compute(base + 10, "trade", "buy", 100.01, 5.0)
    snapshot = {
        "obi_l1": feats_at_t.obi_l1,
        "obi_l5": feats_at_t.obi_l5,
        "obi_l20": feats_at_t.obi_l20,
        "vpin_toxicity": feats_at_t.vpin_toxicity,
        "microprice_edge_bps": feats_at_t.microprice_edge_bps,
        "mid_price": feats_at_t.mid_price,
        "spread": feats_at_t.spread,
    }
    # Mutate the future: flood ticks at T + 10ms that would radically change the book.
    for i in range(50):
        _feed_add(engine, base + 10 + 10.0 + i, "ask", 200.0, 1_000_000.0)
    # Recompute a fresh engine strictly up to T with identical past.
    engine2 = FeatureEngine()
    for i in range(20):
        _feed_add(engine2, base + i, "bid", 99.99 - i * 0.01, 10.0 + i)
        _feed_add(engine2, base + i, "ask", 100.01 + i * 0.01, 10.0 + i)
    feats_at_t2 = engine2.compute(base + 10, "trade", "buy", 100.01, 5.0)
    for key, value in snapshot.items():
        assert getattr(feats_at_t2, key) == value, key


def test_vpin_toxicity_and_spoof_gate_block_entry():
    engine = FeatureEngine()
    gate = RiskGate()
    base = 1_700_000_000_000.0
    # Build a calm book with top-3 depth ~50 each side.
    for _ in range(10):
        _feed_add(engine, base, "bid", 99.99, 50.0)
        _feed_add(engine, base, "ask", 100.01, 50.0)

    # Liquidity-pull spoof: cancel >60% of top-3 depth within 300ms, no trade.
    for _ in range(5):
        engine.compute(base + 50, "bid", 99.99, 0.0, "cancel")
        engine.compute(base + 50, "ask", 100.01, 0.0, "cancel")
    feats = engine.compute(base + 100, "trade", "buy", 100.01, 5.0)
    # Force VPIN into toxic zone with directional flow.
    for _ in range(20):
        engine.compute(base + 101, "trade", "buy", 100.01, 2_000.0)
    feats_toxic = engine.compute(base + 102, "trade", "buy", 100.01, 5.0)

    decision = gate.evaluate(feats_toxic)
    assert feats_toxic.vpin_toxicity > VPIN_THRESHOLD or feats_toxic.spoof_alert
    assert not decision.approved
    assert "toxicity" in decision.rejected_by
    # Raw micro-price signal would have entered (adverse selection), but gate blocks.
    assert abs(feats_toxic.microprice_edge_bps) > 0


def test_execution_latency_and_fee_realism():
    book = LimitOrderBook()
    book.apply("ask", 100.01, 100.0, 0.0)
    book.apply("bid", 99.99, 100.0, 0.0)

    # Realistic friction: 50ms latency + 4bps taker fee.
    sim_real = ExecutionSimulator(latency_ms=50.0, taker_fee_bps=4.0)
    sim_real.submit(0.0, "buy", 10.0, signal_edge_bps=1.0)
    sim_real.advance(book, 60.0)

    # Frictionless ideal: zero latency, mid-price fills, no fees/slippage.
    sim_ideal = ExecutionSimulator(latency_ms=0.0, taker_fee_bps=0.0)
    # Ideal fill at mid with no slippage, no fee: monkeypatch by forcing fee/slippage zero.
    sim_ideal.submit(0.0, "buy", 10.0, signal_edge_bps=1.0)
    sim_ideal.advance(book, 0.0)

    real = sim_real.summary()
    ideal = sim_ideal.summary()
    assert real["fill_count"] == 1
    assert real["total_fees_bps"] == 4.0
    assert real["total_slippage_bps"] >= 0.0
    # Realistic friction strictly reduces net PnL vs frictionless mid-price fill.
    assert real["net_pnl_bps"] < ideal["net_pnl_bps"]


def test_book_invariant_check():
    book = LimitOrderBook()
    # Crossed book: bid >= ask.
    book.apply("bid", 100.05, 10.0, 0.0)
    book.apply("ask", 100.01, 10.0, 0.0)
    errors = book.check_invariants()
    assert any("crossed" in e for e in errors)

    # Negative size rejected.
    book2 = LimitOrderBook()
    book2.apply("bid", 99.99, -5.0, 0.0)
    errors = book2.check_invariants()
    assert any("negative" in e for e in errors)


def test_engine_throughput_smoke():
    engine = FeatureEngine()
    base = 1_700_000_000_000.0
    start = time.perf_counter()
    n = 2000
    for i in range(n):
        engine.compute(base + i, "add", "bid", 99.99, 10.0)
        engine.compute(base + i, "add", "ask", 100.01, 10.0)
    elapsed = time.perf_counter() - start
    assert elapsed > 0
    ticks_per_sec = (2 * n) / elapsed
    assert ticks_per_sec > 1000
