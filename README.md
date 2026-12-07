# OrderFlow Atlas

OrderFlow Atlas is a Python 3.11+ unified Level 2 market microstructure engine. It replays a deterministic L2 orderbook tape, computes causal point-in-time microstructure signals (OBI, Stoikov micro-price, OFI, volume-clock VPIN), routes candidate signals through a causal regime detector and a four-stage risk gate, and executes them through a latency- and cost-aware simulator modeling 50ms execution latency, half-spread slippage, and 4.0 bps taker fees.

## 1. Problem statement

Naive orderbook imbalance (OBI) signals look profitable in backtests that assume zero-latency mid-price fills and no fees. In practice, a 50ms execution window lets adverse flow move the book against the taker, half-spread crossing and depth-walk slippage add cost, and 4.0 bps per-side fees compound. Toxic informed flow (high VPIN) and liquidity-pull spoofs make raw directional entries lose money precisely when the signal is strongest. OrderFlow Atlas quantifies this bleed and shows how causal gating recovers part of it.

## 2. Pipeline

```text
L2 Tick Stream (150k ticks, 4 regimes)
        |
        v
LOB State (top-20 bid/ask, invariants: best_bid < best_ask, sizes >= 0)
        |
        v
OBI L1/L5/L20  +  Stoikov Micro-Price Edge (bps)  +  OFI L1  +  Volume-Clock VPIN
        |
        v
Causal Regime Detector (CALM / TRENDING / TOXIC / SPOOF_ALERT)
        |
        v
4-Stage Risk Gate: Toxicity -> Survival -> Drift -> Consensus
        |
        v
Execution Simulator: 50ms latency queue + half-spread slippage + 4.0bps taker fee
        |
        v
Trade Ledger -> Net PnL (bps), Sharpe, Sortino, MaxDD, Win Rate
```

## 3. Measured results

All tables below are generated from `artifacts/benchmark_results.json`, produced by `python -m src.benchmark` against the deterministic 150,000-tick L2 tape. No numbers are hardcoded.

### 3.1 Walk-forward ablation benchmark (net PnL in bps)

| Configuration | Net PnL (bps) | Signals | Trades / Fills |
|---|---:|---:|---:|
| Raw Signal (Zero-Friction Mid-Price) | 0.1800 | 5211 | 5211 |
| Raw Signal + Realistic Friction (50ms Latency + 4bps Fee + Slippage) | -1,678.1795 | 853 | 853 |
| Signal + Toxicity & Spoof Gates Only (With Friction) | -698.8481 | 147213 | 386 |
| Full OrderFlow-Atlas (Causal Regime + All 4 Risk Gates + Friction) | -611.0945 | 178398 | 280 |

### 3.2 Engine throughput and single-tick latency

| Metric | Value |
|---|---:|
| Ticks processed | 150,000 |
| Throughput | 50,386 ticks/sec |
| Elapsed | 2.977 s |
| Processing latency P50 | 16.161 us |
| Processing latency P95 | 25.84 us |
| Processing latency P99 | 35.2 us |
| Processing latency max | 3035.173 us |

Read from `artifacts/benchmark_results.json`:
- Raw Signal (Zero-Friction Mid-Price): 0.1800 bps over 5211 trades
- Raw Signal + Realistic Friction: -1,678.1795 bps over 853 trades
- Signal + Toxicity & Spoof Gates Only: -698.8481 bps over 386 trades (146827 gate rejections)
- Full OrderFlow-Atlas (4 gates + friction): -611.0945 bps over 280 trades (334302 gate rejection events)

## 4. Design trade-offs and rejected alternatives

- **Volume-clock VPIN vs. fixed time-clock toxicity.** VPIN buckets by cumulative volume, so toxicity rises with informed flow intensity regardless of clock time. A fixed time window would dilute toxicity during low-volume periods and miss sweeps concentrated in few ticks. The accepted cost is that VPIN is undefined until the first volume bucket fills.
- **Incremental top-20 array book vs. full L3 message queue.** A top-20 array with O(1) best-price access and O(depth) imbalance computation is sufficient for OBI and micro-price; a full L3 queue-position model would be needed for passive maker fill probability, which this engine deliberately does not model.
- **Deterministic replay parity vs. live-only WebSocket testing.** The tape is generated offline and replayed identically in tests, benchmark, and the WebSocket stream, so causality and gate behavior are reproducible. A live-only WebSocket adapter (with fallback to 150ms replay when offline) is provided for exchange connectivity but is not the primary test path.
- **Causal rolling windows vs. stratified cross-validation.** Regime detection uses strictly causal rolling windows; no future tick influences the current regime or gate decision. This sacrifices some statistical power but prevents lookahead bias that would invalidate the ablation.

## 5. Known limitations and failure modes

- **No queue-position modeling for passive maker orders.** The simulator crosses the spread as a taker only; passive maker fills depend on queue position and are not modeled.
- **No cross-venue latency arbitrage.** A single-venue book is assumed; exchange outages or cross-venue dislocation are outside scope.
- **Parameter sensitivity across tick-size regimes.** The 0.5 bps signal edge threshold, VPIN bucket size, spoof 300ms window, and 60% cancellation threshold were tuned on this tape's tick-size regime and may not transfer to instruments with different tick sizes or lot conventions.
- **Gates reduce but do not eliminate losses.** On the toxic regime tape, every configuration with friction is net negative; gating recovers roughly half the friction drag but cannot turn adverse flow profitable.
- **Single-tick exit horizon is a measurement convention.** The 1000ms exit horizon and 50-tick hold are used to attribute PnL to causal decisions; they are not a trading recommendation.

## 6. Quickstart

```bash
docker compose up -d
pytest
python -m src.benchmark
```

Endpoints (port 8003 mapped to container 8000):

```text
GET  /
WS   /ws/stream
POST /v1/evaluate/tick
GET  /v1/metrics/ablation
GET  /health
```

Open `http://localhost:8003/` for the replay desk. It reads live events from the server WebSocket, shows measured model and simulator output, and supports pause, resume, and reset. It does not simulate prices in the browser. A separately hosted UI needs its exact origin in `CORS_ORIGINS`; same-origin deployment is the default.
