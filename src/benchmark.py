from __future__ import annotations

import json
import statistics
import time
from bisect import bisect_left
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.feed import load_tape
from src.microstructure import FeatureEngine, LimitOrderBook
from src.regime_gate import RegimeDetector, RiskGate
from src.simulator import ExecutionSimulator

ROOT = Path(__file__).resolve().parents[1]
TAPE_PATH = ROOT / "data" / "l2_tape.csv.gz"
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_FILE = ARTIFACT_DIR / "benchmark_results.json"

TICKS = 150_000
HORIZON_MS = 1000.0  # fixed exit horizon for measurement only; all gating decisions are causal
SIGNAL_EDGE_BPS = 0.5
SIZE = 10.0
HOLD_TICKS = 50


def _mid_series(tape: pd.DataFrame) -> tuple[list[float], list[float]]:
    """Recompute the causal mid price from the book, one tick at a time.

    This is used only for measuring exit prices; the signal and gate path uses
    the live FeatureEngine, so no lookahead enters the decision.
    """
    book = LimitOrderBook()
    ts_list: list[float] = []
    mids: list[float] = []
    for _, row in tape.iterrows():
        book.apply(str(row["side"]), float(row["price"]), float(row["size"]), float(row["ts_ms"]))
        ts_list.append(float(row["ts_ms"]))
        m = book.mid_price()
        mids.append(m if m is not None else (mids[-1] if mids else 100.0))
    return ts_list, mids


def _exit_index(ts_list: list[float], exec_ts: float) -> int:
    return bisect_left(ts_list, exec_ts + HORIZON_MS)


def _signal_direction(edge_bps: float) -> int:
    if edge_bps > SIGNAL_EDGE_BPS:
        return 1
    if edge_bps < -SIGNAL_EDGE_BPS:
        return -1
    return 0


def _pop_latest_fill(sim: ExecutionSimulator, submit_ts: float) -> dict[str, Any] | None:
    fills = sim.ledger.fills
    if not fills:
        return None
    latest = fills[-1]
    if latest.ts_ms < submit_ts:
        return None
    return {
        "ts_ms": latest.ts_ms,
        "side": latest.side,
        "price": latest.price,
        "size": latest.size,
        "slippage_bps": latest.slippage_bps,
        "fee_bps": latest.fee_bps,
        "latency_ms": latest.latency_ms,
    }


def run_walk_forward(tape: pd.DataFrame) -> dict[str, Any]:
    ts_list, mids = _mid_series(tape)
    n = len(tape)
    engine = FeatureEngine()
    detector = RegimeDetector()
    gate = RiskGate()

    sim_friction = ExecutionSimulator(latency_ms=50.0, taker_fee_bps=4.0)
    sim_gated = ExecutionSimulator(latency_ms=50.0, taker_fee_bps=4.0)
    sim_full = ExecutionSimulator(latency_ms=50.0, taker_fee_bps=4.0)

    positions: dict[str, dict[str, Any] | None] = {
        "raw_zero_friction": None,
        "raw_friction": None,
        "gated_toxicity_spoof": None,
        "full_gated": None,
    }
    pnl = {k: 0.0 for k in positions}
    trades = {k: 0 for k in positions}
    signals = {k: 0 for k in positions}
    rejections = {k: 0 for k in positions}

    tape_rows = tape.to_dict("records")

    for i, row in enumerate(tape_rows):
        ts = float(row["ts_ms"])
        for sim in (sim_friction, sim_gated, sim_full):
            sim.advance(engine.book, ts)

        features = engine.compute(
            ts,
            str(row["event_type"]),
            str(row["side"]),
            float(row["price"]),
            float(row["size"]),
        )
        regime = detector.update(features)
        features.regime = regime
        decision = gate.evaluate(features)

        edge = features.microprice_edge_bps or 0.0
        direction = _signal_direction(edge)
        mid = mids[i] if mids[i] else 100.0

        # --- Config 1: raw signal, zero friction, mid-price fill ---
        pos = positions["raw_zero_friction"]
        if pos is not None and i >= pos["exit_idx"]:
            pnl["raw_zero_friction"] += pos["direction"] * (mids[i] - pos["entry_price"])
            trades["raw_zero_friction"] += 1
            positions["raw_zero_friction"] = None
        if pos is None and direction != 0:
            signals["raw_zero_friction"] += 1
            positions["raw_zero_friction"] = {
                "direction": direction,
                "entry_price": mid,
                "exit_idx": min(i + HOLD_TICKS, n - 1),
            }

        # --- Config 2: raw signal + friction (50ms latency + 4bps fee + slippage) ---
        pos = positions["raw_friction"]
        if pos is not None and pos["entry_price"] is not None and i >= pos["exit_idx"]:
            pnl["raw_friction"] += pos["direction"] * (mids[i] - pos["entry_price"]) - pos["fee_bps"]
            trades["raw_friction"] += 1
            positions["raw_friction"] = None
        elif pos is not None and pos["entry_price"] is None:
            fill = _pop_latest_fill(sim_friction, pos["submit_ts"])
            if fill is not None:
                pos["entry_price"] = fill["price"]
                pos["exit_idx"] = min(_exit_index(ts_list, fill["ts_ms"]), n - 1)
        if pos is None and direction != 0:
            signals["raw_friction"] += 1
            sim_friction.submit(ts, "buy" if direction > 0 else "sell", SIZE, signal_edge_bps=edge)
            positions["raw_friction"] = {
                "direction": direction,
                "entry_price": None,
                "fee_bps": sim_friction.taker_fee_bps,
                "submit_ts": ts,
            }

        # --- Config 3: toxicity + spoof gates only, with friction ---
        pos = positions["gated_toxicity_spoof"]
        if pos is not None and pos["entry_price"] is not None and i >= pos["exit_idx"]:
            pnl["gated_toxicity_spoof"] += pos["direction"] * (mids[i] - pos["entry_price"]) - pos["fee_bps"]
            trades["gated_toxicity_spoof"] += 1
            positions["gated_toxicity_spoof"] = None
        elif pos is not None and pos["entry_price"] is None:
            fill = _pop_latest_fill(sim_gated, pos["submit_ts"])
            if fill is not None:
                pos["entry_price"] = fill["price"]
                pos["exit_idx"] = min(_exit_index(ts_list, fill["ts_ms"]), n - 1)
        if pos is None and direction != 0:
            toxicity_ok = not any(g.reason == "toxicity" and not g.passed for g in decision.gate_results)
            spoof_ok = not features.spoof_alert
            signals["gated_toxicity_spoof"] += 1
            if toxicity_ok and spoof_ok:
                sim_gated.submit(ts, "buy" if direction > 0 else "sell", SIZE, signal_edge_bps=edge)
                positions["gated_toxicity_spoof"] = {
                    "direction": direction,
                    "entry_price": None,
                    "fee_bps": sim_gated.taker_fee_bps,
                    "submit_ts": ts,
                }
            else:
                rejections["gated_toxicity_spoof"] += 1

        # --- Config 4: full regime + all 4 gates, with friction ---
        pos = positions["full_gated"]
        if pos is not None and pos["entry_price"] is not None and i >= pos["exit_idx"]:
            pnl["full_gated"] += pos["direction"] * (mids[i] - pos["entry_price"]) - pos["fee_bps"]
            trades["full_gated"] += 1
            positions["full_gated"] = None
        elif pos is not None and pos["entry_price"] is None:
            fill = _pop_latest_fill(sim_full, pos["submit_ts"])
            if fill is not None:
                pos["entry_price"] = fill["price"]
                pos["exit_idx"] = min(_exit_index(ts_list, fill["ts_ms"]), n - 1)
        if pos is None and direction != 0:
            signals["full_gated"] += 1
            if decision.approved:
                sim_full.submit(ts, "buy" if direction > 0 else "sell", SIZE, signal_edge_bps=edge)
                positions["full_gated"] = {
                    "direction": direction,
                    "entry_price": None,
                    "fee_bps": sim_full.taker_fee_bps,
                    "submit_ts": ts,
                }
            else:
                rejections["full_gated"] += len(decision.rejected_by)

    # Flush any open positions at the last mid.
    last_mid = mids[-1]
    for name, pos in positions.items():
        if pos is not None and pos["entry_price"] is not None:
            pnl[name] += pos["direction"] * (last_mid - pos["entry_price"]) - pos.get("fee_bps", 0.0)
            trades[name] += 1

    return {
        "configs": {
            "raw_zero_friction": {
                "name": "Raw Signal (Zero-Friction Mid-Price)",
                "net_pnl_bps": round(pnl["raw_zero_friction"], 4),
                "trades": trades["raw_zero_friction"],
                "signals": signals["raw_zero_friction"],
            },
            "raw_friction": {
                "name": "Raw Signal + Realistic Friction (50ms Latency + 4bps Fee + Slippage)",
                "net_pnl_bps": round(pnl["raw_friction"], 4),
                "trades": trades["raw_friction"],
                "signals": signals["raw_friction"],
            },
            "gated_toxicity_spoof": {
                "name": "Signal + Toxicity & Spoof Gates Only (With Friction)",
                "net_pnl_bps": round(pnl["gated_toxicity_spoof"], 4),
                "trades": trades["gated_toxicity_spoof"],
                "signals": signals["gated_toxicity_spoof"],
                "rejections": rejections["gated_toxicity_spoof"],
            },
            "full_gated": {
                "name": "Full OrderFlow-Atlas (Causal Regime + All 4 Risk Gates + Friction)",
                "net_pnl_bps": round(pnl["full_gated"], 4),
                "trades": trades["full_gated"],
                "signals": signals["full_gated"],
                "rejections": rejections["full_gated"],
            },
        },
    }


def measure_throughput(tape: pd.DataFrame, ticks: int = TICKS) -> dict[str, Any]:
    engine = FeatureEngine()
    rows = tape.head(ticks).to_dict("records")
    latencies_us: list[float] = []
    start = time.perf_counter()
    for row in rows:
        t0 = time.perf_counter()
        engine.compute(
            float(row["ts_ms"]),
            str(row["event_type"]),
            str(row["side"]),
            float(row["price"]),
            float(row["size"]),
        )
        latencies_us.append((time.perf_counter() - t0) * 1_000_000.0)
    elapsed = time.perf_counter() - start
    return {
        "ticks": ticks,
        "elapsed_seconds": round(elapsed, 4),
        "ticks_per_sec": round(ticks / elapsed, 2),
        "latency_us": {
            "p50": round(statistics.median(latencies_us), 3),
            "p95": round(_percentile(latencies_us, 95), 3),
            "p99": round(_percentile(latencies_us, 99), 3),
            "max_us": round(max(latencies_us), 3),
        },
    }


def _percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def run_benchmark() -> dict[str, Any]:
    tape = load_tape(TAPE_PATH)
    ablation = run_walk_forward(tape)
    throughput = measure_throughput(tape)
    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tape_path": str(TAPE_PATH),
        "tape_ticks": int(len(tape)),
        "regimes": tape["regime"].value_counts().to_dict(),
        "horizon_ms": HORIZON_MS,
        "signal_edge_bps": SIGNAL_EDGE_BPS,
        "taker_fee_bps": 4.0,
        "execution_latency_ms": 50.0,
        "walk_forward_ablation": ablation,
        "engine_throughput": throughput,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return results


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2, sort_keys=True))
