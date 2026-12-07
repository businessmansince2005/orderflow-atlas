from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TAPE_PATH = Path(__file__).resolve().parents[1] / "data" / "l2_tape.csv.gz"
TOTAL_TICKS = 150_000
SECONDS_PER_REGIME = 300.0
REGIMES = ["calm", "trending", "toxic", "spoof"]
TICKS_PER_REGIME = TOTAL_TICKS // len(REGIMES)
SPREAD_TICK_CALM = 1.0
SPREAD_TICK_TOXIC = 4.0
DEPTH_BASE = 50.0
RNG_SEED = 20260107


@dataclass
class Tick:
    ts_ms: float
    event_type: str  # add | cancel | trade
    side: str  # bid | ask | buy | sell
    price: float
    size: float
    regime: str


def _round_price(price: float, tick_size: float = 0.01) -> float:
    return round(round(price / tick_size) * tick_size, 2)


def generate_tape(path: Path = TAPE_PATH, ticks: int = TOTAL_TICKS) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    ticks_per = ticks // len(REGIMES)

    rows: list[dict[str, Any]] = []
    base_ts = 1_700_000_000_000.0  # epoch ms anchor

    # Regime parameters: (spread_tick, depth_multiplier, trend_bps_per_tick, toxic_flow, spoof_prob)
    regime_params = {
        "calm": (SPREAD_TICK_CALM, 1.0, 0.0, 0.0, 0.0),
        "trending": (SPREAD_TICK_CALM, 1.2, 0.15, 0.02, 0.0),
        "toxic": (SPREAD_TICK_TOXIC, 0.6, 0.0, 0.35, 0.0),
        "spoof": (SPREAD_TICK_CALM, 1.0, 0.0, 0.0, 0.12),
    }

    for reg_idx, regime in enumerate(REGIMES):
        spread_tick, depth_mult, trend, toxic_flow, spoof_prob = regime_params[regime]
        start_ts = base_ts + reg_idx * int(SECONDS_PER_REGIME * 1000)
        # Mid price drifts within regime; no lookahead into future regimes.
        mid = 100.0 + reg_idx * 2.0 + rng.normal(0.0, 0.05)

        for i in range(ticks_per):
            ts = start_ts + i * (SECONDS_PER_REGIME * 1000 / ticks_per)
            spread = spread_tick * 0.01
            bid = _round_price(mid - spread / 2)
            ask = _round_price(mid + spread / 2)
            bid_size = max(1.0, rng.exponential(DEPTH_BASE * depth_mult))
            ask_size = max(1.0, rng.exponential(DEPTH_BASE * depth_mult))

            # Order book adds on both sides each tick.
            rows.append({
                "ts_ms": ts,
                "event_type": "add",
                "side": "bid",
                "price": bid,
                "size": round(bid_size, 4),
                "regime": regime,
            })
            rows.append({
                "ts_ms": ts + 1.0,
                "event_type": "add",
                "side": "ask",
                "price": ask,
                "size": round(ask_size, 4),
                "regime": regime,
            })

            # Directional micro-price pressure in trending regime.
            if regime == "trending" and rng.random() < 0.5:
                pressure = 1.0 if trend > 0 else -1.0
                hit_side = "buy" if pressure > 0 else "sell"
                hit_price = ask if pressure > 0 else bid
                size = max(1.0, rng.exponential(DEPTH_BASE * depth_mult * 0.3))
                rows.append({
                    "ts_ms": ts + 2.0,
                    "event_type": "trade",
                    "side": hit_side,
                    "price": hit_price,
                    "size": round(size, 4),
                    "regime": regime,
                })
                mid = _round_price(mid + pressure * 0.005)
            elif regime == "toxic" and rng.random() < toxic_flow:
                # Sweep: aggressive trade against the far side plus widening spread.
                hit_side = "buy" if rng.random() < 0.5 else "sell"
                hit_price = ask if hit_side == "buy" else bid
                size = max(5.0, rng.exponential(DEPTH_BASE * depth_mult * 2.0))
                rows.append({
                    "ts_ms": ts + 2.0,
                    "event_type": "trade",
                    "side": hit_side,
                    "price": hit_price,
                    "size": round(size, 4),
                    "regime": regime,
                })
                spread = SPREAD_TICK_TOXIC * 0.01
                bid = _round_price(mid - spread / 2)
                ask = _round_price(mid + spread / 2)
                mid = _round_price(mid + (0.003 if hit_side == "buy" else -0.003))
            elif regime == "spoof" and rng.random() < spoof_prob:
                # Fake resting wall on one side, then cancel within 300ms without trade.
                wall_side = "bid" if rng.random() < 0.5 else "ask"
                wall_price = bid if wall_side == "bid" else ask
                wall_size = DEPTH_BASE * depth_mult * 8.0
                rows.append({
                    "ts_ms": ts + 2.0,
                    "event_type": "add",
                    "side": wall_side,
                    "price": wall_price,
                    "size": round(wall_size, 4),
                    "regime": regime,
                })
                rows.append({
                    "ts_ms": ts + 150.0,
                    "event_type": "cancel",
                    "side": wall_side,
                    "price": wall_price,
                    "size": round(max(0.0, wall_size * 0.1), 4),
                    "regime": regime,
                })
                # Price snap away from the cancelled wall after the pull.
                snap = 0.02 if wall_side == "bid" else -0.02
                mid = _round_price(mid + snap)

        # Random walk mid between ticks within regime continuity.
        if reg_idx < len(REGIMES) - 1:
            mid += rng.normal(0.0, 0.02)

    frame = pd.DataFrame(rows)
    frame = frame.sort_values("ts_ms", kind="mergesort").reset_index(drop=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        frame.to_csv(fh, index=False)
    return frame


def load_tape(path: Path = TAPE_PATH) -> pd.DataFrame:
    if not path.exists():
        return generate_tape(path)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return pd.read_csv(fh)


if __name__ == "__main__":
    df = generate_tape()
    print({
        "ticks": int(len(df)),
        "regimes": df["regime"].value_counts().to_dict(),
        "path": str(TAPE_PATH),
    })
