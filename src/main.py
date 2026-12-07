from __future__ import annotations

import asyncio
import gzip
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.feed import load_tape
from src.microstructure import FeatureEngine
from src.regime_gate import RegimeDetector, RiskGate
from src.simulator import ExecutionSimulator

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"
TAPE_PATH = Path(__file__).resolve().parents[1] / "data" / "l2_tape.csv.gz"
ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"
ABLATION_FILE = ARTIFACT_DIR / "benchmark_results.json"


class EvaluateRequest(BaseModel):
    ts_ms: float
    event_type: str
    side: str
    price: float
    size: float


app = FastAPI(title="OrderFlow Atlas", version="1.0.0")

_engine_state: dict[str, Any] = {}
_ablation_cache: dict[str, Any] = {}


def _load_ablation() -> dict[str, Any]:
    if _ablation_cache:
        return _ablation_cache
    if ABLATION_FILE.exists():
        try:
            _ablation_cache.update(json.loads(ABLATION_FILE.read_text()))
        except (json.JSONDecodeError, OSError):
            pass
    return _ablation_cache


@app.on_event("startup")
async def _startup() -> None:
    _engine_state["tape"] = load_tape(TAPE_PATH)
    _engine_state["engine"] = FeatureEngine()
    _engine_state["detector"] = RegimeDetector()
    _engine_state["gate"] = RiskGate()
    _engine_state["simulator"] = ExecutionSimulator()
    _engine_state["index"] = 0
    _engine_state["running"] = False


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    engine = _engine_state.get("engine")
    return {
        "status": "ok",
        "engine_version": "1.0.0",
        "tape_loaded": _engine_state.get("tape") is not None,
        "tick_index": _engine_state.get("index", 0),
    }


@app.post("/v1/evaluate/tick")
async def evaluate_tick(request: EvaluateRequest) -> dict[str, Any]:
    engine: FeatureEngine = _engine_state["engine"]
    detector: RegimeDetector = _engine_state["detector"]
    gate: RiskGate = _engine_state["gate"]
    simulator: ExecutionSimulator = _engine_state["simulator"]

    started = time.perf_counter()
    features = engine.compute(
        request.ts_ms,
        request.event_type,
        request.side,
        request.price,
        request.size,
    )
    regime = detector.update(features)
    features.regime = regime
    decision = gate.evaluate(features)

    # Register signal outcome with simulator book state for cost accounting.
    simulator.advance(engine.book, request.ts_ms)
    if decision.approved:
        simulator.approve_signal()
    else:
        for reason in decision.rejected_by:
            simulator.reject_signal(reason)

    latency_us = (time.perf_counter() - started) * 1_000_000.0
    return {
        "ts_ms": features.ts,
        "regime": decision.regime,
        "approved": decision.approved,
        "rejected_by": decision.rejected_by,
        "gate_results": [
            {"stage": g.reason, "passed": g.passed, "detail": g.detail} for g in decision.gate_results
        ],
        "microprice_edge_bps": decision.microprice_edge_bps,
        "ofi_l1": decision.ofi_l1,
        "vpin_toxicity": decision.vpin_toxicity,
        "obi_l1": features.obi_l1,
        "obi_l5": features.obi_l5,
        "obi_l20": features.obi_l20,
        "mid_price": features.mid_price,
        "spread": features.spread,
        "spoof_alert": features.spoof_alert,
        "processing_latency_us": latency_us,
        "book_invariants": engine.book.check_invariants(),
    }


@app.get("/v1/metrics/ablation")
async def ablation_metrics() -> dict[str, Any]:
    return _load_ablation()


@app.websocket("/ws/stream")
async def stream(websocket: WebSocket) -> None:
    await websocket.accept()
    tape: pd.DataFrame = _engine_state["tape"]
    engine: FeatureEngine = _engine_state["engine"]
    detector: RegimeDetector = _engine_state["detector"]
    gate: RiskGate = _engine_state["gate"]
    simulator: ExecutionSimulator = _engine_state["simulator"]
    idx = int(_engine_state.get("index", 0))
    try:
        while idx < len(tape):
            row = tape.iloc[idx]
            features = engine.compute(
                float(row["ts_ms"]),
                str(row["event_type"]),
                str(row["side"]),
                float(row["price"]),
                float(row["size"]),
            )
            regime = detector.update(features)
            features.regime = regime
            decision = gate.evaluate(features)
            simulator.advance(engine.book, float(row["ts_ms"]))
            if decision.approved:
                simulator.approve_signal()
            else:
                for reason in decision.rejected_by:
                    simulator.reject_signal(reason)

            payload = {
                "ts_ms": features.ts,
                "regime": decision.regime,
                "approved": decision.approved,
                "rejected_by": decision.rejected_by,
                "microprice_edge_bps": decision.microprice_edge_bps,
                "ofi_l1": decision.ofi_l1,
                "vpin_toxicity": decision.vpin_toxicity,
                "obi_l1": features.obi_l1,
                "obi_l5": features.obi_l5,
                "obi_l20": features.obi_l20,
                "mid_price": features.mid_price,
                "spread": features.spread,
                "spoof_alert": features.spoof_alert,
                "event_type": str(row["event_type"]),
                "side": str(row["side"]),
                "price": float(row["price"]),
                "size": float(row["size"]),
                "simulator": simulator.summary(),
            }
            await websocket.send_text(json.dumps(payload))
            idx += 1
            _engine_state["index"] = idx
            await asyncio.sleep(0.001)
    except WebSocketDisconnect:
        pass
    finally:
        _engine_state["index"] = idx
