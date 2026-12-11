from __future__ import annotations

import asyncio
import gzip
import json
import os
import time
from urllib.parse import urlsplit
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.feed import load_tape
from src.microstructure import FeatureEngine
from src.regime_gate import RegimeDetector, RiskGate
from src.simulator import ExecutionSimulator

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"
TAPE_PATH = Path(os.getenv("TAPE_PATH", Path(__file__).resolve().parents[1] / "data" / "l2_tape.csv.gz"))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", Path(__file__).resolve().parents[1] / "artifacts"))
ABLATION_FILE = ARTIFACT_DIR / "benchmark_results.json"
CORS_ORIGINS = [item.strip() for item in os.getenv("CORS_ORIGINS", "").split(",") if item.strip()]


class EvaluateRequest(BaseModel):
    ts_ms: float
    event_type: str
    side: str
    price: float
    size: float


app = FastAPI(title="OrderFlow Atlas", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

_engine_state: dict[str, Any] = {}
_ablation_cache: dict[str, Any] = {}
_replay_lock = asyncio.Lock()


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
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health")
async def health() -> dict[str, Any]:
    engine = _engine_state.get("engine")
    return {
        "status": "ok",
        "engine_version": "1.0.0",
        "tape_loaded": _engine_state.get("tape") is not None,
        "tick_index": _engine_state.get("index", 0),
        "tape_ticks": len(_engine_state.get("tape", ())),
        "replay_active": _replay_lock.locked(),
    }


@app.post("/v1/evaluate/tick")
async def evaluate_tick(request: EvaluateRequest) -> dict[str, Any]:
    if _replay_lock.locked():
        raise HTTPException(status_code=409, detail="close the replay stream before evaluating an independent tick")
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


@app.post("/v1/replay/reset")
async def reset_replay() -> dict[str, Any]:
    if _replay_lock.locked():
        raise HTTPException(status_code=409, detail="close the active replay stream before resetting")
    _engine_state["engine"] = FeatureEngine()
    _engine_state["detector"] = RegimeDetector()
    _engine_state["gate"] = RiskGate()
    _engine_state["simulator"] = ExecutionSimulator()
    _engine_state["index"] = 0
    return {"status": "reset", "tick_index": 0, "tape_ticks": len(_engine_state["tape"])}


@app.websocket("/ws/stream")
async def stream(websocket: WebSocket) -> None:
    origin = websocket.headers.get("origin")
    if origin and origin not in CORS_ORIGINS and urlsplit(origin).netloc != websocket.headers.get("host"):
        await websocket.close(code=1008, reason="origin is not allowed")
        return
    await websocket.accept()
    if _replay_lock.locked():
        await websocket.close(code=1013, reason="replay already has an active client")
        return
    await _replay_lock.acquire()
    tape: pd.DataFrame = _engine_state["tape"]
    engine: FeatureEngine = _engine_state["engine"]
    detector: RegimeDetector = _engine_state["detector"]
    gate: RiskGate = _engine_state["gate"]
    simulator: ExecutionSimulator = _engine_state["simulator"]
    idx = int(_engine_state.get("index", 0))
    _engine_state["running"] = True
    try:
        while idx < len(tape):
            row = tape.iloc[idx]
            started = time.perf_counter()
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
                "processing_latency_us": (time.perf_counter() - started) * 1_000_000.0,
                "book_invariants": engine.book.check_invariants(),
                "simulator": simulator.summary(),
            }
            # The replay engine still processes every tick, while the terminal
            # receives a 10 Hz sample instead of thousands of DOM updates.
            if idx % 100 == 0 or idx == len(tape) - 1:
                await websocket.send_text(json.dumps(payload))
            idx += 1
            _engine_state["index"] = idx
            await asyncio.sleep(0.001)
    except WebSocketDisconnect:
        pass
    finally:
        _engine_state["index"] = idx
        _engine_state["running"] = False
        _replay_lock.release()
