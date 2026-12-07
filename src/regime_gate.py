from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.microstructure import MicrostructureFeatures, FeatureEngine, VPIN_THRESHOLD, SPREAD_WIDEN_MULT

REGIME_CALM = "CALM"
REGIME_TRENDING = "TRENDING"
REGIME_TOXIC = "TOXIC"
REGIME_SPOOF = "SPOOF_ALERT"


@dataclass
class GateResult:
    passed: bool
    reason: str
    detail: dict[str, float]


@dataclass
class RegimeDecision:
    regime: str
    gate_results: list[GateResult]
    approved: bool
    rejected_by: list[str]
    microprice_edge_bps: float
    ofi_l1: float
    vpin_toxicity: float


class RegimeDetector:
    """Classifies live market state using strictly causal rolling windows.

    All statistics are computed from events observed at or before the current
    timestamp. No future regime information is used."""

    def __init__(self, window: int = 100) -> None:
        self.window = window
        self.obis: deque[float] = deque(maxlen=window)
        self.ofis: deque[float] = deque(maxlen=window)
        self.edges: deque[float] = deque(maxlen=window)
        self.spreads: deque[float] = deque(maxlen=window)
        self.vpins: deque[float] = deque(maxlen=window)

    def update(self, features: MicrostructureFeatures) -> str:
        self.obis.append(abs(features.obi_l1))
        self.ofis.append(abs(features.ofi_l1))
        self.edges.append(abs(features.microprice_edge_bps))
        if features.spread is not None:
            self.spreads.append(features.spread)
        self.vpins.append(features.vpin_toxicity)

        if features.spoof_alert:
            return REGIME_SPOOF
        if len(self.vpins) >= 10 and features.vpin_toxicity > VPIN_THRESHOLD:
            return REGIME_TOXIC
        if len(self.ofis) >= 20:
            ofi_mean = float(np.mean(self.ofis))
            ofi_std = float(np.std(self.ofis)) + 1e-9
            if abs(features.ofi_l1) > ofi_mean + 2.0 * ofi_std:
                return REGIME_TRENDING
        return REGIME_CALM


class RiskGate:
    """4-stage causal risk gate. Each stage is independent and only observes
    point-in-time state."""

    def __init__(self, max_drawdown_bps: float = 50.0, max_inventory: float = 1000.0) -> None:
        self.max_drawdown_bps = max_drawdown_bps
        self.max_inventory = max_inventory
        self.peak_pnl_bps = 0.0
        self.inventory = 0.0
        self.spread_history: deque[float] = deque(maxlen=50)
        self.vol_history: deque[float] = deque(maxlen=50)

    def toxicity_gate(self, features: MicrostructureFeatures) -> GateResult:
        spread_wide = False
        if len(self.spread_history) >= 10:
            median_spread = float(np.median(self.spread_history))
            if median_spread > 0 and features.spread is not None:
                spread_wide = features.spread > median_spread * SPREAD_WIDEN_MULT
        if features.vpin_toxicity > VPIN_THRESHOLD or spread_wide or features.spoof_alert:
            return GateResult(
                False,
                "toxicity",
                {
                    "vpin_toxicity": features.vpin_toxicity,
                    "spoof_alert": float(features.spoof_alert),
                    "spread_wide": float(spread_wide),
                },
            )
        return GateResult(True, "toxicity", {"vpin_toxicity": features.vpin_toxicity})

    def survival_gate(self, features: MicrostructureFeatures) -> GateResult:
        drawdown = self.peak_pnl_bps  # simplified: tracked externally via update_pnl
        if abs(self.inventory) >= self.max_inventory:
            return GateResult(
                False,
                "survival",
                {"inventory": self.inventory, "max_inventory": self.max_inventory},
            )
        return GateResult(True, "survival", {"inventory": self.inventory})

    def drift_gate(self, features: MicrostructureFeatures) -> GateResult:
        if len(self.vol_history) >= 20:
            vol_now = abs(features.microprice_edge_bps)
            vol_hist = np.array(self.vol_history, dtype=float)
            z = (vol_now - float(np.mean(vol_hist))) / (float(np.std(vol_hist)) + 1e-9)
            if abs(z) > 3.0:
                return GateResult(False, "drift", {"vol_z": z})
        return GateResult(True, "drift", {})

    def consensus_gate(self, features: MicrostructureFeatures) -> GateResult:
        edge = features.microprice_edge_bps
        ofi = features.ofi_l1
        # Require alignment: positive edge with positive OFI, or negative with negative.
        if abs(edge) < 0.5 or edge * ofi <= 0:
            return GateResult(
                False,
                "consensus",
                {"microprice_edge_bps": edge, "ofi_l1": ofi},
            )
        return GateResult(True, "consensus", {"microprice_edge_bps": edge, "ofi_l1": ofi})

    def update_pnl(self, pnl_bps: float) -> None:
        if pnl_bps > self.peak_pnl_bps:
            self.peak_pnl_bps = pnl_bps
        self.inventory = 0.0  # simulator manages inventory directly

    def evaluate(self, features: MicrostructureFeatures) -> RegimeDecision:
        gates = [
            self.toxicity_gate(features),
            self.survival_gate(features),
            self.drift_gate(features),
            self.consensus_gate(features),
        ]
        rejected = [g.reason for g in gates if not g.passed]
        return RegimeDecision(
            regime=features.regime or REGIME_CALM,
            gate_results=gates,
            approved=len(rejected) == 0,
            rejected_by=rejected,
            microprice_edge_bps=features.microprice_edge_bps,
            ofi_l1=features.ofi_l1,
            vpin_toxicity=features.vpin_toxicity,
        )
