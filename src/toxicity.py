"""Microstructure toxicity, order-flow imbalance, and realized volatility estimators."""

from collections import deque
import math
from typing import Deque

from src.config import AgentConfig
from src.types import OrderFlowEvent, Side


class MicrostructureEstimator:
    """Online estimator for volatility, order-flow imbalance (OFI), and toxic flow."""

    def __init__(self, config: AgentConfig) -> None:
        self._cfg = config
        self._last_mid: float | None = None
        self._ewma_var: float = 0.0025  # Initial variance (~0.05 price std)
        self._ewma_ofi: float = 0.0
        self._signed_volumes: Deque[float] = deque(maxlen=config.vpin_window)
        self._abs_volumes: Deque[float] = deque(maxlen=config.vpin_window)
        self._recent_fills: Deque[Side] = deque(maxlen=8)
        self._last_jump_z: float = 0.0

    def update_mid(self, mid_price: float) -> None:
        """Update EWMA volatility and jump z-score from the latest mid-price."""
        if not math.isfinite(mid_price) or mid_price <= 0.0:
            return

        if self._last_mid is None:
            self._last_mid = mid_price
            return

        diff = mid_price - self._last_mid
        vol = self.volatility
        self._last_jump_z = abs(diff) / max(vol, self._cfg.min_volatility)

        alpha = self._cfg.vol_ewma_alpha
        self._ewma_var = (1.0 - alpha) * self._ewma_var + alpha * (diff * diff)
        self._last_mid = mid_price

    def update_order_flow(self, events: list[OrderFlowEvent]) -> None:
        """Update OFI and VPIN-style volume imbalance from public tape events."""
        for event in events:
            if not math.isfinite(event.size) or event.size <= 0.0:
                continue
            signed = event.size if event.side == "BUY" else -event.size
            self._signed_volumes.append(signed)
            self._abs_volumes.append(event.size)

            # Normalized instantaneous imbalance in [-1, 1]
            alpha = self._cfg.ofi_ewma_alpha
            inst_sign = 1.0 if event.side == "BUY" else -1.0
            self._ewma_ofi = (1.0 - alpha) * self._ewma_ofi + alpha * inst_sign

    def record_agent_fill(self, side: Side) -> None:
        """Record which side of our quote was filled to detect one-sided sniping."""
        self._recent_fills.append(side)

    @property
    def volatility(self) -> float:
        """Current EWMA price volatility clamped to safe numerical bounds."""
        raw_vol = math.sqrt(max(self._ewma_var, 0.0))
        return min(max(raw_vol, self._cfg.min_volatility), self._cfg.max_volatility)

    @property
    def vpin(self) -> float:
        """Volume-synchronized probability of informed trading proxy in [0, 1]."""
        total_abs = sum(self._abs_volumes)
        if total_abs <= 1e-9:
            return 0.0
        imbalance = abs(sum(self._signed_volumes)) / total_abs
        return min(max(imbalance, 0.0), 1.0)

    @property
    def fill_asymmetry(self) -> float:
        """Magnitude of one-sided fill streak in [0, 1] (1.0 = all recent fills same side)."""
        if len(self._recent_fills) < 3:
            return 0.0
        buys = sum(1 for s in self._recent_fills if s == "BUY")
        sells = len(self._recent_fills) - buys
        return abs(buys - sells) / len(self._recent_fills)

    @property
    def directional_bias(self) -> float:
        """Estimated net order-flow direction in [-1, 1]; +1 = aggressive buying pressure."""
        return min(max(self._ewma_ofi, -1.0), 1.0)

    @property
    def toxicity_score(self) -> float:
        """Composite toxicity score in [0, 1] combining VPIN, OFI, jump z-score, and fill streak."""
        jump_component = min(self._last_jump_z / 4.0, 1.0)
        ofi_component = abs(self._ewma_ofi)
        score = (
            0.40 * self.vpin
            + 0.25 * ofi_component
            + 0.20 * jump_component
            + 0.15 * self.fill_asymmetry
        )
        return min(max(score, 0.0), 1.0)
