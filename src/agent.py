"""Adversarial market-making agent with Avellaneda-Stoikov quoting, toxicity shield, and hard invariants."""

from abc import ABC, abstractmethod
import math

from src.config import AgentConfig
from src.toxicity import MicrostructureEstimator
from src.types import Fill, MarketState, OrderFlowEvent, Quote


def _snap_down(price: float, tick: float) -> float:
    return round(math.floor(price / tick + 1e-12) * tick, 8)


def _snap_up(price: float, tick: float) -> float:
    return round(math.ceil(price / tick - 1e-12) * tick, 8)


def _floor_6(size: float) -> float:
    return math.floor(max(size, 0.0) * 1_000_000.0) / 1_000_000.0


class BaseMarketMaker(ABC):
    """Common interface and portfolio accounting for market-making agents."""

    name: str = "BaseMarketMaker"

    def __init__(self, config: AgentConfig) -> None:
        self.cfg = config
        self.inventory: float = 0.0
        self.cash: float = 0.0
        self.realized_rebates: float = 0.0
        self.peak_equity: float = 0.0

    def equity(self, mid_price: float) -> float:
        """Mark-to-market total equity (cash + inventory * mid + maker rebates)."""
        return self.cash + self.inventory * mid_price + self.realized_rebates

    def on_fill(self, fill: Fill) -> None:
        """Update cash, inventory, and rebates upon execution."""
        if fill.side == "BUY":
            self.inventory += fill.size
            self.cash -= fill.price * fill.size
        else:
            self.inventory -= fill.size
            self.cash += fill.price * fill.size
        self.realized_rebates += fill.rebate

    @abstractmethod
    def quote(self, state: MarketState, recent_flow: list[OrderFlowEvent]) -> Quote:
        """Compute two-sided quotes for the current market state."""


class NaiveSymmetricMarketMaker(BaseMarketMaker):
    """Baseline fixed-spread market maker without inventory skew or toxicity defense."""

    name: str = "NaiveSymmetricMM"

    def __init__(self, config: AgentConfig, half_spread_ticks: int = 3) -> None:
        super().__init__(config)
        self._half_spread_ticks = half_spread_ticks

    def quote(self, state: MarketState, recent_flow: list[OrderFlowEvent]) -> Quote:
        tick = state.tick_size
        mid = state.mid_price if math.isfinite(state.mid_price) and state.mid_price > 0 else 100.0
        half = self._half_spread_ticks * tick

        bid_price = max(tick, _snap_down(mid - half, tick))
        ask_price = max(round(bid_price + tick, 8), _snap_up(mid + half, tick))

        bid_headroom = max(0.0, self.cfg.max_inventory - self.inventory)
        ask_headroom = max(0.0, self.cfg.max_inventory + self.inventory)
        bid_size = min(self.cfg.base_order_size, bid_headroom)
        ask_size = min(self.cfg.base_order_size, ask_headroom)

        return Quote(
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=round(bid_size, 6),
            ask_size=round(ask_size, 6),
            reservation_price=mid,
            spread=round(ask_price - bid_price, 8),
            toxicity_score=0.0,
            halted=False,
        )


class AdversarialMarketMaker(BaseMarketMaker):
    """Avellaneda-Stoikov market maker fortified against toxic flow and adverse selection."""

    name: str = "AdversarialShieldMM"

    def __init__(self, config: AgentConfig) -> None:
        super().__init__(config)
        self.estimator = MicrostructureEstimator(config)
        self._cooldown_remaining: int = 0
        self._equity_initialized: bool = False

    def on_fill(self, fill: Fill) -> None:
        super().on_fill(fill)
        self.estimator.record_agent_fill(fill.side)

    def quote(self, state: MarketState, recent_flow: list[OrderFlowEvent]) -> Quote:
        tick = state.tick_size if math.isfinite(state.tick_size) and state.tick_size > 0 else self.cfg.tick_size
        mid = state.mid_price

        # Defensive fallback if upstream feed emits corrupted/non-finite prices
        if not math.isfinite(mid) or mid <= 0.0:
            safe_mid = 100.0
            return Quote(
                bid_price=safe_mid - tick,
                ask_price=safe_mid + tick,
                bid_size=0.0,
                ask_size=0.0,
                reservation_price=safe_mid,
                spread=round(2.0 * tick, 8),
                toxicity_score=1.0,
                halted=True,
            )

        self.estimator.update_mid(mid)
        self.estimator.update_order_flow(recent_flow)

        current_eq = self.equity(mid)
        if not self._equity_initialized:
            self.peak_equity = current_eq
            self._equity_initialized = True
        elif current_eq > self.peak_equity:
            self.peak_equity = current_eq
        drawdown = self.peak_equity - current_eq

        if drawdown > self.cfg.max_drawdown_limit and self._cooldown_remaining == 0:
            self._cooldown_remaining = self.cfg.cooldown_steps

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            if self._cooldown_remaining == 0:
                self.peak_equity = current_eq
            safe_bid = max(tick, _snap_down(mid - 10.0 * tick, tick))
            safe_ask = max(round(safe_bid + tick, 8), _snap_up(mid + 10.0 * tick, tick))
            return Quote(
                bid_price=safe_bid,
                ask_price=safe_ask,
                bid_size=0.0,
                ask_size=0.0,
                reservation_price=mid,
                spread=round(safe_ask - safe_bid, 8),
                toxicity_score=self.estimator.toxicity_score,
                halted=True,
            )

        sigma = self.estimator.volatility
        gamma = self.cfg.risk_aversion
        kappa = self.cfg.order_arrival_kappa
        tau = self.cfg.horizon_tau
        toxicity = self.estimator.toxicity_score
        bias = self.estimator.directional_bias

        # 1. Avellaneda-Stoikov reservation price + toxic drift anticipation
        inv_skew = self.inventory * gamma * (sigma * sigma) * tau
        toxic_shift = self.cfg.toxicity_drift_weight * toxicity * bias * sigma
        reservation_price = mid - inv_skew + toxic_shift

        # 2. Optimal AS spread amplified by toxicity regime
        as_spread = gamma * (sigma * sigma) * tau + (2.0 / gamma) * math.log(1.0 + gamma / kappa)
        min_spread = self.cfg.min_spread_ticks * tick
        max_spread = self.cfg.max_spread_ticks * tick
        raw_spread = as_spread * (1.0 + self.cfg.toxicity_spread_multiplier * toxicity)
        total_spread = min(max(raw_spread, min_spread), max_spread)

        # 3. Asymmetric widening against toxic direction
        bid_half = 0.5 * total_spread * (1.0 + max(0.0, -bias) * toxicity)
        ask_half = 0.5 * total_spread * (1.0 + max(0.0, bias) * toxicity)

        bid_price = max(tick, _snap_down(reservation_price - bid_half, tick))
        ask_price = max(round(bid_price + tick, 8), _snap_up(reservation_price + ask_half, tick))

        # 4. Inventory-aware size tapering + hard Q_max headroom enforcement
        q_ratio = abs(self.inventory) / max(self.cfg.max_inventory, 1e-9)
        size_scale = max(0.1, 1.0 - 0.75 * q_ratio)

        bid_headroom = max(0.0, self.cfg.max_inventory - self.inventory)
        ask_headroom = max(0.0, self.cfg.max_inventory + self.inventory)

        bid_size = _floor_6(min(self.cfg.base_order_size * size_scale, bid_headroom))
        ask_size = _floor_6(min(self.cfg.base_order_size * size_scale, ask_headroom))

        # Pull vulnerable side when extreme toxic sweep is detected
        if toxicity >= self.cfg.toxicity_halt_threshold:
            if bias > 0.25:
                ask_size = 0.0
            elif bias < -0.25:
                bid_size = 0.0

        # 5. Final hard invariant post-conditions
        assert math.isfinite(bid_price) and math.isfinite(ask_price)
        assert bid_price < ask_price, f"Crossed quote invariant violated: {bid_price} >= {ask_price}"
        assert bid_size >= 0.0 and ask_size >= 0.0
        assert self.inventory + bid_size <= self.cfg.max_inventory + 1e-9
        assert self.inventory - ask_size >= -self.cfg.max_inventory - 1e-9

        return Quote(
            bid_price=bid_price,
            ask_price=ask_price,
            bid_size=bid_size,
            ask_size=ask_size,
            reservation_price=round(reservation_price, 8),
            spread=round(ask_price - bid_price, 8),
            toxicity_score=round(toxicity, 6),
            halted=False,
        )
