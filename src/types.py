"""Core domain types for order flow, quotes, fills, and simulation metrics."""

from dataclasses import dataclass
from typing import Literal

Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class OrderFlowEvent:
    """Public market trade event observed on the tape."""

    step: int
    side: Side
    size: float
    price: float


@dataclass(frozen=True)
class MarketState:
    """Current market snapshot passed to the market-making agent."""

    step: int
    mid_price: float
    best_bid: float
    best_ask: float
    tick_size: float


@dataclass(frozen=True)
class Quote:
    """Two-sided quote emitted by a market-making agent."""

    bid_price: float
    ask_price: float
    bid_size: float
    ask_size: float
    reservation_price: float
    spread: float
    toxicity_score: float
    halted: bool = False


@dataclass(frozen=True)
class Fill:
    """Execution record when a resting quote is hit by market order flow."""

    step: int
    side: Side
    price: float
    size: float
    rebate: float
    mid_at_fill: float
    is_toxic: bool = False


@dataclass(frozen=True)
class SimulationMetrics:
    """Aggregated performance, risk, and invariant verification metrics."""

    agent_name: str
    regime: str
    total_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    sharpe_ratio: float
    max_drawdown: float
    inventory_rms: float
    max_abs_inventory: float
    fill_count: int
    toxic_fill_count: int
    avg_spread_bps: float
    latency_p50_us: float
    latency_p95_us: float
    latency_p99_us: float
    invariant_violations: int
