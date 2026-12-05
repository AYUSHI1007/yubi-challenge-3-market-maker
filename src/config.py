"""Immutable configuration for the adversarial market-making agent and simulator."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentConfig:
    """Parameters governing Avellaneda-Stoikov quoting, toxicity shielding, and risk limits."""

    tick_size: float = 0.01
    base_order_size: float = 10.0
    max_inventory: float = 100.0
    risk_aversion: float = 0.12
    order_arrival_kappa: float = 1.5
    horizon_tau: float = 1.0
    min_spread_ticks: int = 2
    max_spread_ticks: int = 120
    vol_ewma_alpha: float = 0.08
    ofi_ewma_alpha: float = 0.25
    vpin_window: int = 24
    toxicity_spread_multiplier: float = 4.0
    toxicity_drift_weight: float = 1.25
    toxicity_halt_threshold: float = 0.85
    max_drawdown_limit: float = 400.0
    cooldown_steps: int = 15
    min_volatility: float = 1e-4
    max_volatility: float = 2.0
    maker_rebate_bps: float = 0.5


@dataclass(frozen=True)
class SimulatorConfig:
    """Parameters for the multi-regime adversarial market simulator."""

    initial_mid: float = 100.0
    tick_size: float = 0.01
    base_volatility: float = 0.05
    noise_arrival_rate: float = 0.65
    fill_decay_kappa: float = 1.5
    informed_sniper_prob: float = 0.15
    sniper_lookahead_steps: int = 3
    jump_prob: float = 0.02
    jump_scale: float = 0.35
    maker_rebate_bps: float = 0.5
