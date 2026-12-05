"""Multi-regime benchmark comparing AdversarialMarketMaker against NaiveSymmetricMarketMaker."""

from dataclasses import dataclass
import statistics

from src.agent import AdversarialMarketMaker, NaiveSymmetricMarketMaker
from src.config import AgentConfig, SimulatorConfig
from src.simulator import AdversarialMarketSimulator, Regime
from src.types import SimulationMetrics

REGIMES: tuple[Regime, ...] = ("normal", "toxic_sniper", "flash_crash", "one_sided_sweep")


@dataclass(frozen=True)
class RegimeComparison:
    """Aggregated statistical comparison between baseline and adversarial-shielded agents."""

    regime: Regime
    episodes: int
    naive_mean_pnl: float
    shield_mean_pnl: float
    shield_pnl_std: float
    win_rate_pct: float
    naive_mean_sharpe: float
    shield_mean_sharpe: float
    naive_mean_dd: float
    shield_mean_dd: float
    naive_toxic_fills: float
    shield_toxic_fills: float
    shield_p99_latency_us: float
    total_invariant_violations: int


def run_benchmark(episodes: int = 20, steps: int = 1200, base_seed: int = 100) -> list[RegimeComparison]:
    """Run paired out-of-sample episodes across all market regimes."""
    agent_cfg = AgentConfig()
    sim_cfg = SimulatorConfig()
    simulator = AdversarialMarketSimulator(sim_cfg)
    comparisons: list[RegimeComparison] = []

    for regime in REGIMES:
        naive_runs: list[SimulationMetrics] = []
        shield_runs: list[SimulationMetrics] = []

        for ep in range(episodes):
            seed = base_seed + ep * 17
            naive_runs.append(simulator.run(NaiveSymmetricMarketMaker(agent_cfg), steps=steps, regime=regime, seed=seed))
            shield_runs.append(simulator.run(AdversarialMarketMaker(agent_cfg), steps=steps, regime=regime, seed=seed))

        shield_pnls = [r.total_pnl for r in shield_runs]
        wins = sum(1 for n, s in zip(naive_runs, shield_runs) if s.total_pnl > n.total_pnl)
        pnl_std = statistics.stdev(shield_pnls) if len(shield_pnls) > 1 else 0.0

        comparisons.append(
            RegimeComparison(
                regime=regime,
                episodes=episodes,
                naive_mean_pnl=round(statistics.mean(r.total_pnl for r in naive_runs), 2),
                shield_mean_pnl=round(statistics.mean(shield_pnls), 2),
                shield_pnl_std=round(pnl_std, 2),
                win_rate_pct=round((wins / max(episodes, 1)) * 100.0, 1),
                naive_mean_sharpe=round(statistics.mean(r.sharpe_ratio for r in naive_runs), 2),
                shield_mean_sharpe=round(statistics.mean(r.sharpe_ratio for r in shield_runs), 2),
                naive_mean_dd=round(statistics.mean(r.max_drawdown for r in naive_runs), 2),
                shield_mean_dd=round(statistics.mean(r.max_drawdown for r in shield_runs), 2),
                naive_toxic_fills=round(statistics.mean(r.toxic_fill_count for r in naive_runs), 1),
                shield_toxic_fills=round(statistics.mean(r.toxic_fill_count for r in shield_runs), 1),
                shield_p99_latency_us=round(statistics.mean(r.latency_p99_us for r in shield_runs), 2),
                total_invariant_violations=sum(r.invariant_violations for r in shield_runs),
            )
        )

    return comparisons
