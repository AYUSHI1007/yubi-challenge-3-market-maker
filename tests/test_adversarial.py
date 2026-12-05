"""Adversarial stress tests: toxic flow widening, one-sided sweeps, and flash crashes."""

import unittest

from src.agent import AdversarialMarketMaker, NaiveSymmetricMarketMaker
from src.config import AgentConfig, SimulatorConfig
from src.simulator import AdversarialMarketSimulator
from src.types import MarketState, OrderFlowEvent


class TestAdversarialResilience(unittest.TestCase):
    def test_toxicity_widens_spread_and_pulls_vulnerable_side(self) -> None:
        cfg = AgentConfig(toxicity_halt_threshold=0.70)
        agent = AdversarialMarketMaker(cfg)
        state = MarketState(step=1, mid_price=100.0, best_bid=99.99, best_ask=100.01, tick_size=0.01)

        # Baseline calm quote
        calm_flow = [OrderFlowEvent(1, "BUY", 2.0, 100.0), OrderFlowEvent(1, "SELL", 2.0, 100.0)]
        q_calm = agent.quote(state, calm_flow)

        # Sustained toxic buy sweep + upward price jump
        toxic_events = [OrderFlowEvent(i, "BUY", 25.0, 100.0 + i * 0.05) for i in range(2, 16)]
        jump_state = MarketState(step=16, mid_price=100.75, best_bid=100.74, best_ask=100.76, tick_size=0.01)
        q_toxic = agent.quote(jump_state, toxic_events)

        self.assertGreater(q_toxic.toxicity_score, q_calm.toxicity_score)
        self.assertGreater(q_toxic.spread, q_calm.spread)
        # Vulnerable ask side should be pulled or heavily reduced under upward toxic sweep
        self.assertEqual(q_toxic.ask_size, 0.0)

    def test_shield_reduces_toxic_fills_vs_naive_in_sniper_regime(self) -> None:
        cfg = AgentConfig()
        sim = AdversarialMarketSimulator(SimulatorConfig())

        naive_metrics = sim.run(NaiveSymmetricMarketMaker(cfg), steps=1000, regime="toxic_sniper", seed=77)
        shield_metrics = sim.run(AdversarialMarketMaker(cfg), steps=1000, regime="toxic_sniper", seed=77)

        self.assertEqual(shield_metrics.invariant_violations, 0)
        self.assertLess(shield_metrics.toxic_fill_count, naive_metrics.toxic_fill_count)
        self.assertGreater(shield_metrics.total_pnl, naive_metrics.total_pnl)

    def test_flash_crash_zero_invariant_violations(self) -> None:
        cfg = AgentConfig()
        sim = AdversarialMarketSimulator(SimulatorConfig())
        metrics = sim.run(AdversarialMarketMaker(cfg), steps=1200, regime="flash_crash", seed=123)

        self.assertEqual(metrics.invariant_violations, 0)
        self.assertLessEqual(metrics.max_abs_inventory, cfg.max_inventory + 1e-6)


if __name__ == "__main__":
    unittest.main()
