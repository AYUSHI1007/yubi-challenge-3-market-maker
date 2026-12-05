"""Invariant verification tests: quote validity, inventory ceilings, NaN/Inf resilience, and circuit breaker."""

import math
import unittest

from src.agent import AdversarialMarketMaker
from src.config import AgentConfig
from src.types import Fill, MarketState, OrderFlowEvent


class TestSystemInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AgentConfig(max_inventory=50.0, base_order_size=10.0, max_drawdown_limit=100.0)
        self.agent = AdversarialMarketMaker(self.cfg)

    def test_never_crossed_quotes_across_extreme_inventories(self) -> None:
        for inv in [-50.0, -49.5, -25.0, 0.0, 25.0, 49.5, 50.0]:
            self.agent.inventory = inv
            state = MarketState(step=1, mid_price=100.0, best_bid=99.99, best_ask=100.01, tick_size=0.01)
            q = self.agent.quote(state, [])
            self.assertTrue(math.isfinite(q.bid_price) and math.isfinite(q.ask_price))
            self.assertLess(q.bid_price, q.ask_price)
            self.assertGreaterEqual(q.bid_size, 0.0)
            self.assertGreaterEqual(q.ask_size, 0.0)

    def test_hard_inventory_cap_enforcement(self) -> None:
        state = MarketState(step=1, mid_price=100.0, best_bid=99.99, best_ask=100.01, tick_size=0.01)

        # At +Q_max, bid_size must be 0 so we cannot buy more
        self.agent.inventory = self.cfg.max_inventory
        self.agent.cash = -self.agent.inventory * 100.0
        q_long = self.agent.quote(state, [])
        self.assertEqual(q_long.bid_size, 0.0)
        self.assertGreater(q_long.ask_size, 0.0)

        # Near +Q_max, bid_size must not exceed remaining headroom
        self.agent.inventory = self.cfg.max_inventory - 3.0
        self.agent.cash = -self.agent.inventory * 100.0
        q_near_long = self.agent.quote(state, [])
        self.assertLessEqual(self.agent.inventory + q_near_long.bid_size, self.cfg.max_inventory + 1e-9)

        # At -Q_max, ask_size must be 0 so we cannot sell more
        self.agent.inventory = -self.cfg.max_inventory
        self.agent.cash = -self.agent.inventory * 100.0
        q_short = self.agent.quote(state, [])
        self.assertEqual(q_short.ask_size, 0.0)
        self.assertGreater(q_short.bid_size, 0.0)

    def test_corrupted_market_feed_fails_safe(self) -> None:
        for bad_mid in [float("nan"), float("inf"), -10.0, 0.0]:
            state = MarketState(step=1, mid_price=bad_mid, best_bid=99.0, best_ask=101.0, tick_size=0.01)
            q = self.agent.quote(state, [])
            self.assertTrue(q.halted)
            self.assertEqual(q.bid_size, 0.0)
            self.assertEqual(q.ask_size, 0.0)
            self.assertLess(q.bid_price, q.ask_price)

    def test_drawdown_circuit_breaker_triggers_cooldown(self) -> None:
        state = MarketState(step=1, mid_price=100.0, best_bid=99.99, best_ask=100.01, tick_size=0.01)
        self.agent.quote(state, [])
        self.agent.peak_equity = 500.0
        self.agent.cash = 350.0  # Drawdown = 150 > max_drawdown_limit (100)

        q = self.agent.quote(state, [OrderFlowEvent(1, "BUY", 10.0, 100.0)])
        self.assertTrue(q.halted)
        self.assertEqual(q.bid_size, 0.0)
        self.assertEqual(q.ask_size, 0.0)

    def test_inventory_skew_direction(self) -> None:
        state = MarketState(step=1, mid_price=100.0, best_bid=99.99, best_ask=100.01, tick_size=0.01)
        self.agent.inventory = 0.0
        self.agent.cash = 0.0
        q_flat = self.agent.quote(state, [])

        self.agent.inventory = 40.0
        self.agent.cash = -40.0 * 100.0
        q_long = self.agent.quote(state, [])
        self.assertLess(q_long.reservation_price, q_flat.reservation_price)

        self.agent.inventory = -40.0
        self.agent.cash = 40.0 * 100.0
        q_short = self.agent.quote(state, [])
        self.assertGreater(q_short.reservation_price, q_flat.reservation_price)

    def test_fill_accounting_consistency(self) -> None:
        self.agent.on_fill(Fill(step=1, side="BUY", price=100.0, size=10.0, rebate=0.05, mid_at_fill=100.0))
        self.agent.on_fill(Fill(step=2, side="SELL", price=100.5, size=10.0, rebate=0.05, mid_at_fill=100.5))
        self.assertAlmostEqual(self.agent.inventory, 0.0)
        self.assertAlmostEqual(self.agent.equity(100.5), 5.10, places=6)


if __name__ == "__main__":
    unittest.main()
