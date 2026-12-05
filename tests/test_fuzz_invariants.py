"""Randomized property-based fuzz tests for quote and inventory invariants."""

import math
import random
import unittest

from src.agent import AdversarialMarketMaker
from src.config import AgentConfig
from src.types import Fill, MarketState, OrderFlowEvent


class TestFuzzInvariants(unittest.TestCase):
    def test_5000_randomized_ticks_across_tick_sizes(self) -> None:
        rng = random.Random(2026)

        for tick in (0.001, 0.01, 0.05, 1.0):
            cfg = AgentConfig(tick_size=tick, max_inventory=80.0, base_order_size=12.0)
            agent = AdversarialMarketMaker(cfg)
            mid = 100.0

            for step in range(1250):
                # Inject occasional extreme jumps and corrupted values
                if step % 311 == 0 and step > 0:
                    bad_state = MarketState(step, float("nan"), 0.0, 0.0, tick)
                    q_bad = agent.quote(bad_state, [])
                    self.assertTrue(q_bad.halted)
                    self.assertEqual(q_bad.bid_size, 0.0)
                    self.assertEqual(q_bad.ask_size, 0.0)
                    self.assertLess(q_bad.bid_price, q_bad.ask_price)
                    continue

                mid = max(tick * 10.0, mid + rng.gauss(0.0, 0.4))
                flow = [
                    OrderFlowEvent(
                        step=step,
                        side="BUY" if rng.random() < 0.5 else "SELL",
                        size=rng.uniform(0.5, 40.0),
                        price=mid,
                    )
                    for _ in range(rng.randint(0, 4))
                ]
                state = MarketState(step, mid, mid - tick, mid + tick, tick)
                q = agent.quote(state, flow)

                self.assertTrue(math.isfinite(q.bid_price) and math.isfinite(q.ask_price))
                self.assertGreater(q.bid_price, 0.0)
                self.assertLess(q.bid_price, q.ask_price)
                self.assertGreaterEqual(q.bid_size, 0.0)
                self.assertGreaterEqual(q.ask_size, 0.0)
                self.assertLessEqual(agent.inventory + q.bid_size, cfg.max_inventory + 1e-9)
                self.assertGreaterEqual(agent.inventory - q.ask_size, -cfg.max_inventory - 1e-9)

                # Simulate partial or full fills
                if q.bid_size > 0.0 and rng.random() < 0.35:
                    sz = min(q.bid_size, rng.uniform(0.1, q.bid_size))
                    agent.on_fill(Fill(step, "BUY", q.bid_price, sz, 0.0, mid))
                if q.ask_size > 0.0 and rng.random() < 0.35:
                    sz = min(q.ask_size, rng.uniform(0.1, q.ask_size))
                    agent.on_fill(Fill(step, "SELL", q.ask_price, sz, 0.0, mid))

                self.assertLessEqual(abs(agent.inventory), cfg.max_inventory + 1e-9)


if __name__ == "__main__":
    unittest.main()
