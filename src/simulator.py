"""Multi-regime adversarial market simulator for backtesting and stress evaluation."""

import math
import time
from typing import Literal

import numpy as np

from src.agent import BaseMarketMaker
from src.config import SimulatorConfig
from src.types import Fill, MarketState, OrderFlowEvent, Quote, SimulationMetrics

Regime = Literal["normal", "toxic_sniper", "flash_crash", "one_sided_sweep"]


class AdversarialMarketSimulator:
    """Simulates mid-price dynamics, noise flow, informed snipers, and one-sided sweeps."""

    def __init__(self, config: SimulatorConfig | None = None) -> None:
        self.cfg = config or SimulatorConfig()

    def _generate_mid_path(self, steps: int, regime: Regime, rng: np.random.Generator) -> np.ndarray:
        """Pre-generate the latent price path so informed snipers can peek k steps ahead."""
        path = np.empty(steps + 10, dtype=np.float64)
        path[0] = self.cfg.initial_mid
        vol = self.cfg.base_volatility

        for t in range(1, len(path)):
            shock = rng.normal(0.0, vol)
            if regime == "toxic_sniper" and rng.random() < self.cfg.jump_prob * 2.0:
                shock += rng.choice([-1.0, 1.0]) * self.cfg.jump_scale
            elif regime == "flash_crash":
                if int(steps * 0.35) <= t <= int(steps * 0.45):
                    shock -= abs(rng.normal(0.08, 0.12))
                elif int(steps * 0.45) < t <= int(steps * 0.55):
                    shock += rng.normal(0.02, vol * 2.5)
            elif regime == "one_sided_sweep":
                if int(steps * 0.25) <= t <= int(steps * 0.75):
                    shock += 0.015 + rng.normal(0.0, vol * 1.3)

            path[t] = max(1.0, path[t - 1] + shock)
        return path

    @staticmethod
    def _validate_quote_invariants(quote: Quote, inventory: float, max_inventory: float) -> int:
        violations = 0
        if not (math.isfinite(quote.bid_price) and math.isfinite(quote.ask_price)):
            violations += 1
        if quote.bid_price >= quote.ask_price:
            violations += 1
        if quote.bid_size < 0.0 or quote.ask_size < 0.0:
            violations += 1
        if abs(inventory) > max_inventory + 1e-6:
            violations += 1
        if inventory + quote.bid_size > max_inventory + 1e-6:
            violations += 1
        if inventory - quote.ask_size < -max_inventory - 1e-6:
            violations += 1
        return violations

    def run(
        self,
        agent: BaseMarketMaker,
        steps: int = 1000,
        regime: Regime = "normal",
        seed: int = 42,
    ) -> SimulationMetrics:
        """Execute a deterministic episode under the specified adversarial regime."""
        rng = np.random.default_rng(seed)
        mid_path = self._generate_mid_path(steps, regime, rng)

        recent_flow: list[OrderFlowEvent] = []
        equity_curve: list[float] = [0.0]
        inventories: list[float] = [0.0]
        spreads_bps: list[float] = []
        latencies_us: list[float] = []
        fill_count = 0
        toxic_fill_count = 0
        invariant_violations = 0

        for step in range(steps):
            mid = float(mid_path[step])
            tick = self.cfg.tick_size
            state = MarketState(
                step=step,
                mid_price=mid,
                best_bid=round(mid - tick, 8),
                best_ask=round(mid + tick, 8),
                tick_size=tick,
            )

            t0 = time.perf_counter_ns()
            quote = agent.quote(state, recent_flow)
            t1 = time.perf_counter_ns()
            latencies_us.append((t1 - t0) / 1000.0)

            invariant_violations += self._validate_quote_invariants(
                quote, agent.inventory, agent.cfg.max_inventory
            )
            spreads_bps.append((quote.spread / mid) * 10_000.0)

            step_flow: list[OrderFlowEvent] = []
            rem_bid = quote.bid_size
            rem_ask = quote.ask_size

            # 1. Uninformed noise traders (symmetric exponential fill intensity)
            if rng.random() < self.cfg.noise_arrival_rate:
                bid_dist = max(0.0, mid - quote.bid_price)
                ask_dist = max(0.0, quote.ask_price - mid)

                if rem_bid > 0.0 and rng.random() < math.exp(-self.cfg.fill_decay_kappa * bid_dist):
                    fill_sz = min(rem_bid, float(rng.integers(2, 9)))
                    rem_bid -= fill_sz
                    rebate = fill_sz * quote.bid_price * (self.cfg.maker_rebate_bps / 10_000.0)
                    agent.on_fill(Fill(step, "BUY", quote.bid_price, fill_sz, rebate, mid, is_toxic=False))
                    step_flow.append(OrderFlowEvent(step, "SELL", fill_sz, quote.bid_price))
                    fill_count += 1

                if rem_ask > 0.0 and rng.random() < math.exp(-self.cfg.fill_decay_kappa * ask_dist):
                    fill_sz = min(rem_ask, float(rng.integers(2, 9)))
                    rem_ask -= fill_sz
                    rebate = fill_sz * quote.ask_price * (self.cfg.maker_rebate_bps / 10_000.0)
                    agent.on_fill(Fill(step, "SELL", quote.ask_price, fill_sz, rebate, mid, is_toxic=False))
                    step_flow.append(OrderFlowEvent(step, "BUY", fill_sz, quote.ask_price))
                    fill_count += 1

            # 2. Informed toxic snipers (peek k steps ahead and snipe mispriced resting quotes)
            sniper_prob = self.cfg.informed_sniper_prob
            if regime == "toxic_sniper":
                sniper_prob = 0.35
            elif regime == "flash_crash":
                sniper_prob = 0.30

            future_mid = float(mid_path[step + self.cfg.sniper_lookahead_steps])
            if rng.random() < sniper_prob:
                edge_threshold = 1.5 * tick
                # Future price is higher -> informed buyer sweeps our ask
                if future_mid - quote.ask_price > edge_threshold and rem_ask > 0.0:
                    fill_sz = rem_ask
                    rem_ask = 0.0
                    rebate = fill_sz * quote.ask_price * (self.cfg.maker_rebate_bps / 10_000.0)
                    agent.on_fill(Fill(step, "SELL", quote.ask_price, fill_sz, rebate, mid, is_toxic=True))
                    step_flow.append(OrderFlowEvent(step, "BUY", fill_sz * 1.5, quote.ask_price))
                    fill_count += 1
                    toxic_fill_count += 1
                # Future price is lower -> informed seller hits our bid
                elif quote.bid_price - future_mid > edge_threshold and rem_bid > 0.0:
                    fill_sz = rem_bid
                    rem_bid = 0.0
                    rebate = fill_sz * quote.bid_price * (self.cfg.maker_rebate_bps / 10_000.0)
                    agent.on_fill(Fill(step, "BUY", quote.bid_price, fill_sz, rebate, mid, is_toxic=True))
                    step_flow.append(OrderFlowEvent(step, "SELL", fill_sz * 1.5, quote.bid_price))
                    fill_count += 1
                    toxic_fill_count += 1

            # 3. One-sided sweep bot pressure
            if regime == "one_sided_sweep" and int(steps * 0.25) <= step <= int(steps * 0.75):
                if rem_ask > 0.0 and rng.random() < 0.55:
                    fill_sz = min(rem_ask, 8.0)
                    rem_ask -= fill_sz
                    rebate = fill_sz * quote.ask_price * (self.cfg.maker_rebate_bps / 10_000.0)
                    agent.on_fill(Fill(step, "SELL", quote.ask_price, fill_sz, rebate, mid, is_toxic=True))
                    step_flow.append(OrderFlowEvent(step, "BUY", fill_sz * 2.0, quote.ask_price))
                    fill_count += 1
                    toxic_fill_count += 1

            # Background public tape noise
            if not step_flow:
                side = "BUY" if rng.random() < 0.5 else "SELL"
                step_flow.append(OrderFlowEvent(step, side, float(rng.integers(1, 5)), mid))

            recent_flow = step_flow
            equity_curve.append(agent.equity(mid))
            inventories.append(agent.inventory)

        eq_arr = np.asarray(equity_curve, dtype=np.float64)
        returns = np.diff(eq_arr)
        ret_std = float(np.std(returns))
        sharpe = float((np.mean(returns) / ret_std) * math.sqrt(steps)) if ret_std > 1e-9 else 0.0

        running_max = np.maximum.accumulate(eq_arr)
        max_dd = float(np.max(running_max - eq_arr))

        inv_arr = np.asarray(inventories, dtype=np.float64)
        inv_rms = float(np.sqrt(np.mean(inv_arr ** 2)))
        max_abs_inv = float(np.max(np.abs(inv_arr)))

        final_mid = float(mid_path[steps - 1])
        total_pnl = agent.equity(final_mid)
        unrealized_pnl = agent.inventory * final_mid
        realized_pnl = agent.cash + agent.realized_rebates

        lat_arr = np.asarray(latencies_us, dtype=np.float64)

        return SimulationMetrics(
            agent_name=agent.name,
            regime=regime,
            total_pnl=round(total_pnl, 4),
            realized_pnl=round(realized_pnl, 4),
            unrealized_pnl=round(unrealized_pnl, 4),
            sharpe_ratio=round(sharpe, 3),
            max_drawdown=round(max_dd, 4),
            inventory_rms=round(inv_rms, 3),
            max_abs_inventory=round(max_abs_inv, 3),
            fill_count=fill_count,
            toxic_fill_count=toxic_fill_count,
            avg_spread_bps=round(float(np.mean(spreads_bps)), 2),
            latency_p50_us=round(float(np.percentile(lat_arr, 50)), 2),
            latency_p95_us=round(float(np.percentile(lat_arr, 95)), 2),
            latency_p99_us=round(float(np.percentile(lat_arr, 99)), 2),
            invariant_violations=invariant_violations,
        )
