# Yubi Engineering Campus Challenge — Problem 3: Adversarial Market-Making Agent

An automated, toxicity-aware market-making agent (**Avellaneda-Stoikov + Microstructure Toxicity Shield + Hard Risk Invariants**) engineered to quote profitably while resisting adverse selection, informed snipers, flash crashes, and one-sided sweeps.

## Architecture & Execution Flow

```text
MarketState + OrderFlowEvent[]
        │
        ▼
MicrostructureEstimator (src/toxicity.py)
  ├─ EWMA Volatility (σ̂) & Jump Z-Score
  ├─ Order-Flow Imbalance (OFI) & VPIN Toxicity ∈ [0, 1]
  └─ One-Sided Fill Streak Detector
        │
        ▼
AdversarialMarketMaker (src/agent.py)
  ├─ Avellaneda-Stoikov Reservation Price + Toxic Drift Shift
  ├─ Toxicity-Scaled Spread + Asymmetric Side Widening
  ├─ Inventory Headroom Tapering & Side-Pull Gate
  └─ Hard Invariants (bid < ask, |q| ≤ Q_max, Drawdown Cooldown)
        │
        ▼
AdversarialMarketSimulator & Benchmark (src/simulator.py, src/benchmark.py)
```

## Repository Structure

```text
yubi-project/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── pyproject.toml
├── Makefile
├── src/
│   ├── __init__.py
│   ├── config.py        # Immutable agent & simulator parameters
│   ├── types.py         # OrderFlowEvent, MarketState, Quote, Fill, SimulationMetrics
│   ├── toxicity.py      # Online volatility, OFI, VPIN, and composite toxicity estimator
│   ├── agent.py         # AdversarialMarketMaker & NaiveSymmetricMarketMaker baseline
│   ├── simulator.py     # Multi-regime adversarial order-flow simulator
│   ├── benchmark.py     # Paired out-of-sample regime benchmark
│   └── main.py          # End-to-end CLI entrypoint
└── tests/
    ├── test_invariants.py       # Non-negotiable safety & accounting invariants
    ├── test_adversarial.py      # Toxic sniper, sweep, and flash-crash resilience
    ├── test_fuzz_invariants.py  # 5,000-tick randomized property-based fuzz tests
    └── test_benchmarks.py       # End-to-end performance & latency regression checks
```

## Invariant-to-Test Traceability

| Guaranteed Invariant | Enforcement Mechanism | Verification Test |
| :--- | :--- | :--- |
| `bid_price < ask_price` (no crossed quotes) | Floor/ceil tick snapping + strict post-condition | `tests/test_invariants.py::test_never_crossed_quotes_across_extreme_inventories` |
| `|inventory| <= Q_max` | `_floor_6` size truncation + headroom clamping | `tests/test_invariants.py::test_hard_inventory_cap_enforcement` |
| Fail-safe on `NaN`/`Inf`/non-positive feed | Early validation returning `halted=True, size=0` | `tests/test_invariants.py::test_corrupted_market_feed_fails_safe` |
| Drawdown circuit breaker | `max_drawdown_limit` cooldown + peak reset | `tests/test_invariants.py::test_drawdown_circuit_breaker_triggers_cooldown` |
| Multi-tick-size randomized safety | 5,000 randomized ticks (`0.001`–`1.0` tick sizes) | `tests/test_fuzz_invariants.py::test_5000_randomized_ticks_across_tick_sizes` |

## One-Command Execution

### Local Python (≤ 8 seconds)
```bash
python -m src.main
python -m src.main --json   # Machine-readable JSON output
```

### Docker (Reproducible Container)
```bash
docker build -t yubi-mm-agent . && docker run --rm yubi-mm-agent
```

### Automated Test Suite
```bash
python -m unittest discover -s tests -v
```
"# yubi-challenge-3-market-maker" 
