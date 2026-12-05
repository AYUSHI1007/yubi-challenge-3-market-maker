**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Ayushi 
**Institution & Roll Identifier:** Vellore Institute Of Technology , 23BCE10307
**GitHub Repository Link:** https://github.com/AYUSHI1007/yubi-challenge-3-market-maker 
**Target Commit Hash:** main (HEAD)  

---

### 1. Problem Definition
Automated market makers earn the bid-ask spread by providing continuous two-sided liquidity, but face **adverse selection**: informed participants ("toxic flow") snipe stale quotes immediately before directional price jumps, leaving the market maker with depreciating inventory. The objective is to engineer a deterministic, low-latency quoting agent that captures spread from uninformed flow while dynamically shielding against toxic order flow and enforcing strict risk invariants.

### 2. Solution Approach with Use Case
From a trading-desk perspective, the system operates in four continuous steps per tick:
1. **Ingest** the latest `MarketState` (mid-price, tick size) and public tape `OrderFlowEvent`s.
2. **Estimate Microstructure Regime** via online EWMA volatility, Order-Flow Imbalance (OFI), VPIN-style volume imbalance, and fill-side asymmetry.
3. **Compute Defensive Quotes** using an Avellaneda-Stoikov reservation price and spread, asymmetrically widened against detected toxic pressure.
4. **Enforce Hard Guardrails** (inventory ceilings, no-cross tick snapping, and a drawdown circuit breaker) before emitting `Quote`.

**Key Trade-Off:** We prioritize deterministic, O(1)-per-tick statistical estimators over heavyweight deep-learning inference so quoting latency stays sub-100 µs and behavior remains fully explainable and reproducible.

### 3. User Interface Design
Not applicable — this is a headless, low-latency quoting engine and simulation harness designed for automated evaluation (`python -m src.main` / `docker run`) and live tournament integration.

### 4. System Architecture & Technical Approach
The core pricing engine (`src/agent.py`, `src/toxicity.py`) combines classical stochastic control with online toxicity detection:
- **Reservation Price:** $r_t = s_t - q_t \gamma \hat{\sigma}_t^2 \tau + w_{\text{tox}} \cdot \text{toxicity}_t \cdot \text{bias}_t \cdot \hat{\sigma}_t$, skewing quotes to mean-revert inventory $q_t$ while shifting ahead of toxic directional sweeps.
- **Optimal Spread:** $\delta_t = \left(\gamma \hat{\sigma}_t^2 \tau + \frac{2}{\gamma}\ln\left(1 + \frac{\gamma}{\kappa}\right)\right)(1 + k_{\text{tox}} \cdot \text{toxicity}_t)$, further widened asymmetrically on the vulnerable side.
- **Data Structures:** Fixed-size `collections.deque` ring buffers for O(1) VPIN and fill-streak tracking, immutable `@dataclass(frozen=True)` messages, and `numpy` vectorized path generation in `src/simulator.py`.

### 5. Invariants, Concurrency & Edge Conditions
Guaranteed non-negotiable invariants verified in `tests/test_invariants.py` and `tests/test_adversarial.py`:
- **Strict Quote Ordering:** `bid_price < ask_price` on every tick, even after tick-size floor/ceil snapping.
- **Hard Inventory Ceiling ($Q_{\max}$):** Order sizes are floored to 6 decimals and clamped to remaining inventory headroom (`max_inventory ± inventory`), guaranteeing $|q_t| \le Q_{\max}$.
- **Fail-Safe Feed Handling:** Non-finite (`NaN`/`Inf`) or non-positive prices immediately halt quoting (`size = 0`).
- **Drawdown Circuit Breaker:** Exceeding `max_drawdown_limit` triggers a cooldown halt with automatic peak-equity reset upon recovery.

### 6. Empirical Benchmarks & Performance Metrics
Evaluated across 4 regimes (20 out-of-sample seeds/regime, 1,200 steps/episode, `Q_max = 100`, `base_order_size = 10`, Python 3.12, Windows x64, total runtime **7.35s**):

| Regime | Naive PnL | Shield PnL (mean ± sd) | Win Rate | Max DD (N / S) | Toxic Fills (N / S) | p99 (µs) | Violations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `normal` | 248.23 | **1679.8 ± 209.7** | 100% | 81 / **31** | 99 / **0** | 91.54 | 0 |
| `toxic_sniper` | 61.02 | **1839.5 ± 131.7** | 100% | 191 / **45** | 255 / **1** | 94.24 | 0 |
| `flash_crash` | -707.42 | **1677.3 ± 411.4** | 100% | 1081 / **197** | 216 / **2** | 79.52 | 0 |
| `one_sided_sweep` | -647.49 | **518.6 ± 226.8** | 100% | 837 / **478** | 265 / **131** | 76.59 | 0 |

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Aggressive toxicity halting (`toxicity_halt_threshold = 0.85`) eliminates nearly all sniper fills in `toxic_sniper` and `flash_crash`, at the cost of lower fill volume during sustained `one_sided_sweep` trends.
- **10× Scale Bottleneck:** At 10× tick frequency or multi-symbol fan-out, Python object allocation per tick (`Quote`, `OrderFlowEvent`) and GIL contention become the primary bottlenecks.
- **Remediation:** Port the hot path (`MicrostructureEstimator` + `AdversarialMarketMaker.quote`) to Cython/Rust with pre-allocated struct arrays and lock-free ring buffers per symbol.

### 8. AI Assistance Audit Log (Mandatory)
- **AI Tools Used:** Antigravity (Gemini) for architecture scaffolding, test generation, and refactoring.
- **Flawed Logic Diagnosed & Fixed:** During initial invariant testing, `quote.ask_size` was formatted with `round(size, 6)`, which occasionally rounded **up** by `~3e-7` past exact inventory headroom, causing `self.inventory - ask_size < -Q_max` assertion failures. Additionally, the simulator initially failed to decrement resting `bid_size`/`ask_size` across multiple fills within the same tick. **Fix:** Replaced `round(..., 6)` with floor truncation (`_floor_6`) in `src/agent.py` and tracked per-tick remaining resting quantity (`rem_bid`, `rem_ask`) in `src/simulator.py`.
