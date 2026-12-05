"""One-command CLI entrypoint for end-to-end adversarial market-making evaluation."""

import argparse
from dataclasses import asdict
import json
import sys
import time

from src.benchmark import run_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Yubi Engineering Challenge (Problem 3): Adversarial Market-Making Agent"
    )
    parser.add_argument("--episodes", type=int, default=20, help="Episodes per regime (default: 20)")
    parser.add_argument("--steps", type=int, default=1200, help="Ticks per episode (default: 1200)")
    parser.add_argument("--seed", type=int, default=100, help="Base deterministic RNG seed")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON benchmark report")
    args = parser.parse_args()

    t0 = time.perf_counter()
    results = run_benchmark(episodes=args.episodes, steps=args.steps, base_seed=args.seed)
    elapsed = time.perf_counter() - t0
    total_violations = sum(r.total_invariant_violations for r in results)

    if args.json:
        payload = {
            "episodes_per_regime": args.episodes,
            "steps_per_episode": args.steps,
            "runtime_seconds": round(elapsed, 3),
            "total_invariant_violations": total_violations,
            "regimes": [asdict(r) for r in results],
        }
        print(json.dumps(payload, indent=2))
        return 0 if total_violations == 0 else 1

    print("\n=== Yubi Adversarial Market-Making Benchmark ===")
    print(f"Episodes/regime: {args.episodes} | Steps/episode: {args.steps} | Total runtime: {elapsed:.2f}s\n")
    header = (
        f"{'Regime':<16} | {'Naive PnL':>9} | {'Shield PnL (mean±sd)':>21} | "
        f"{'Win%':>5} | {'DD (N/S)':>15} | {'Toxic (N/S)':>11} | "
        f"{'p99(us)':>7} | {'Viol':>4}"
    )
    print(header)
    print("-" * len(header))

    for row in results:
        shield_str = f"{row.shield_mean_pnl:.1f}±{row.shield_pnl_std:.1f}"
        dd_str = f"{row.naive_mean_dd:.0f}/{row.shield_mean_dd:.0f}"
        toxic_str = f"{row.naive_toxic_fills:.0f}/{row.shield_toxic_fills:.0f}"
        print(
            f"{row.regime:<16} | {row.naive_mean_pnl:>9.2f} | {shield_str:>21} | "
            f"{row.win_rate_pct:>4.0f}% | {dd_str:>15} | {toxic_str:>11} | "
            f"{row.shield_p99_latency_us:>7.2f} | {row.total_invariant_violations:>4d}"
        )

    print("\nInvariant Check:", "PASS (0 violations)" if total_violations == 0 else f"FAIL ({total_violations} violations)")
    return 0 if total_violations == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
