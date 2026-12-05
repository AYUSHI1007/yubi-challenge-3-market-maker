"""End-to-end benchmark and latency regression tests."""

import unittest

from src.benchmark import run_benchmark


class TestBenchmarkSuite(unittest.TestCase):
    def test_out_of_sample_benchmark_and_latency(self) -> None:
        results = run_benchmark(episodes=2, steps=600, base_seed=500)
        self.assertEqual(len(results), 4)
        for row in results:
            self.assertEqual(row.total_invariant_violations, 0)
            self.assertLess(row.shield_p99_latency_us, 5000.0)


if __name__ == "__main__":
    unittest.main()
