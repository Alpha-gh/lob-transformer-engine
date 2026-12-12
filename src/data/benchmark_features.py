import json
import time
from pathlib import Path

import numpy as np

from src.data.fast_lob import HAS_CPP_EXT, PythonFallbackFastLOBExtractor
import fast_lob_cpp


def benchmark_feature_extraction(n_ticks: int = 10000) -> dict:
    rng = np.random.default_rng(42)
    timestamps = np.cumsum(rng.uniform(0.001, 0.05, size=n_ticks))
    mid = 100.0 + np.cumsum(rng.normal(0.0, 0.005, size=n_ticks))
    spreads = rng.uniform(0.01, 0.05, size=n_ticks)

    ask_p = np.zeros((n_ticks, 10), dtype=np.float64)
    bid_p = np.zeros((n_ticks, 10), dtype=np.float64)
    for lvl in range(10):
        ask_p[:, lvl] = mid + 0.5 * spreads + lvl * 0.01
        bid_p[:, lvl] = mid - 0.5 * spreads - lvl * 0.01
    ask_v = rng.uniform(10.0, 500.0, size=(n_ticks, 10))
    bid_v = rng.uniform(10.0, 500.0, size=(n_ticks, 10))

    # 1. Python/NumPy incremental O(1)
    py_ext = PythonFallbackFastLOBExtractor()
    for i in range(100):
        py_ext.process_tick(timestamps[i], ask_p[i], ask_v[i], bid_p[i], bid_v[i])
    py_ext.reset()

    t0 = time.perf_counter()
    for i in range(n_ticks):
        py_ext.process_tick(timestamps[i], ask_p[i], ask_v[i], bid_p[i], bid_v[i])
    py_total_s = time.perf_counter() - t0
    py_us_per_tick = (py_total_s / n_ticks) * 1e6

    # 2. C++17 pybind11 O(1)
    assert HAS_CPP_EXT, "fast_lob_cpp must be compiled for C++17 benchmark"
    cpp_ext = fast_lob_cpp.FastLOBExtractor()
    for i in range(100):
        cpp_ext.process_tick(timestamps[i], ask_p[i], ask_v[i], bid_p[i], bid_v[i])
    cpp_ext.reset()

    t0 = time.perf_counter()
    for i in range(n_ticks):
        cpp_ext.process_tick(timestamps[i], ask_p[i], ask_v[i], bid_p[i], bid_v[i])
    cpp_total_s = time.perf_counter() - t0
    cpp_us_per_tick = (cpp_total_s / n_ticks) * 1e6

    speedup = py_us_per_tick / cpp_us_per_tick
    result = {
        "n_ticks": n_ticks,
        "python_numpy_us_per_tick": float(py_us_per_tick),
        "cpp17_pybind11_us_per_tick": float(cpp_us_per_tick),
        "speedup_vs_python": float(speedup),
    }

    print(f"\n=== Single-Tick Feature Extraction Benchmark ({n_ticks:,} ticks) ===")
    print(f"Python/NumPy O(1):  {py_us_per_tick:7.2f} us/tick ({1e6 / py_us_per_tick:,.0f} ticks/s)")
    print(f"C++17 pybind11:     {cpp_us_per_tick:7.2f} us/tick ({1e6 / cpp_us_per_tick:,.0f} ticks/s)")
    print(f"Speedup:            {speedup:7.2f}x")

    bench_path = Path("results/latency_benchmark.json")
    if bench_path.exists():
        with bench_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {}
    payload["feature_extraction_benchmark"] = result
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    with bench_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Updated {bench_path} with feature_extraction_benchmark")
    return result


if __name__ == "__main__":
    benchmark_feature_extraction()
