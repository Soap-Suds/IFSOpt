#!/usr/bin/env python3
"""
Focused performance benchmark for parameter updates.

This script specifically measures the speed of mirror descent updates
under different conditions.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import time
from parameter_update import ParameterUpdater


def benchmark_update_speed(n_transforms_list=[3, 10, 50, 100], n_iterations=1000):
    """Benchmark update speed for different problem sizes."""
    print("=" * 70)
    print("PARAMETER UPDATE PERFORMANCE BENCHMARK")
    print("=" * 70)
    print(f"JAX backend: {jax.default_backend().upper()}")
    print(f"Number of iterations per benchmark: {n_iterations}\n")

    results = []

    for n in n_transforms_list:
        print(f"Benchmarking n={n} transforms...")
        print("-" * 70)

        # Initialize updater
        updater = ParameterUpdater(
            default_lr_p=0.01,
            check_gradients=False  # Disable for pure speed test
        )

        # Warmup
        updater.warmup(n_transforms=n, verbose=False)

        # Initialize data
        p = jnp.ones(n, dtype=jnp.float32) / n
        rng = np.random.default_rng(42)

        # Warm up GPU
        for _ in range(10):
            grad = jnp.array(rng.normal(0, 0.1, n), dtype=jnp.float32)
            p = updater.update_p(p, grad, verbose=False)

        # Benchmark
        times = []
        p = jnp.ones(n, dtype=jnp.float32) / n  # Reset

        for _ in range(n_iterations):
            grad = jnp.array(rng.normal(0, 0.1, n), dtype=jnp.float32)

            start = time.perf_counter()
            p = updater.update_p(p, grad, verbose=False)
            elapsed = time.perf_counter() - start

            times.append(elapsed)

        times = np.array(times)
        mean_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)

        print(f"  Mean: {mean_time*1e6:.2f} µs  ±  {std_time*1e6:.2f} µs")
        print(f"  Min:  {min_time*1e6:.2f} µs")
        print(f"  Throughput: {1.0/mean_time:.0f} updates/second")
        print()

        results.append({
            'n': n,
            'mean_us': mean_time * 1e6,
            'std_us': std_time * 1e6,
            'min_us': min_time * 1e6,
            'throughput': 1.0 / mean_time
        })

    # Summary table
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'n':>6} | {'Mean (µs)':>12} | {'Std (µs)':>12} | {'Throughput (Hz)':>18}")
    print("-" * 70)
    for r in results:
        print(f"{r['n']:>6} | {r['mean_us']:>12.2f} | {r['std_us']:>12.2f} | {r['throughput']:>18.0f}")
    print()

    # Performance scaling analysis
    print("Scaling Analysis:")
    base_n = results[0]['n']
    base_time = results[0]['mean_us']
    print(f"  Baseline: n={base_n}, time={base_time:.2f} µs")
    print()
    for r in results[1:]:
        ratio = r['n'] / base_n
        time_ratio = r['mean_us'] / base_time
        efficiency = ratio / time_ratio if time_ratio > 0 else 0
        print(f"  n={r['n']:>3}: {ratio:.1f}x larger, {time_ratio:.2f}x slower (efficiency: {efficiency:.2f})")
    print()


def benchmark_with_gradient_checking(n_transforms=10, n_iterations=500):
    """Measure overhead of gradient checking."""
    print("=" * 70)
    print("GRADIENT CHECKING OVERHEAD BENCHMARK")
    print("=" * 70)
    print(f"n={n_transforms} transforms, {n_iterations} iterations\n")

    rng = np.random.default_rng(42)
    p_init = jnp.ones(n_transforms, dtype=jnp.float32) / n_transforms

    # Benchmark WITHOUT gradient checking
    print("Without gradient checking:")
    updater_no_check = ParameterUpdater(check_gradients=False)
    updater_no_check.warmup(n_transforms=n_transforms, verbose=False)

    p = p_init
    times_no_check = []
    for _ in range(n_iterations):
        grad = jnp.array(rng.normal(0, 0.1, n_transforms), dtype=jnp.float32)
        start = time.perf_counter()
        p = updater_no_check.update_p(p, grad, verbose=False)
        times_no_check.append(time.perf_counter() - start)

    mean_no_check = np.mean(times_no_check) * 1e6
    print(f"  Mean: {mean_no_check:.2f} µs\n")

    # Benchmark WITH gradient checking
    print("With gradient checking:")
    updater_check = ParameterUpdater(check_gradients=True, gradient_threshold=100.0)
    updater_check.warmup(n_transforms=n_transforms, verbose=False)

    p = p_init
    times_check = []
    for _ in range(n_iterations):
        grad = jnp.array(rng.normal(0, 0.1, n_transforms), dtype=jnp.float32)
        start = time.perf_counter()
        p = updater_check.update_p(p, grad, verbose=False)
        times_check.append(time.perf_counter() - start)

    mean_check = np.mean(times_check) * 1e6
    print(f"  Mean: {mean_check:.2f} µs\n")

    overhead = mean_check - mean_no_check
    overhead_pct = (overhead / mean_no_check) * 100
    print(f"Overhead: {overhead:.2f} µs ({overhead_pct:.1f}%)")
    print()


def main():
    # Main performance benchmark
    benchmark_update_speed(
        n_transforms_list=[3, 10, 50, 100],
        n_iterations=1000
    )

    # Gradient checking overhead
    benchmark_with_gradient_checking(
        n_transforms=10,
        n_iterations=500
    )

    print("=" * 70)
    print("BENCHMARK COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
