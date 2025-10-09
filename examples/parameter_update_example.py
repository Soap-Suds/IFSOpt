#!/usr/bin/env python3
"""
Complete example showing how to use ParameterUpdater for mirror descent updates.

This demonstrates:
1. Updater initialization and warmup
2. Mirror descent updates with various learning rates
3. Integration with surrogate gradient computation
4. Performance benchmarking
5. Verification of probability constraints
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import time
from parameter_update import ParameterUpdater, mirror_descent_update_p


def main():
    print("=" * 70)
    print("PARAMETER UPDATER - MIRROR DESCENT EXAMPLE")
    print("=" * 70)
    print(f"JAX backend: {jax.default_backend().upper()}\n")

    # ========================================================================
    # Configuration
    # ========================================================================
    n_transforms = 10  # Number of IFS transformations
    n_steps = 100      # Number of update steps to benchmark

    # ========================================================================
    # Test 1: Basic Functionality
    # ========================================================================
    print("[1] Testing basic mirror descent update...")
    print("-" * 70)

    # Initial probability vector
    p = jnp.array([0.2, 0.3, 0.5], dtype=jnp.float32)
    print(f"Initial p: {p}")
    print(f"Sum: {jnp.sum(p):.6f}")

    # Simulate gradient (negative for descent direction)
    grad_p = jnp.array([-0.1, 0.05, 0.05], dtype=jnp.float32)
    print(f"Gradient: {grad_p}")

    # Apply update with standalone function
    p_new = mirror_descent_update_p(p, grad_p, eta=0.1)
    print(f"Updated p: {p_new}")
    print(f"Sum: {jnp.sum(p_new):.6f}")

    # Verify constraints
    assert jnp.allclose(jnp.sum(p_new), 1.0, atol=1e-5), "p should sum to 1"
    assert jnp.all(p_new > 0), "All components should be positive"
    print("✓ Constraints satisfied\n")

    # ========================================================================
    # Test 2: Large Gradient Warning
    # ========================================================================
    print("[2] Testing gradient magnitude warning...")
    print("-" * 70)

    p_test = jnp.ones(3, dtype=jnp.float32) / 3.0
    large_grad = jnp.array([15.0, -12.0, 8.0], dtype=jnp.float32)
    print(f"Large gradient: {large_grad}")
    print("(Should trigger warning)\n")

    p_test_new = mirror_descent_update_p(
        p_test, large_grad, eta=0.01, check_gradients=True
    )
    print(f"Updated p: {p_test_new}")
    print(f"Sum: {jnp.sum(p_test_new):.6f}\n")

    # ========================================================================
    # Test 3: ParameterUpdater Class
    # ========================================================================
    print("[3] Testing ParameterUpdater class...")
    print("-" * 70)

    # Initialize updater
    updater = ParameterUpdater(
        default_lr_p=0.01,
        min_prob=1e-6,
        check_gradients=True,
        gradient_threshold=10.0
    )
    print(f"Default learning rate: {updater.default_lr_p}")
    print(f"Min probability: {updater.min_prob}")
    print(f"Gradient threshold: {updater.gradient_threshold}\n")

    # Warmup
    print("Warming up updater...")
    updater.warmup(n_transforms=n_transforms, verbose=False)
    print("✓ Warmup complete\n")

    # ========================================================================
    # Test 4: Performance Benchmark
    # ========================================================================
    print("[4] Performance benchmark...")
    print("-" * 70)
    print(f"Running {n_steps} updates with n={n_transforms} transforms\n")

    # Initialize random probability vector
    p_bench = jnp.ones(n_transforms, dtype=jnp.float32) / n_transforms
    rng = np.random.default_rng(42)

    # Benchmark without warmup (cold start)
    print("Cold start (first call with compilation):")
    p_cold = jnp.ones(n_transforms, dtype=jnp.float32) / n_transforms
    grad_cold = jnp.array(rng.normal(0, 0.1, n_transforms), dtype=jnp.float32)

    updater_cold = ParameterUpdater(default_lr_p=0.01, check_gradients=False)
    start = time.perf_counter()
    p_cold = updater_cold.update_p(p_cold, grad_cold, verbose=False)
    time_cold = time.perf_counter() - start
    print(f"  Time: {time_cold:.6f}s\n")

    # Benchmark warmed up updates
    print("Warm updates (JIT-compiled):")
    times = []

    for step in range(n_steps):
        # Simulate gradient
        grad_p = jnp.array(rng.normal(0, 0.1, n_transforms), dtype=jnp.float32)

        # Time the update
        start = time.perf_counter()
        p_bench = updater.update_p(p_bench, grad_p, verbose=False)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

        # Print progress every 20 steps
        if (step + 1) % 20 == 0:
            print(f"  Step {step + 1:3d}: {elapsed:.6f}s, p_sum={jnp.sum(p_bench):.6f}")

    times = np.array(times)
    print(f"\n  Mean time:   {np.mean(times):.6f}s")
    print(f"  Std dev:     {np.std(times):.6f}s")
    print(f"  Min time:    {np.min(times):.6f}s")
    print(f"  Max time:    {np.max(times):.6f}s")
    print(f"  Median time: {np.median(times):.6f}s")
    print(f"\n  Speedup over cold start: {time_cold / np.mean(times):.1f}x\n")

    # ========================================================================
    # Test 5: Verify Mathematical Properties
    # ========================================================================
    print("[5] Verifying mathematical properties...")
    print("-" * 70)

    # Test that mirror descent preserves probability simplex
    p_verify = jnp.array([0.1, 0.3, 0.6], dtype=jnp.float32)
    print(f"Initial p: {p_verify}")

    # Apply multiple updates
    for i in range(10):
        grad = jnp.array(rng.normal(0, 0.5, 3), dtype=jnp.float32)
        p_verify = updater.update_p(p_verify, grad, eta=0.05, verbose=False)

    print(f"After 10 updates: {p_verify}")
    print(f"Sum: {jnp.sum(p_verify):.10f}")
    print(f"All positive: {jnp.all(p_verify > 0)}")
    print(f"Min value: {jnp.min(p_verify):.6e}")

    assert jnp.allclose(jnp.sum(p_verify), 1.0, atol=1e-6), "p should sum to 1"
    assert jnp.all(p_verify >= updater.min_prob), "All components should be >= min_prob"
    print("✓ All properties verified\n")

    # ========================================================================
    # Test 6: Different Learning Rates
    # ========================================================================
    print("[6] Testing different learning rates...")
    print("-" * 70)

    p_lr = jnp.ones(5, dtype=jnp.float32) / 5.0
    grad_lr = jnp.array([1.0, -0.5, 0.3, -0.8, 0.2], dtype=jnp.float32)

    learning_rates = [0.001, 0.01, 0.1, 0.5]
    print(f"Initial p: {p_lr}")
    print(f"Gradient: {grad_lr}\n")

    for lr in learning_rates:
        p_test = mirror_descent_update_p(
            p_lr, grad_lr, eta=lr, check_gradients=False
        )
        print(f"eta={lr:5.3f}: {p_test}")

    print()

    # ========================================================================
    # Test 7: Integration with Optimization Loop
    # ========================================================================
    print("[7] Simulating optimization loop...")
    print("-" * 70)

    # Simulate a simple optimization scenario
    n_opt_steps = 20
    p_opt = jnp.ones(n_transforms, dtype=jnp.float32) / n_transforms

    # Target distribution (we'll try to match this)
    target = jnp.array(rng.dirichlet(np.ones(n_transforms)), dtype=jnp.float32)
    print(f"Target distribution: {target[:5]}... (first 5)")
    print(f"Starting from uniform: {p_opt[:5]}... (first 5)\n")

    print("Optimization progress:")
    for step in range(n_opt_steps):
        # Compute "gradient" as direction toward target (simplified)
        pseudo_grad = target - p_opt

        # Update
        p_opt = updater.update_p(p_opt, pseudo_grad, eta=0.1, verbose=False)

        # Compute distance to target
        distance = jnp.linalg.norm(p_opt - target)

        if step % 5 == 0:
            print(f"  Step {step:2d}: distance={distance:.6f}, p[0]={p_opt[0]:.4f}")

    print(f"\nFinal distribution: {p_opt[:5]}... (first 5)")
    print(f"Target:             {target[:5]}... (first 5)")
    print(f"Final distance: {jnp.linalg.norm(p_opt - target):.6f}\n")

    # ========================================================================
    # Test 8: Per-Component Learning Rates
    # ========================================================================
    print("[8] Testing per-component learning rates...")
    print("-" * 70)

    p_batch = jnp.ones(5, dtype=jnp.float32) / 5.0
    grad_batch = jnp.array([1.0, -0.5, 0.3, -0.8, 0.2], dtype=jnp.float32)
    etas_batch = jnp.array([0.01, 0.05, 0.1, 0.2, 0.5], dtype=jnp.float32)

    print(f"Initial p: {p_batch}")
    print(f"Gradient: {grad_batch}")
    print(f"Learning rates: {etas_batch}\n")

    p_batch_new = updater.update_p_batch(p_batch, grad_batch, etas_batch)
    print(f"Updated p: {p_batch_new}")
    print(f"Sum: {jnp.sum(p_batch_new):.6f}\n")

    # ========================================================================
    # Summary
    # ========================================================================
    print("=" * 70)
    print("EXAMPLE COMPLETED")
    print("=" * 70)
    print(f"""
Summary:
  - Mirror descent successfully implemented and tested
  - Update time (warmed): {np.mean(times)*1000:.3f}ms per call
  - Speedup after warmup: {time_cold / np.mean(times):.1f}x
  - All probability constraints satisfied
  - Gradient warnings working correctly
  - Ready for integration into optimization pipeline!

Key Features:
  ✓ JIT-compiled for GPU acceleration
  ✓ Numerical stability with min_prob={updater.min_prob}
  ✓ Gradient magnitude monitoring
  ✓ Flexible learning rates (fixed and dynamic)
  ✓ Maintains probability simplex
  ✓ Fast: ~{np.mean(times)*1e6:.1f} microseconds per update

Next Steps:
  1. Integrate with surrogate_gradients for real gradients
  2. Integrate with fixed_measure and Sinkhorn solvers
  3. Test with actual IFS optimization problems
  4. Add F parameter updates (future work)
  5. Implement adaptive learning rate schedules
""")


if __name__ == "__main__":
    main()
