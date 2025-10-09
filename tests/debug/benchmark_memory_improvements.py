#!/usr/bin/env python3
"""
Memory Benchmark: Before vs After Memory Optimizations
=======================================================

This script benchmarks memory usage and performance improvements from:
1. JIT-compiled gradient field computation
2. Memory management utilities
3. Explicit device synchronization

Tests with smaller scale (d=128, steps=1000) for quick validation.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import time
import gc
import psutil
import os

# Import from new structure
from optimizer.fixed_measure import FixedMeasureSolver
from optimizer.surrogate_gradients import SurrogateGradientSolver
from optimizer.parameter_update import ParameterUpdater
from MMD.src.mmd import (
    create_multiscale_kernel_ffts,
    compute_mmd_loss_and_potential,
    compute_gradient_field_from_potential
)
from optimizer.memory_utils import optimize_memory_for_loop


def get_memory_mb():
    """Get current process memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def create_simple_ifs(key, n=3):
    """Create a simple IFS for testing."""
    keys = jax.random.split(key, n)
    F_list = []

    for i in range(n):
        scale = 0.3
        angle = (2 * jnp.pi * i) / n

        cos_a = jnp.cos(angle) * scale
        sin_a = jnp.sin(angle) * scale

        tx = 0.3 + 0.2 * i
        ty = 0.3 + 0.2 * i

        F = jnp.array([
            [cos_a, -sin_a, tx],
            [sin_a, cos_a, ty],
            [0.0, 0.0, 1.0]
        ], dtype=jnp.float32)
        F_list.append(F)

    F = jnp.stack(F_list, axis=0)
    p = jnp.ones(n, dtype=jnp.float32) / n

    return F, p


def benchmark_old_version(d, n_transforms, num_steps, bandwidths):
    """Benchmark the OLD version (without optimizations)."""
    print("\n" + "="*80)
    print("BENCHMARK: OLD VERSION (Non-JIT gradient, no memory management)")
    print("="*80)

    # Setup
    key = jax.random.PRNGKey(42)
    key, subkey1, subkey2 = jax.random.split(key, 3)

    F_target, p_target = create_simple_ifs(subkey1, n=n_transforms)
    F_init, p_init = create_simple_ifs(subkey2, n=n_transforms)

    # Initialize solvers
    fixed_solver = FixedMeasureSolver(d=d, eps=1e-6)
    fixed_solver.warmup(n_transforms=n_transforms, verbose=False)

    grad_solver = SurrogateGradientSolver(d=d)
    grad_solver.warmup(n_transforms=n_transforms, verbose=False)

    updater = ParameterUpdater(d=d, default_lr_p=0.01, default_lr_A=0.0001,
                               default_lr_b=0.001, check_gradients=False)
    updater.warmup(n_transforms=n_transforms, verbose=False)

    # Create target
    target = fixed_solver.solve(F=[F_target[i] for i in range(n_transforms)],
                                p=p_target, verbose=False)

    # Create kernels
    kernel_ffts = create_multiscale_kernel_ffts(d, bandwidths)

    # Force garbage collection before test
    gc.collect()
    jax.clear_caches()

    # Measure initial memory
    mem_start = get_memory_mb()
    print(f"\nInitial memory: {mem_start:.2f} MB")

    # Run optimization loop (OLD VERSION)
    F = F_init
    p = p_init

    times = []
    mem_samples = []

    start_time = time.perf_counter()

    for step in range(num_steps):
        step_start = time.perf_counter()

        # Compute current measure
        rho_F = fixed_solver.solve(F=[F[i] for i in range(n_transforms)],
                                   p=p, verbose=False)

        # Compute MMD loss and potential
        loss, phi = compute_mmd_loss_and_potential(rho_F, target, kernel_ffts,
                                                   len(bandwidths))

        # OLD: Non-JIT gradient computation (MEMORY LEAK!)
        T = jnp.stack(jnp.gradient(phi), axis=0)

        # Compute surrogate gradients
        grad_F = grad_solver.compute_F_gradients(F, p, T, rho_F, verbose=False)
        grad_p = grad_solver.compute_p_gradient(F, rho_F, phi, verbose=False)

        # Update parameters
        F = updater.update_F(F, -grad_F, verbose=False)
        p = updater.update_p(p, -grad_p, verbose=False)

        step_time = time.perf_counter() - step_start
        times.append(step_time)

        # Sample memory every 50 steps
        if step % 50 == 0:
            mem_samples.append(get_memory_mb())
            if step % 200 == 0:
                print(f"  Step {step:4d}: Loss={float(loss):.6e}, "
                      f"Time={step_time*1000:.2f}ms, Mem={mem_samples[-1]:.2f}MB")

    total_time = time.perf_counter() - start_time
    mem_end = get_memory_mb()

    # Results
    print(f"\n{'─'*80}")
    print("RESULTS (OLD VERSION):")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Avg step time: {np.mean(times)*1000:.2f}ms")
    print(f"  Memory start: {mem_start:.2f} MB")
    print(f"  Memory end: {mem_end:.2f} MB")
    print(f"  Memory increase: {mem_end - mem_start:.2f} MB")
    print(f"  Peak memory sampled: {max(mem_samples):.2f} MB")
    print(f"  Memory trend: {(max(mem_samples) - min(mem_samples)):.2f} MB growth")

    return {
        'total_time': total_time,
        'avg_step_time': np.mean(times),
        'mem_start': mem_start,
        'mem_end': mem_end,
        'mem_increase': mem_end - mem_start,
        'mem_peak': max(mem_samples),
        'mem_growth': max(mem_samples) - min(mem_samples)
    }


def benchmark_new_version(d, n_transforms, num_steps, bandwidths):
    """Benchmark the NEW version (with optimizations)."""
    print("\n" + "="*80)
    print("BENCHMARK: NEW VERSION (JIT gradient + memory management)")
    print("="*80)

    # Setup
    key = jax.random.PRNGKey(42)
    key, subkey1, subkey2 = jax.random.split(key, 3)

    F_target, p_target = create_simple_ifs(subkey1, n=n_transforms)
    F_init, p_init = create_simple_ifs(subkey2, n=n_transforms)

    # Initialize solvers
    fixed_solver = FixedMeasureSolver(d=d, eps=1e-6)
    fixed_solver.warmup(n_transforms=n_transforms, verbose=False)

    grad_solver = SurrogateGradientSolver(d=d)
    grad_solver.warmup(n_transforms=n_transforms, verbose=False)

    updater = ParameterUpdater(d=d, default_lr_p=0.01, default_lr_A=0.0001,
                               default_lr_b=0.001, check_gradients=False)
    updater.warmup(n_transforms=n_transforms, verbose=False)

    # Create target
    target = fixed_solver.solve(F=[F_target[i] for i in range(n_transforms)],
                                p=p_target, verbose=False)

    # Create kernels
    kernel_ffts = create_multiscale_kernel_ffts(d, bandwidths)

    # Force garbage collection before test
    gc.collect()
    jax.clear_caches()

    # Measure initial memory
    mem_start = get_memory_mb()
    print(f"\nInitial memory: {mem_start:.2f} MB")

    # Run optimization loop (NEW VERSION)
    F = F_init
    p = p_init

    times = []
    mem_samples = []

    start_time = time.perf_counter()

    for step in range(num_steps):
        step_start = time.perf_counter()

        # Compute current measure
        rho_F = fixed_solver.solve(F=[F[i] for i in range(n_transforms)],
                                   p=p, verbose=False)

        # Compute MMD loss and potential
        loss, phi = compute_mmd_loss_and_potential(rho_F, target, kernel_ffts,
                                                   len(bandwidths))

        # NEW: JIT-compiled gradient computation
        T = compute_gradient_field_from_potential(phi)
        T.block_until_ready()

        # Compute surrogate gradients
        grad_F = grad_solver.compute_F_gradients(F, p, T, rho_F, verbose=False)
        grad_p = grad_solver.compute_p_gradient(F, rho_F, phi, verbose=False)

        # Update parameters
        F = updater.update_F(F, -grad_F, verbose=False)
        p = updater.update_p(p, -grad_p, verbose=False)

        # NEW: Explicit device sync
        F.block_until_ready()
        p.block_until_ready()

        step_time = time.perf_counter() - step_start
        times.append(step_time)

        # NEW: Memory management
        optimize_memory_for_loop(step, sync_freq=10, gc_freq=100)

        # Sample memory every 50 steps
        if step % 50 == 0:
            mem_samples.append(get_memory_mb())
            if step % 200 == 0:
                print(f"  Step {step:4d}: Loss={float(loss):.6e}, "
                      f"Time={step_time*1000:.2f}ms, Mem={mem_samples[-1]:.2f}MB")

    total_time = time.perf_counter() - start_time
    mem_end = get_memory_mb()

    # Results
    print(f"\n{'─'*80}")
    print("RESULTS (NEW VERSION):")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Avg step time: {np.mean(times)*1000:.2f}ms")
    print(f"  Memory start: {mem_start:.2f} MB")
    print(f"  Memory end: {mem_end:.2f} MB")
    print(f"  Memory increase: {mem_end - mem_start:.2f} MB")
    print(f"  Peak memory sampled: {max(mem_samples):.2f} MB")
    print(f"  Memory trend: {(max(mem_samples) - min(mem_samples)):.2f} MB growth")

    return {
        'total_time': total_time,
        'avg_step_time': np.mean(times),
        'mem_start': mem_start,
        'mem_end': mem_end,
        'mem_increase': mem_end - mem_start,
        'mem_peak': max(mem_samples),
        'mem_growth': max(mem_samples) - min(mem_samples)
    }


def main():
    print("="*80)
    print(" MEMORY BENCHMARK: BEFORE vs AFTER OPTIMIZATIONS")
    print("="*80)
    print(f" JAX backend: {jax.default_backend().upper()}")
    print(f" JAX version: {jax.__version__}")
    print("="*80)

    # Test configuration (smaller for quick validation)
    d = 128
    n_transforms = 3
    num_steps = 1000
    bandwidths = (2.0, 5.0, 10.0)

    print(f"\nConfiguration:")
    print(f"  Grid size: {d}×{d}")
    print(f"  Transforms: {n_transforms}")
    print(f"  Steps: {num_steps}")
    print(f"  Bandwidths: {bandwidths}")

    # Run benchmarks
    old_results = benchmark_old_version(d, n_transforms, num_steps, bandwidths)

    # Clear everything between tests
    print("\n" + "="*80)
    print("Clearing caches between tests...")
    gc.collect()
    jax.clear_caches()
    time.sleep(2)

    new_results = benchmark_new_version(d, n_transforms, num_steps, bandwidths)

    # Comparison
    print("\n" + "="*80)
    print(" COMPARISON: IMPROVEMENTS")
    print("="*80)

    time_improvement = (old_results['avg_step_time'] - new_results['avg_step_time']) / old_results['avg_step_time'] * 100
    mem_reduction = (old_results['mem_growth'] - new_results['mem_growth']) / old_results['mem_growth'] * 100 if old_results['mem_growth'] > 0 else 0

    print(f"\nTime Performance:")
    print(f"  Old avg step time: {old_results['avg_step_time']*1000:.2f}ms")
    print(f"  New avg step time: {new_results['avg_step_time']*1000:.2f}ms")
    print(f"  Improvement: {time_improvement:+.1f}%")

    print(f"\nMemory Usage:")
    print(f"  Old memory growth: {old_results['mem_growth']:.2f} MB")
    print(f"  New memory growth: {new_results['mem_growth']:.2f} MB")
    print(f"  Reduction: {mem_reduction:+.1f}%")

    print(f"\nMemory Leak Check:")
    print(f"  Old memory increase: {old_results['mem_increase']:.2f} MB")
    print(f"  New memory increase: {new_results['mem_increase']:.2f} MB")
    print(f"  Leak reduced by: {old_results['mem_increase'] - new_results['mem_increase']:.2f} MB")

    print("\n" + "="*80)
    if new_results['mem_growth'] < old_results['mem_growth'] * 0.5:
        print(" ✓ SUCCESS: Significant memory improvement achieved!")
    else:
        print(" ⚠ PARTIAL: Some improvement, but may need more optimization")
    print("="*80)


if __name__ == "__main__":
    main()
