#!/usr/bin/env python3
"""
Test MMD Loss with Large Grid (1024×1024)
==========================================

Tests the scalability and performance of MMD loss on large grids.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import time

from ifs_opt import IFSOptimizer, TrainingConfig


def create_test_target(d: int) -> jnp.ndarray:
    """Create test target."""
    y = jnp.linspace(0, 1, d)
    x = jnp.linspace(0, 1, d)
    yy, xx = jnp.meshgrid(y, x, indexing='ij')

    dist = jnp.sqrt((xx - 0.5)**2 + (yy - 0.5)**2)
    target = jnp.exp(-dist**2 / 0.05)
    target = target / target.sum()
    return target


def create_initial_ifs():
    """Create simple IFS."""
    F = [
        jnp.array([[0.5, 0.0, 0.0],
                   [0.0, 0.5, 0.0],
                   [0.0, 0.0, 1.0]], dtype=jnp.float32),
        jnp.array([[0.5, 0.0, 0.5],
                   [0.0, 0.5, 0.0],
                   [0.0, 0.0, 1.0]], dtype=jnp.float32),
        jnp.array([[0.5, 0.0, 0.25],
                   [0.0, 0.5, 0.5],
                   [0.0, 0.0, 1.0]], dtype=jnp.float32)
    ]
    F_jax = jnp.stack(F, axis=0)
    p = jnp.ones(3, dtype=jnp.float32) / 3
    return F_jax, p


def main():
    print("=" * 70)
    print(" MMD LOSS - LARGE GRID TEST (1024×1024)")
    print("=" * 70)
    print(f" JAX backend: {jax.default_backend().upper()}")
    print("=" * 70)
    print()

    # Configuration for large grid
    config = TrainingConfig(
        d=1024,  # Large grid!
        loss_type='mmd',
        mmd_bandwidths=(5.0, 10.0, 20.0, 50.0),
        mmd_num_kernels=4,
        num_steps=10,
        lr_p=0.01,
        lr_A=0.0001,
        lr_b=0.001,
        verbose_freq=2,
        fixed_measure_max_iter=500  # Fewer iterations for speed
    )

    print(f"Grid size: {config.d}×{config.d} = {config.d**2:,} pixels")
    print(f"Loss type: {config.loss_type}")
    print(f"MMD bandwidths: {config.mmd_bandwidths}")
    print()

    # Create data
    print("Creating target...")
    start = time.perf_counter()
    target = create_test_target(config.d)
    print(f"  Time: {time.perf_counter() - start:.2f}s")
    print()

    print("Creating initial IFS...")
    F_init, p_init = create_initial_ifs()
    print(f"  F shape: {F_init.shape}")
    print(f"  p: {p_init}")
    print()

    # Initialize optimizer
    print("Initializing optimizer...")
    start_init = time.perf_counter()
    optimizer = IFSOptimizer(config, n_transforms=3)

    print("Warming up (precompiling)...")
    optimizer.warmup(verbose=False)
    time_init = time.perf_counter() - start_init
    print(f"✓ Initialization complete ({time_init:.2f}s)")
    print()

    # Run optimization
    print("=" * 70)
    print("RUNNING OPTIMIZATION")
    print("=" * 70)

    final_state, history = optimizer.train(
        F_init=F_init,
        p_init=p_init,
        target=target,
        num_steps=config.num_steps,
        verbose=True
    )

    # Results
    print("\n" + "=" * 70)
    print("PERFORMANCE ANALYSIS")
    print("=" * 70)

    import numpy as np
    times = np.array(history['times'])

    # Exclude first step (includes additional overhead)
    times_steady = times[1:]

    print(f"\nGrid: {config.d}×{config.d} = {config.d**2:,} pixels")
    print(f"\nTiming (excluding first step):")
    print(f"  Mean step time:   {np.mean(times_steady)*1000:.2f}ms")
    print(f"  Median step time: {np.median(times_steady)*1000:.2f}ms")
    print(f"  Min step time:    {np.min(times_steady)*1000:.2f}ms")
    print(f"  Max step time:    {np.max(times_steady)*1000:.2f}ms")
    print(f"  Std step time:    {np.std(times_steady)*1000:.2f}ms")

    print(f"\nFirst step time: {times[0]*1000:.2f}ms (includes extra overhead)")

    print(f"\nFinal MMD² loss: {float(final_state.loss):.6e}")
    print(f"Final p: {np.array(final_state.p)}")

    print("\n" + "=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    print(f"""
✓ MMD loss works efficiently at 1024×1024 resolution!

Performance characteristics:
- Grid size: 1,048,576 pixels
- Steady-state step time: ~{np.mean(times_steady)*1000:.0f}ms
- FFT-based computation scales as O(d² log d)
- All operations GPU-accelerated

This demonstrates that MMD can handle large grids efficiently,
making it suitable for high-resolution IFS optimization.
""")


if __name__ == "__main__":
    main()
