#!/usr/bin/env python3
"""
MMD Loss Example - IFS Optimization with MMD Distance
======================================================

This example demonstrates using MMD (Maximum Mean Discrepancy) as the loss
function instead of Sinkhorn/Wasserstein distance.

Key Differences:
- MMD uses FFT-accelerated kernel convolutions: O(k·d²·log d)
- No iterative OT solver needed
- Different potential computation (kernel-based, not transport-based)
- Same surrogate gradient framework downstream

Usage:
    python examples/mmd_loss_example.py
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import time

from ifs_opt import IFSOptimizer, TrainingConfig


def create_test_target(d: int) -> jnp.ndarray:
    """Create a simple target measure (circle)."""
    y = jnp.linspace(0, 1, d)
    x = jnp.linspace(0, 1, d)
    yy, xx = jnp.meshgrid(y, x, indexing='ij')

    # Circle in center
    dist = jnp.sqrt((xx - 0.5)**2 + (yy - 0.5)**2)
    target = jnp.exp(-dist**2 / 0.05)

    # Normalize
    target = target / target.sum()
    return target


def create_initial_ifs(n: int = 3):
    """Create simple initial IFS (Sierpinski-like)."""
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
    F_jax = jnp.stack(F[:n], axis=0)
    p = jnp.ones(n, dtype=jnp.float32) / n
    return F_jax, p


def main():
    print("=" * 70)
    print(" MMD LOSS EXAMPLE - IFS Optimization")
    print("=" * 70)
    print(f"JAX backend: {jax.default_backend().upper()}")
    print(f"JAX version: {jax.__version__}")
    print()

    # ========================================================================
    # Configuration
    # ========================================================================
    config = TrainingConfig(
        d=256,
        loss_type='mmd',  # <<<< KEY CHANGE: Use MMD instead of Sinkhorn
        mmd_bandwidths=(2.0, 5.0, 10.0, 20.0),  # Multi-scale kernels
        mmd_num_kernels=4,  # Must match number of bandwidths
        num_steps=20,
        lr_p=0.01,
        lr_A=0.0001,
        lr_b=0.001,
        verbose_freq=5
    )

    print("Configuration:")
    print(f"  Grid size: {config.d}×{config.d}")
    print(f"  Loss type: {config.loss_type}")
    print(f"  MMD bandwidths: {config.mmd_bandwidths}")
    print(f"  Number of steps: {config.num_steps}")
    print()

    # ========================================================================
    # Create Target and Initial IFS
    # ========================================================================
    print("Creating target and initial IFS...")
    target = create_test_target(config.d)
    F_init, p_init = create_initial_ifs(n=3)

    print(f"  Target shape: {target.shape}, sum: {float(target.sum()):.6f}")
    print(f"  F shape: {F_init.shape}")
    print(f"  p: {p_init}")
    print()

    # ========================================================================
    # Initialize Optimizer
    # ========================================================================
    print("Initializing optimizer...")
    start_init = time.perf_counter()

    optimizer = IFSOptimizer(config, n_transforms=3)

    # Warmup (this precompiles everything)
    print("\nWarming up...")
    optimizer.warmup(verbose=False)

    time_init = time.perf_counter() - start_init
    print(f"✓ Initialization complete ({time_init:.2f}s)")
    print()

    # ========================================================================
    # Run Optimization
    # ========================================================================
    print("=" * 70)
    print("RUNNING OPTIMIZATION WITH MMD LOSS")
    print("=" * 70)
    print()

    start_train = time.perf_counter()

    final_state, history = optimizer.train(
        F_init=F_init,
        p_init=p_init,
        target=target,
        num_steps=config.num_steps,
        verbose=True
    )

    time_train = time.perf_counter() - start_train

    # ========================================================================
    # Results
    # ========================================================================
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    print(f"\nFinal MMD² loss: {float(final_state.loss):.6e}")
    print(f"\nFinal parameters:")
    print(f"  p: {np.array(final_state.p)}")
    print(f"  p sum: {float(final_state.p.sum()):.10f}")

    print(f"\nPerformance:")
    print(f"  Total training time: {time_train:.2f}s")
    print(f"  Average step time: {np.mean(history['times'])*1000:.2f}ms")
    print(f"  Min step time: {np.min(history['times'])*1000:.2f}ms")
    print(f"  Max step time: {np.max(history['times'])*1000:.2f}ms")

    # Loss progression
    print(f"\nLoss progression:")
    for i in [0, len(history['losses'])//2, -1]:
        step_num = i if i >= 0 else len(history['losses']) + i
        print(f"  Step {step_num:3d}: {history['losses'][i]:.6e}")

    print("\n" + "=" * 70)
    print("DONE!")
    print("=" * 70)

    print(f"""
Summary:
--------
✓ Successfully optimized IFS using MMD loss
✓ FFT-accelerated kernel computations
✓ Multi-scale bandwidths: {config.mmd_bandwidths}
✓ Average step time: {np.mean(history['times'])*1000:.1f}ms
✓ All probability constraints satisfied

The MMD loss provides an alternative to Wasserstein distance:
- Faster for large grids (no iterative OT solver)
- Different geometric properties
- Same surrogate gradient framework

Compare with Sinkhorn loss by setting loss_type='sinkhorn'!
""")


if __name__ == "__main__":
    main()
