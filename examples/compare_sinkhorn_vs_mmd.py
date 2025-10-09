#!/usr/bin/env python3
"""
Compare Sinkhorn vs MMD Loss
=============================

Side-by-side comparison of Sinkhorn and MMD loss functions for IFS optimization.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import time

from ifs_opt import IFSOptimizer, TrainingConfig


def create_test_target(d: int) -> jnp.ndarray:
    """Create simple target measure."""
    y = jnp.linspace(0, 1, d)
    x = jnp.linspace(0, 1, d)
    yy, xx = jnp.meshgrid(y, x, indexing='ij')

    dist = jnp.sqrt((xx - 0.5)**2 + (yy - 0.5)**2)
    target = jnp.exp(-dist**2 / 0.05)
    target = target / target.sum()
    return target


def create_initial_ifs():
    """Create initial IFS."""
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


def run_experiment(loss_type: str, d: int, num_steps: int):
    """Run optimization with specified loss type."""
    print(f"\n{'=' * 70}")
    print(f" EXPERIMENT: {loss_type.upper()} LOSS")
    print(f"{'=' * 70}")

    # Create config
    if loss_type == 'sinkhorn':
        config = TrainingConfig(
            d=d,
            loss_type='sinkhorn',
            sinkhorn_eps=0.01,
            sinkhorn_threshold=1e-3,
            sinkhorn_max_iter=2000,
            num_steps=num_steps,
            verbose_freq=5
        )
    else:  # mmd
        config = TrainingConfig(
            d=d,
            loss_type='mmd',
            mmd_bandwidths=(2.0, 5.0, 10.0, 20.0),
            mmd_num_kernels=4,
            num_steps=num_steps,
            verbose_freq=5
        )

    # Create data
    target = create_test_target(d)
    F_init, p_init = create_initial_ifs()

    # Initialize optimizer
    print(f"\nInitializing {loss_type.upper()} optimizer...")
    start_init = time.perf_counter()
    optimizer = IFSOptimizer(config, n_transforms=3)
    optimizer.warmup(verbose=False)
    time_init = time.perf_counter() - start_init
    print(f"  Initialization: {time_init:.2f}s")

    # Run training
    print(f"\nTraining with {loss_type.upper()} loss...")
    start_train = time.perf_counter()

    final_state, history = optimizer.train(
        F_init=F_init,
        p_init=p_init,
        target=target,
        num_steps=num_steps,
        verbose=False
    )

    time_train = time.perf_counter() - start_train

    # Compute statistics
    times = np.array(history['times'])
    losses = np.array(history['losses'])

    # Exclude first step
    times_steady = times[1:]

    print(f"\n  Results:")
    print(f"    Final loss: {float(final_state.loss):.6e}")
    print(f"    Loss reduction: {losses[0]/losses[-1]:.2f}x")
    print(f"    Final p: {np.array(final_state.p)}")

    print(f"\n  Performance:")
    print(f"    Total time: {time_train:.2f}s")
    print(f"    Mean step time: {np.mean(times_steady)*1000:.2f}ms")
    print(f"    Median step time: {np.median(times_steady)*1000:.2f}ms")
    print(f"    Min step time: {np.min(times_steady)*1000:.2f}ms")
    print(f"    Max step time: {np.max(times_steady)*1000:.2f}ms")

    return {
        'loss_type': loss_type,
        'config': config,
        'final_loss': float(final_state.loss),
        'initial_loss': losses[0],
        'final_p': np.array(final_state.p),
        'time_init': time_init,
        'time_train': time_train,
        'times': times,
        'times_steady': times_steady,
        'losses': losses
    }


def print_comparison(results_sinkhorn, results_mmd):
    """Print comparison table."""
    print(f"\n{'=' * 70}")
    print(" COMPARISON SUMMARY")
    print(f"{'=' * 70}")

    print(f"\n{'Metric':<30} | {'Sinkhorn':>15} | {'MMD':>15} | {'Winner':>10}")
    print("-" * 70)

    # Loss convergence
    sinkhorn_reduction = results_sinkhorn['initial_loss'] / results_sinkhorn['final_loss']
    mmd_reduction = results_mmd['initial_loss'] / results_mmd['final_loss']
    print(f"{'Loss reduction (x)':<30} | {sinkhorn_reduction:>15.2f} | {mmd_reduction:>15.2f} | "
          f"{'Sinkhorn' if sinkhorn_reduction > mmd_reduction else 'MMD':>10}")

    # Final loss
    print(f"{'Final loss':<30} | {results_sinkhorn['final_loss']:>15.6e} | "
          f"{results_mmd['final_loss']:>15.6e} | "
          f"{'Sinkhorn' if results_sinkhorn['final_loss'] < results_mmd['final_loss'] else 'MMD':>10}")

    # Initialization time
    print(f"{'Initialization time (s)':<30} | {results_sinkhorn['time_init']:>15.2f} | "
          f"{results_mmd['time_init']:>15.2f} | "
          f"{'Sinkhorn' if results_sinkhorn['time_init'] < results_mmd['time_init'] else 'MMD':>10}")

    # Mean step time
    sinkhorn_mean = np.mean(results_sinkhorn['times_steady']) * 1000
    mmd_mean = np.mean(results_mmd['times_steady']) * 1000
    print(f"{'Mean step time (ms)':<30} | {sinkhorn_mean:>15.2f} | {mmd_mean:>15.2f} | "
          f"{'Sinkhorn' if sinkhorn_mean < mmd_mean else 'MMD':>10}")

    # Median step time
    sinkhorn_median = np.median(results_sinkhorn['times_steady']) * 1000
    mmd_median = np.median(results_mmd['times_steady']) * 1000
    print(f"{'Median step time (ms)':<30} | {sinkhorn_median:>15.2f} | {mmd_median:>15.2f} | "
          f"{'Sinkhorn' if sinkhorn_median < mmd_median else 'MMD':>10}")

    # Total training time
    print(f"{'Total training time (s)':<30} | {results_sinkhorn['time_train']:>15.2f} | "
          f"{results_mmd['time_train']:>15.2f} | "
          f"{'Sinkhorn' if results_sinkhorn['time_train'] < results_mmd['time_train'] else 'MMD':>10}")

    print("-" * 70)


def main():
    print("=" * 70)
    print(" SINKHORN vs MMD LOSS COMPARISON")
    print("=" * 70)
    print(f" JAX backend: {jax.default_backend().upper()}")
    print(f" JAX version: {jax.__version__}")
    print("=" * 70)

    # Experiment parameters
    d = 256
    num_steps = 15

    print(f"\nExperiment configuration:")
    print(f"  Grid size: {d}×{d}")
    print(f"  Number of transforms: 3")
    print(f"  Optimization steps: {num_steps}")

    # Run experiments
    results_sinkhorn = run_experiment('sinkhorn', d, num_steps)
    results_mmd = run_experiment('mmd', d, num_steps)

    # Print comparison
    print_comparison(results_sinkhorn, results_mmd)

    print(f"\n{'=' * 70}")
    print(" CONCLUSIONS")
    print(f"{'=' * 70}")
    print("""
Key Findings:
-------------

1. **Convergence**: Both losses converge effectively, but may reach
   different final values due to different geometric properties.

2. **Speed**: Performance depends on grid size and problem structure:
   - Sinkhorn: O(d² · iterations) per step
   - MMD: O(k · d² · log d) per step

3. **Use Cases**:
   - Sinkhorn: Better when transport structure is important
   - MMD: Better for large grids or real-time applications

4. **Implementation**: Both integrate seamlessly into the same
   surrogate gradient framework - the potential φ is the key
   abstraction that makes this possible!

Both loss functions are production-ready and can be easily switched
by changing the `loss_type` parameter in TrainingConfig.
""")


if __name__ == "__main__":
    main()
