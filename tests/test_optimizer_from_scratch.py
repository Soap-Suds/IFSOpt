#!/usr/bin/env python3
"""
Simple IFS Optimizer Test - From Scratch
=========================================

1. Generate a target measure from a known 3-map IFS
2. Initialize optimizer with random F and p (n=3)
3. Run 1000 optimization steps
4. Visualize and save results to results/N/
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import os

from optimizer import IFSOptimizer
from optimizer.fixed_measure import FixedMeasureSolver


def create_target_ifs(key, n=3):
    """Create a random but valid IFS with contractive affine maps to generate the target."""
    keys = jax.random.split(key, n)
    F_list = []

    for i in range(n):
        key_i = keys[i]

        # Create contractive affine transformation
        scale = 0.25 + 0.2 * jax.random.uniform(key_i, (1,))[0]  # Scale between 0.25-0.45
        angle = jax.random.uniform(key_i, (1,), minval=0.0, maxval=2*jnp.pi)[0]

        # Rotation matrix scaled
        cos_a = jnp.cos(angle) * scale
        sin_a = jnp.sin(angle) * scale

        # Random translation
        tx = jax.random.uniform(key_i, (1,), minval=0.0, maxval=0.6)[0]
        ty = jax.random.uniform(key_i, (1,), minval=0.0, maxval=0.6)[0]

        # Affine map: rotation + scale + translation
        F = jnp.array([
            [cos_a, -sin_a, tx],
            [sin_a, cos_a, ty],
            [0.0, 0.0, 1.0]
        ], dtype=jnp.float32)
        F_list.append(F)

    F = jnp.stack(F_list, axis=0)
    p = jnp.ones(n, dtype=jnp.float32) / n  # Uniform probabilities

    return F, p


def find_next_results_dir(base_path='/home/spud/IFSOpt/results'):
    """Find the next available results directory (results/1/, results/2/, etc.)."""
    os.makedirs(base_path, exist_ok=True)
    i = 1
    while True:
        results_dir = os.path.join(base_path, str(i))
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
            return results_dir, i
        i += 1


def plot_results(target, final_measure, loss_history, times, p_init, p_final, results_dir, run_num):
    """Generate comprehensive visualization of results."""

    # ========================================================================
    # Figure 1: Target vs Result vs Difference
    # ========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Target
    axes[0].imshow(target, cmap='hot', origin='lower', interpolation='nearest')
    axes[0].set_title('Target Measure', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Final measure
    axes[1].imshow(final_measure, cmap='hot', origin='lower', interpolation='nearest')
    axes[1].set_title(f'Optimized Measure\n(Final Loss: {loss_history[-1]:.6e})',
                     fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # Difference
    diff = jnp.abs(target - final_measure)
    im = axes[2].imshow(diff, cmap='viridis', origin='lower', interpolation='nearest')
    axes[2].set_title('|Difference|', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2])

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'final_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ========================================================================
    # Figure 2: Convergence Curves
    # ========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    steps = np.arange(len(loss_history))

    # Loss curve (log scale)
    axes[0].semilogy(steps, loss_history, 'b-', linewidth=2)
    axes[0].set_xlabel('Step', fontsize=12)
    axes[0].set_ylabel('MMD² Loss (log scale)', fontsize=12)
    axes[0].set_title('Loss Convergence', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # Step time
    axes[1].plot(steps, np.array(times) * 1000, 'g-', linewidth=2)
    axes[1].set_xlabel('Step', fontsize=12)
    axes[1].set_ylabel('Time per Step (ms)', fontsize=12)
    axes[1].set_title('Performance', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    # p evolution (if tracked)
    # For now, just show initial vs final
    x_pos = [0, 1]
    width = 0.25
    for i in range(len(p_init)):
        axes[2].bar([x - width/2 + i*width/len(p_init) for x in x_pos],
                   [p_init[i], p_final[i]], width=width, label=f'p[{i}]')
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(['Initial', 'Final'])
    axes[2].set_ylabel('Probability Value', fontsize=12)
    axes[2].set_title('Probability Vector p', fontsize=14, fontweight='bold')
    axes[2].legend(loc='best', fontsize=10)
    axes[2].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'convergence.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved visualizations to {results_dir}/")


def main():
    print("=" * 80)
    print(" IFS OPTIMIZER TEST - FROM SCRATCH")
    print("=" * 80)
    print(f" JAX backend: {jax.default_backend().upper()}")
    print("=" * 80)
    print()

    # ============================================================================
    # Configuration
    # ============================================================================
    d = 256  # Grid size
    n_transforms = 3  # Number of IFS maps
    num_steps = 1000  # Optimization steps
    lr_F = 0.0001
    lr_p = 0.01

    # Find next available results directory
    results_dir, run_num = find_next_results_dir()
    print(f"Results will be saved to: {results_dir}")
    print()

    # ============================================================================
    # Step 1: Generate Target Measure from Known IFS
    # ============================================================================
    print("[1] Generating target measure from known 3-map IFS...")
    print("-" * 80)

    key = jax.random.PRNGKey(42)
    key, subkey = jax.random.split(key)

    F_target, p_target = create_target_ifs(subkey, n=n_transforms)

    print(f"  Target IFS parameters:")
    print(f"    p_target: {np.array(p_target)}")
    print(f"    F_target shape: {F_target.shape}")

    # Compute target measure using fixed_measure solver
    fixed_solver = FixedMeasureSolver(d=d, eps=1e-6)
    target = fixed_solver.solve(F=[F_target[i] for i in range(n_transforms)], p=p_target, verbose=False)

    print(f"  Target measure computed:")
    print(f"    Shape: {target.shape}")
    print(f"    Sum: {float(target.sum()):.10f}")
    print(f"    Min: {float(target.min()):.6e}, Max: {float(target.max()):.6e}")
    print()

    # ============================================================================
    # Step 2: Initialize Optimizer (Random F and p)
    # ============================================================================
    print("[2] Initializing optimizer with random F and p...")
    print("-" * 80)

    # Using the simple API - just initialize with target!
    optimizer = IFSOptimizer(target, n_transforms=n_transforms, d=d)

    # Store initial p for comparison
    p_init = optimizer.p.copy()

    print(f"  Initialized with:")
    print(f"    n_transforms: {n_transforms}")
    print(f"    d: {d}")
    print(f"    Initial p: {np.array(p_init)}")
    print()

    # ============================================================================
    # Step 3: Run Optimization
    # ============================================================================
    print("[3] Running optimization for 1000 steps...")
    print("=" * 80)

    result = optimizer.solve(
        num_steps=num_steps,
        lr_F=lr_F,
        lr_p=lr_p,
        loss_type='mmd',
        mmd_bandwidths=(2.0, 5.0, 10.0, 20.0),
        verbose=True
    )

    print("=" * 80)
    print()

    # ============================================================================
    # Step 4: Results and Visualization
    # ============================================================================
    print("[4] Results Summary")
    print("=" * 80)

    print(f"\nOptimization Results:")
    print(f"  Final loss: {result['loss']:.6e}")
    print(f"  Initial loss: {result['losses'][0]:.6e}")
    print(f"  Loss reduction: {(result['losses'][0] - result['loss']) / result['losses'][0] * 100:.2f}%")

    print(f"\nFinal parameters:")
    print(f"  p_init:  {np.array(p_init)}")
    print(f"  p_final: {np.array(result['p'])}")

    print(f"\nPerformance:")
    print(f"  Total time: {result['total_time']:.2f}s")
    print(f"  Average step time: {np.mean(result['times'])*1000:.2f}ms")
    print(f"  Min step time: {np.min(result['times'])*1000:.2f}ms")
    print(f"  Max step time: {np.max(result['times'])*1000:.2f}ms")

    # Generate visualizations
    print(f"\nGenerating visualizations...")
    plot_results(
        target,
        result['measure'],
        result['losses'],
        result['times'],
        p_init,
        result['p'],
        results_dir,
        run_num
    )

    print("\n" + "=" * 80)
    print(" TEST COMPLETE!")
    print("=" * 80)
    print(f"""
Summary:
--------
✓ Generated target from 3-map IFS
✓ Initialized optimizer with random F and p
✓ Optimized for {num_steps} steps using simple API
✓ Used MMD loss with multi-scale kernels
✓ Average step time: {np.mean(result['times'])*1000:.2f}ms

Convergence:
------------
Initial MMD² loss: {result['losses'][0]:.6e}
Final MMD² loss:   {result['loss']:.6e}
Reduction:         {(result['losses'][0] - result['loss']) / result['losses'][0] * 100:.2f}%

Results saved to: {results_dir}
----------------------------------
- final_comparison.png - Target vs optimized vs difference
- convergence.png - Loss, timing, and parameter evolution
    """)


if __name__ == "__main__":
    main()
