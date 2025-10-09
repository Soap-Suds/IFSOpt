#!/usr/bin/env python3
"""
IFS Optimization - Main Entry Point
====================================

This script demonstrates the complete IFS optimization pipeline using
the refactored, high-performance architecture.

Usage:
    python -m ifs_opt.main --config CONFIG_NAME --target TARGET_IMAGE

Example:
    python -m ifs_opt.main --d 256 --steps 100 --n-transforms 3
"""

import sys
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from ifs_opt import IFSOptimizer, TrainingConfig


# ============================================================================
# IFS Initialization Functions
# ============================================================================

def create_sierpinski_triangle(scale: float = 0.5) -> tuple:
    """
    Create the classic Sierpinski triangle IFS.

    The Sierpinski triangle is defined by 3 contractive similarities,
    each scaling by 0.5 and translating to a corner of the triangle.

    Args:
        scale: Scale factor for each transformation (default 0.5)

    Returns:
        F: Transformation matrices (3, 3, 3)
        p: Uniform probabilities (3,)
    """
    F = jnp.array([
        # Bottom-left corner
        [[scale, 0.0, 0.0],
         [0.0, scale, 0.0],
         [0.0, 0.0, 1.0]],

        # Bottom-right corner
        [[scale, 0.0, 1.0 - scale],
         [0.0, scale, 0.0],
         [0.0, 0.0, 1.0]],

        # Top corner
        [[scale, 0.0, (1.0 - scale) / 2.0],
         [0.0, scale, 1.0 - scale],
         [0.0, 0.0, 1.0]]
    ], dtype=jnp.float32)

    p = jnp.array([1/3, 1/3, 1/3], dtype=jnp.float32)

    return F, p


def create_barnsley_fern() -> tuple:
    """
    Create the Barnsley fern IFS.

    The fern consists of 4 transformations with non-uniform probabilities.

    Returns:
        F: Transformation matrices (4, 3, 3)
        p: Non-uniform probabilities (4,)
    """
    F = jnp.array([
        # Stem (happens 1% of time)
        [[0.0, 0.0, 0.5],
         [0.0, 0.16, 0.0],
         [0.0, 0.0, 1.0]],

        # Successively smaller leaflets (85%)
        [[0.85, 0.04, 0.5],
         [-0.04, 0.85, 0.08],
         [0.0, 0.0, 1.0]],

        # Largest left leaflet (7%)
        [[0.2, -0.26, 0.5],
         [0.23, 0.22, 0.08],
         [0.0, 0.0, 1.0]],

        # Largest right leaflet (7%)
        [[-0.15, 0.28, 0.5],
         [0.26, 0.24, 0.08],
         [0.0, 0.0, 1.0]]
    ], dtype=jnp.float32)

    p = jnp.array([0.01, 0.85, 0.07, 0.07], dtype=jnp.float32)

    return F, p


def create_random_ifs(n: int, scale_range: tuple = (0.3, 0.7)) -> tuple:
    """
    Create a random IFS with n transformations.

    Args:
        n: Number of transformations
        scale_range: (min_scale, max_scale) for random contractions

    Returns:
        F: Random transformation matrices (n, 3, 3)
        p: Uniform probabilities (n,)
    """
    np.random.seed(42)

    F_list = []
    for i in range(n):
        scale = np.random.uniform(*scale_range)
        angle = np.random.uniform(0, 2 * np.pi)
        tx = np.random.uniform(0, 1 - scale)
        ty = np.random.uniform(0, 1 - scale)

        # Rotation + scale matrix
        c, s = np.cos(angle), np.sin(angle)
        A = scale * np.array([[c, -s], [s, c]])

        # Homogeneous transformation
        F_i = np.array([
            [A[0, 0], A[0, 1], tx],
            [A[1, 0], A[1, 1], ty],
            [0.0, 0.0, 1.0]
        ])
        F_list.append(F_i)

    F = jnp.array(F_list, dtype=jnp.float32)
    p = jnp.ones(n, dtype=jnp.float32) / n

    return F, p


def perturb_ifs(F: jnp.ndarray, p: jnp.ndarray,
                scale_noise: float = 0.1,
                prob_noise: float = 0.05) -> tuple:
    """
    Add small perturbations to an IFS for optimization testing.

    Args:
        F: Transformation matrices (n, 3, 3)
        p: Probability vector (n,)
        scale_noise: Standard deviation for transformation perturbations
        prob_noise: Standard deviation for probability perturbations

    Returns:
        F_perturbed: Perturbed transformations (n, 3, 3)
        p_perturbed: Perturbed probabilities (n,)
    """
    key = jax.random.PRNGKey(123)

    # Perturb F (only the top 2x3 affine part)
    noise = jax.random.normal(key, shape=F.shape) * scale_noise
    noise = noise.at[:, 2, :].set(0.0)  # Keep bottom row as [0, 0, 1]
    F_perturbed = F + noise
    F_perturbed = F_perturbed.at[:, 2, :].set(jnp.array([0.0, 0.0, 1.0]))

    # Perturb p and renormalize
    key, subkey = jax.random.split(key)
    p_noise = jax.random.normal(subkey, shape=p.shape) * prob_noise
    p_perturbed = jnp.maximum(p + p_noise, 1e-6)
    p_perturbed = p_perturbed / p_perturbed.sum()

    return F_perturbed, p_perturbed


# ============================================================================
# Target Image Functions
# ============================================================================

def create_synthetic_target(d: int, pattern: str = 'circle') -> jnp.ndarray:
    """
    Create a synthetic target image for testing.

    Args:
        d: Grid dimension
        pattern: Type of pattern ('circle', 'square', 'gradient', 'checkerboard')

    Returns:
        Target measure (d, d) normalized to sum to 1
    """
    y = jnp.linspace(0, 1, d)
    x = jnp.linspace(0, 1, d)
    yy, xx = jnp.meshgrid(y, x, indexing='ij')

    if pattern == 'circle':
        # Circle in center
        dist = jnp.sqrt((xx - 0.5)**2 + (yy - 0.5)**2)
        target = jnp.exp(-dist**2 / 0.05)

    elif pattern == 'square':
        # Square in center
        in_square = ((xx > 0.25) & (xx < 0.75) & (yy > 0.25) & (yy < 0.75))
        target = in_square.astype(jnp.float32)

    elif pattern == 'gradient':
        # Diagonal gradient
        target = xx + yy

    elif pattern == 'checkerboard':
        # Checkerboard pattern
        freq = 8
        target = jnp.sin(freq * jnp.pi * xx) * jnp.sin(freq * jnp.pi * yy)
        target = (target > 0).astype(jnp.float32)

    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    # Normalize to probability measure
    target = jnp.maximum(target, 0.0)
    target = target / target.sum()

    return target


# ============================================================================
# Visualization Functions
# ============================================================================

def visualize_optimization_results(
    initial_state,
    final_state,
    target,
    history,
    config,
    save_path: str = None
):
    """
    Create visualization of optimization results.

    Args:
        initial_state: Initial training state
        final_state: Final training state
        target: Target measure (d, d)
        history: Training history dictionary
        config: Training configuration
        save_path: Optional path to save figure
    """
    from fixed_measure import FixedMeasureSolver

    # Compute initial and final measures
    solver = FixedMeasureSolver(d=config.d)

    F_init_list = [initial_state.F[i] for i in range(initial_state.F.shape[0])]
    mu_init = solver.solve(F=F_init_list, p=initial_state.p, verbose=False)

    F_final_list = [final_state.F[i] for i in range(final_state.F.shape[0])]
    mu_final = solver.solve(F=F_final_list, p=final_state.p, verbose=False)

    # Create figure
    fig = plt.figure(figsize=(16, 10))

    # Measures visualization
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(target, cmap='hot', origin='lower')
    ax1.set_title('Target Measure', fontsize=12, fontweight='bold')
    ax1.axis('off')

    ax2 = plt.subplot(2, 3, 2)
    ax2.imshow(mu_init, cmap='hot', origin='lower')
    ax2.set_title('Initial IFS Measure', fontsize=12, fontweight='bold')
    ax2.axis('off')

    ax3 = plt.subplot(2, 3, 3)
    ax3.imshow(mu_final, cmap='hot', origin='lower')
    ax3.set_title('Final IFS Measure', fontsize=12, fontweight='bold')
    ax3.axis('off')

    # Loss curve
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(history['losses'], linewidth=2)
    ax4.set_xlabel('Optimization Step', fontsize=11)
    ax4.set_ylabel('Wasserstein Loss', fontsize=11)
    ax4.set_title('Training Loss', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')

    # Timing
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(np.array(history['times']) * 1000, linewidth=2, color='green')
    ax5.set_xlabel('Optimization Step', fontsize=11)
    ax5.set_ylabel('Time per Step (ms)', fontsize=11)
    ax5.set_title('Performance', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)

    # Parameter evolution
    ax6 = plt.subplot(2, 3, 6)
    ax6.text(0.1, 0.9, 'Initial p:', fontweight='bold', transform=ax6.transAxes)
    ax6.text(0.1, 0.8, f'{np.array(initial_state.p)}', transform=ax6.transAxes, fontsize=9)
    ax6.text(0.1, 0.6, 'Final p:', fontweight='bold', transform=ax6.transAxes)
    ax6.text(0.1, 0.5, f'{np.array(final_state.p)}', transform=ax6.transAxes, fontsize=9)
    ax6.text(0.1, 0.3, f'Final loss: {float(final_state.loss):.4e}', transform=ax6.transAxes)
    ax6.text(0.1, 0.2, f'Total time: {history["total_time"]:.2f}s', transform=ax6.transAxes)
    ax6.text(0.1, 0.1, f'Avg step: {np.mean(history["times"])*1000:.2f}ms', transform=ax6.transAxes)
    ax6.set_title('Summary', fontsize=12, fontweight='bold')
    ax6.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")

    plt.show()


# ============================================================================
# Main Function
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='IFS Optimization')

    # Configuration
    parser.add_argument('--d', type=int, default=256, help='Grid dimension')
    parser.add_argument('--steps', type=int, default=50, help='Number of optimization steps')
    parser.add_argument('--n-transforms', type=int, default=3, help='Number of IFS transforms')

    # IFS initialization
    parser.add_argument('--ifs-type', type=str, default='random',
                       choices=['sierpinski', 'fern', 'random'],
                       help='Type of IFS to optimize')

    # Target
    parser.add_argument('--target-pattern', type=str, default='circle',
                       choices=['circle', 'square', 'gradient', 'checkerboard'],
                       help='Target pattern to match')

    # Learning rates
    parser.add_argument('--lr-p', type=float, default=0.01, help='Learning rate for p')
    parser.add_argument('--lr-A', type=float, default=0.0001, help='Learning rate for A')
    parser.add_argument('--lr-b', type=float, default=0.001, help='Learning rate for b')

    # Output
    parser.add_argument('--save-fig', type=str, default=None, help='Path to save results figure')
    parser.add_argument('--no-plot', action='store_true', help='Disable plotting')

    args = parser.parse_args()

    # Print header
    print("=" * 70)
    print(" IFS OPTIMIZATION - Refactored High-Performance Pipeline")
    print("=" * 70)
    print(f"JAX backend: {jax.default_backend().upper()}")
    print(f"JAX version: {jax.__version__}")
    print()

    # ========================================================================
    # Setup Configuration
    # ========================================================================
    config = TrainingConfig(
        d=args.d,
        num_steps=args.steps,
        lr_p=args.lr_p,
        lr_A=args.lr_A,
        lr_b=args.lr_b,
        verbose_freq=max(1, args.steps // 10)
    )

    print("Configuration:")
    print(f"  Grid size: {config.d}×{config.d}")
    print(f"  Number of transforms: {args.n_transforms}")
    print(f"  Optimization steps: {config.num_steps}")
    print(f"  Learning rates: lr_A={config.lr_A}, lr_b={config.lr_b}, lr_p={config.lr_p}")
    print()

    # ========================================================================
    # Create Target
    # ========================================================================
    print(f"Creating target pattern: {args.target_pattern}")
    target = create_synthetic_target(config.d, pattern=args.target_pattern)
    print(f"  Target created: {target.shape}, sum={float(target.sum()):.6f}")
    print()

    # ========================================================================
    # Initialize IFS
    # ========================================================================
    print(f"Initializing IFS: {args.ifs_type}")
    if args.ifs_type == 'sierpinski':
        F_true, p_true = create_sierpinski_triangle()
        F_init, p_init = perturb_ifs(F_true, p_true)
    elif args.ifs_type == 'fern':
        F_true, p_true = create_barnsley_fern()
        F_init, p_init = perturb_ifs(F_true, p_true, scale_noise=0.05)
    else:  # random
        F_init, p_init = create_random_ifs(args.n_transforms)

    print(f"  F shape: {F_init.shape}")
    print(f"  p: {p_init}")
    print()

    # ========================================================================
    # Create Optimizer
    # ========================================================================
    print("Initializing optimizer...")
    optimizer = IFSOptimizer(config, n_transforms=args.n_transforms)

    # Warmup (JIT compilation)
    optimizer.warmup(verbose=True)

    # ========================================================================
    # Run Optimization
    # ========================================================================
    initial_state = optimizer.initialize_state(F_init, p_init, target)

    final_state, history = optimizer.train(
        F_init=F_init,
        p_init=p_init,
        target=target,
        num_steps=config.num_steps,
        verbose=True
    )

    # ========================================================================
    # Results Summary
    # ========================================================================
    print("\n" + "=" * 70)
    print("OPTIMIZATION COMPLETE")
    print("=" * 70)
    print(f"Initial loss: {float(initial_state.loss) if initial_state.loss != jnp.inf else 'N/A'}")
    print(f"Final loss:   {float(final_state.loss):.6e}")
    if initial_state.loss != jnp.inf:
        improvement = (1 - float(final_state.loss) / float(initial_state.loss)) * 100
        print(f"Improvement:  {improvement:.2f}%")
    print()

    print("Final parameters:")
    print(f"  p: {np.array(final_state.p)}")
    print(f"  p sum: {float(final_state.p.sum()):.10f}")
    print()

    print("Performance:")
    print(f"  Total time:      {history['total_time']:.2f}s")
    print(f"  Average step:    {np.mean(history['times'])*1000:.2f}ms")
    print(f"  Min step:        {np.min(history['times'])*1000:.2f}ms")
    print(f"  Max step:        {np.max(history['times'])*1000:.2f}ms")
    print()

    # ========================================================================
    # Visualization
    # ========================================================================
    if not args.no_plot:
        print("Generating visualization...")
        visualize_optimization_results(
            initial_state,
            final_state,
            target,
            history,
            config,
            save_path=args.save_fig
        )

    print("=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == '__main__':
    main()
