#!/usr/bin/env python3
"""
MMD Convergence Test - Optimize p with Wrong F
===============================================

Test p-optimization when F is fundamentally wrong:
1. Generate target measure from a known 5-map IFS
2. Initialize F at WRONG (random) values and FREEZE them
3. Initialize p at random values and OPTIMIZE
4. Run 1000 optimization steps
5. Visualize convergence and results

This tests whether p-optimization is stable even when F is incorrect.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import time
import os

# Import from new structure
from optimizer.fixed_measure import FixedMeasureSolver
from optimizer.surrogate_gradients import SurrogateGradientSolver, compute_auxiliary_potential
from optimizer.parameter_update import ParameterUpdater
from MMD.src.mmd import (
    create_multiscale_kernel_ffts,
    compute_mmd_loss_and_potential,
    compute_gradient_field_from_potential
)
from optimizer.memory_utils import optimize_memory_for_loop


def create_target_ifs(key, n=5):
    """Create a random but valid IFS with invertible affine maps to generate the target."""
    keys = jax.random.split(key, n)
    F_list = []

    for i in range(n):
        key_i = keys[i]

        # Create invertible (non-degenerate) affine transformation
        # Use random rotation and scaling to ensure invertibility
        scale = 0.25 + 0.2 * jax.random.uniform(key_i, (1,))[0]  # Scale between 0.25-0.45 (contractive)
        angle = jax.random.uniform(key_i, (1,), minval=0.0, maxval=2*jnp.pi)[0]

        # Rotation matrix scaled
        cos_a = jnp.cos(angle) * scale
        sin_a = jnp.sin(angle) * scale

        # Random translation
        tx = jax.random.uniform(key_i, (1,), minval=0.0, maxval=0.6)[0]
        ty = jax.random.uniform(key_i, (1,), minval=0.0, maxval=0.6)[0]

        # Invertible affine map: rotation + scale + translation
        F = jnp.array([
            [cos_a, -sin_a, tx],
            [sin_a, cos_a, ty],
            [0.0, 0.0, 1.0]
        ], dtype=jnp.float32)
        F_list.append(F)

    F = jnp.stack(F_list, axis=0)
    p = jnp.ones(n, dtype=jnp.float32) / n  # Uniform probabilities p = (1/5, ..., 1/5)

    return F, p


def create_random_ifs(key, n=5):
    """Create a random initialization IFS with invertible affine maps (different from target)."""
    keys = jax.random.split(key, n)
    F_list = []

    for i in range(n):
        key_i = keys[i]

        # Different range for initialization to ensure diversity
        scale = 0.2 + 0.25 * jax.random.uniform(key_i, (1,))[0]  # Scale between 0.2-0.45
        angle = jax.random.uniform(key_i, (1,), minval=0.0, maxval=2*jnp.pi)[0]

        # Rotation matrix scaled
        cos_a = jnp.cos(angle) * scale
        sin_a = jnp.sin(angle) * scale

        # Random translation
        tx = jax.random.uniform(key_i, (1,), minval=0.0, maxval=0.7)[0]
        ty = jax.random.uniform(key_i, (1,), minval=0.0, maxval=0.7)[0]

        # Invertible affine map
        F = jnp.array([
            [cos_a, -sin_a, tx],
            [sin_a, cos_a, ty],
            [0.0, 0.0, 1.0]
        ], dtype=jnp.float32)
        F_list.append(F)

    F = jnp.stack(F_list, axis=0)

    # Random probabilities
    p = jax.random.uniform(key, (n,), dtype=jnp.float32)
    p = p / p.sum()

    return F, p


def find_next_results_dir(base_path='/home/spud/IFSOpt/results'):
    """Find the next available results directory (results/1/, results/2/, etc.)."""
    os.makedirs(base_path, exist_ok=True)
    i = 1
    while True:
        results_dir = os.path.join(base_path, str(i))
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
            return results_dir
        i += 1


def plot_measures(target, current, step, loss, save_path=None):
    """Plot target and current measures side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Target
    axes[0].imshow(target, cmap='hot', origin='lower', interpolation='nearest')
    axes[0].set_title('Target Measure', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Current
    axes[1].imshow(current, cmap='hot', origin='lower', interpolation='nearest')
    axes[1].set_title(f'Current Measure (Step {step})', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # Difference
    diff = jnp.abs(target - current)
    im = axes[2].imshow(diff, cmap='viridis', origin='lower', interpolation='nearest')
    axes[2].set_title(f'|Difference| (MMD²={loss:.6e})', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved visualization to {save_path}")
    plt.close()


def plot_convergence(history, p_history, p_target, save_path=None):
    """Plot loss convergence and p evolution over time."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    steps = np.arange(len(history['losses']))

    # Loss curve (log scale)
    axes[0].semilogy(steps, history['losses'], 'b-', linewidth=2)
    axes[0].set_xlabel('Step', fontsize=12)
    axes[0].set_ylabel('MMD² Loss (log scale)', fontsize=12)
    axes[0].set_title('Loss Convergence', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # Step time
    axes[1].plot(steps, np.array(history['times']) * 1000, 'g-', linewidth=2)
    axes[1].set_xlabel('Step', fontsize=12)
    axes[1].set_ylabel('Time per Step (ms)', fontsize=12)
    axes[1].set_title('Performance', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    # p evolution (optimizing with wrong F)
    p_history_arr = np.array(p_history)
    p_target_arr = np.array(p_target)

    for i in range(p_history_arr.shape[1]):
        axes[2].plot(steps, p_history_arr[:, i], linewidth=2, label=f'p[{i}]', alpha=0.7)
        # Plot target as horizontal dashed line
        axes[2].axhline(y=p_target_arr[i], color=f'C{i}', linestyle='--', linewidth=1, alpha=0.5)

    axes[2].set_xlabel('Step', fontsize=12)
    axes[2].set_ylabel('Probability Value', fontsize=12)
    axes[2].set_title('p Evolution (F is Wrong & Frozen)', fontsize=14, fontweight='bold')
    axes[2].legend(loc='best', fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved convergence plot to {save_path}")
    plt.close()


def main():
    print("=" * 80)
    print(" MMD CONVERGENCE TEST - OPTIMIZE p WITH WRONG F")
    print("=" * 80)
    print(f" JAX backend: {jax.default_backend().upper()}")
    print(f" JAX version: {jax.__version__}")
    print("=" * 80)
    print()

    # ============================================================================
    # Configuration
    # ============================================================================
    d = 256  # Grid size
    n_transforms = 5  # Number of IFS maps
    num_steps = 1000  # Optimization steps

    # MMD parameters
    bandwidths = (2.0, 5.0, 10.0, 20.0)

    # Learning rates
    lr_p = 0.01  # Will be used to optimize p
    lr_A = 0.0001  # Won't be used since update_A=False
    lr_b = 0.001   # Won't be used since update_b=False

    # Visualization and output frequency
    vis_freq = 250  # Save visualizations every 250 steps
    verbose_freq = 100  # Print progress every 100 steps

    # Find next available results directory
    results_dir = find_next_results_dir()
    print(f"Results will be saved to: {results_dir}")

    print("\nConfiguration:")
    print(f"  Grid size: {d}×{d}")
    print(f"  Number of IFS maps: {n_transforms}")
    print(f"  Optimization steps: {num_steps}")
    print(f"  MMD bandwidths: {bandwidths}")
    print(f"  Learning rates:")
    print(f"    p (probabilities): {lr_p} [OPTIMIZING]")
    print(f"    A (linear part): {lr_A} [FROZEN AT WRONG VALUES]")
    print(f"    b (translation): {lr_b} [FROZEN AT WRONG VALUES]")
    print(f"  Visualization frequency: every {vis_freq} steps")
    print(f"  Print frequency: every {verbose_freq} steps")
    print()

    # ============================================================================
    # Step 1: Generate Target Measure
    # ============================================================================
    print("[1] Generating target measure from known IFS...")
    print("-" * 80)

    key = jax.random.PRNGKey(42)
    key, subkey = jax.random.split(key)

    F_target, p_target = create_target_ifs(subkey, n=n_transforms)

    print(f"  Target IFS parameters:")
    print(f"    p_target: {np.array(p_target)}")
    print(f"    F_target shape: {F_target.shape}")

    # Compute target measure
    fixed_solver = FixedMeasureSolver(d=d, eps=1e-6)
    fixed_solver.warmup(n_transforms=n_transforms, verbose=False)

    target = fixed_solver.solve(F=[F_target[i] for i in range(n_transforms)], p=p_target, verbose=False)

    print(f"  Target measure computed:")
    print(f"    Shape: {target.shape}")
    print(f"    Sum: {float(target.sum()):.10f}")
    print(f"    Min: {float(target.min()):.6e}, Max: {float(target.max()):.6e}")
    print()

    # ============================================================================
    # Step 2: Initialize IFS - F WRONG (random, frozen), p random (optimized)
    # ============================================================================
    print("[2] Initializing IFS (F WRONG & frozen, p random)...")
    print("-" * 80)

    # F is initialized RANDOMLY (different from target) and will be FROZEN
    key, subkey = jax.random.split(key)
    F_init, _ = create_random_ifs(subkey, n=n_transforms)

    # p is initialized randomly (different from target) and will be OPTIMIZED
    key, subkey = jax.random.split(key)
    p_init = jax.random.uniform(subkey, (n_transforms,), dtype=jnp.float32)
    p_init = p_init / p_init.sum()

    print(f"  Initial IFS parameters:")
    print(f"    F_init: RANDOM (WRONG, frozen)")
    print(f"    p_init: {np.array(p_init)} (random, will optimize)")
    print(f"    p_target: {np.array(p_target)} (uniform)")
    print(f"    p error (L2): {float(jnp.linalg.norm(p_init - p_target)):.6f}")
    print()

    # ============================================================================
    # Step 3: Initialize Solvers and MMD
    # ============================================================================
    print("[3] Initializing solvers and MMD kernels...")
    print("-" * 80)

    # Surrogate gradient solver
    grad_solver = SurrogateGradientSolver(d=d)
    grad_solver.warmup(n_transforms=n_transforms, verbose=False)
    print("  ✓ Surrogate gradient solver initialized")

    # Parameter updater WITH F FROZEN at WRONG values (only p updates)
    updater = ParameterUpdater(
        d=d,
        default_lr_p=lr_p,
        default_lr_A=lr_A,
        default_lr_b=lr_b,
        check_gradients=False,
        update_A=False,  # FREEZE A matrix (at WRONG values)
        update_b=False,  # FREEZE b vector (at WRONG values)
        update_p=True    # Update p vector
    )
    updater.warmup(n_transforms=n_transforms, verbose=False)
    print("  ✓ Parameter updater initialized (F is FROZEN at WRONG values, only p updates)")

    # MMD kernels
    kernel_ffts = create_multiscale_kernel_ffts(d, bandwidths)
    print(f"  ✓ MMD kernels created ({len(bandwidths)} scales)")

    # Warmup MMD computation
    print("  Warming up MMD computation...")
    dummy_mu = jnp.ones((d, d), dtype=jnp.float32) / (d * d)
    _ = compute_mmd_loss_and_potential(dummy_mu, target, kernel_ffts, len(bandwidths))
    print("  ✓ MMD computation warmed up")
    print()

    # ============================================================================
    # Step 4: Optimization Loop
    # ============================================================================
    print("[4] Running optimization...")
    print("=" * 80)

    F = F_init
    p = p_init

    history = {
        'losses': [],
        'times': []
    }
    p_history = []  # Track p evolution

    start_total = time.perf_counter()

    for step in range(num_steps):
        step_start = time.perf_counter()

        # Compute current measure
        rho_F = fixed_solver.solve(F=[F[i] for i in range(n_transforms)], p=p, verbose=False)

        # Compute MMD loss and potential
        loss, phi = compute_mmd_loss_and_potential(rho_F, target, kernel_ffts, len(bandwidths))

        # Compute gradient field T from potential phi using JIT-compiled function
        T = compute_gradient_field_from_potential(phi)
        T.block_until_ready()

        # Compute surrogate gradients for both F and p
        grad_F = grad_solver.compute_F_gradients(F, p, T, rho_F, verbose=False)
        grad_p = grad_solver.compute_p_gradient(F, rho_F, phi, verbose=False)

        # Update F and p (negative gradient for descent)
        # Note: F will not actually update because update_A=False and update_b=False
        F = updater.update_F(F, -grad_F, verbose=False)
        p = updater.update_p(p, -grad_p, verbose=False)

        # Ensure arrays are materialized before continuing
        F.block_until_ready()
        p.block_until_ready()

        step_time = time.perf_counter() - step_start

        # Record history
        history['losses'].append(float(loss))
        history['times'].append(step_time)
        p_history.append(np.array(p))

        # Memory management
        optimize_memory_for_loop(step, sync_freq=10, gc_freq=100)

        # Verbose output
        if step % verbose_freq == 0 or step == num_steps - 1:
            p_error = float(jnp.linalg.norm(p - p_target))
            print(f"  Step {step:4d}/{num_steps}: Loss={float(loss):.6e}, "
                  f"Time={step_time*1000:.2f}ms, p_error={p_error:.6f}")

        # Visualize
        if step % vis_freq == 0 or step == num_steps - 1:
            plot_measures(target, rho_F, step, float(loss),
                         save_path=os.path.join(results_dir, f'mmd_p_wrong_F_step_{step:05d}.png'))

    total_time = time.perf_counter() - start_total

    print("=" * 80)
    print()

    # ============================================================================
    # Step 5: Results and Visualization
    # ============================================================================
    print("[5] Results Summary")
    print("=" * 80)

    print(f"\nFinal Loss: {history['losses'][-1]:.6e}")
    print(f"Initial Loss: {history['losses'][0]:.6e}")
    print(f"Loss Reduction: {(history['losses'][0] - history['losses'][-1]) / history['losses'][0] * 100:.2f}%")

    print(f"\nFinal p: {np.array(p)}")
    print(f"Initial p: {np.array(p_init)}")
    print(f"Target p: {np.array(p_target)}")

    initial_p_error = float(jnp.linalg.norm(p_init - p_target))
    final_p_error = float(jnp.linalg.norm(p - p_target))
    print(f"\nInitial p error (L2): {initial_p_error:.6f}")
    print(f"Final p error (L2): {final_p_error:.6f}")
    print(f"p error change: {((final_p_error - initial_p_error) / initial_p_error * 100):.2f}%")

    # Verify F didn't change (it's frozen at wrong values)
    F_max_change = float(jnp.max(jnp.abs(F - F_init)))
    print(f"\nMax F change: {F_max_change:.6e} (should be ~0)")
    if F_max_change < 1e-6:
        print("✓ F successfully remained frozen at wrong values throughout optimization!")
    else:
        print("⚠ WARNING: F changed during optimization (should have been frozen)")

    print(f"\nPerformance:")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Average step time: {np.mean(history['times'])*1000:.2f}ms")
    print(f"  Min step time: {np.min(history['times'])*1000:.2f}ms")
    print(f"  Max step time: {np.max(history['times'])*1000:.2f}ms")

    # Plot convergence
    print(f"\nGenerating convergence plots...")
    plot_convergence(history, p_history, p_target,
                     save_path=os.path.join(results_dir, 'mmd_p_wrong_F_convergence.png'))

    # Final visualization
    rho_final = fixed_solver.solve(F=[F[i] for i in range(n_transforms)], p=p, verbose=False)
    plot_measures(target, rho_final, num_steps, history['losses'][-1],
                 save_path=os.path.join(results_dir, 'mmd_p_wrong_F_final_result.png'))

    print("\n" + "=" * 80)
    print(" TEST COMPLETE!")
    print("=" * 80)
    print(f"""
Summary:
--------
✓ Generated target from 5-map IFS
✓ Initialized F at WRONG (random) values (frozen)
✓ Initialized p at RANDOM values
✓ Optimized ONLY p for {num_steps} steps
✓ Used MMD loss with multi-scale kernels
✓ Average step time: {np.mean(history['times'])*1000:.2f}ms

Convergence:
------------
Initial MMD² loss: {history['losses'][0]:.6e}
Final MMD² loss:   {history['losses'][-1]:.6e}
Reduction:         {(history['losses'][0] - history['losses'][-1]) / history['losses'][0] * 100:.2f}%

p Vector Behavior:
------------------
Initial p error: {initial_p_error:.6f}
Final p error:   {final_p_error:.6f}
Change:          {((final_p_error - initial_p_error) / initial_p_error * 100):.2f}%

F Matrix Stability:
-------------------
Max change in F: {F_max_change:.6e}
Status: {'FROZEN AT WRONG VALUES ✓' if F_max_change < 1e-6 else 'CHANGED ⚠'}

Results saved to: {results_dir}
----------------------------------
- mmd_p_wrong_F_step_*.png - Snapshots at key steps
- mmd_p_wrong_F_convergence.png - Loss, timing, and p evolution curves
- mmd_p_wrong_F_final_result.png - Final comparison

This test shows whether p-optimization is stable when F is fundamentally
wrong. If p-optimization is intrinsically unstable, we should see:
1. Loss increasing or oscillating wildly
2. p values diverging or becoming extreme
3. Numerical issues

If p-optimization is stable even with wrong F, this suggests the
instability in joint optimization comes from F updates, not p updates!
""")


if __name__ == "__main__":
    main()
