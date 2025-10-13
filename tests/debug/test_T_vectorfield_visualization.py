#!/usr/bin/env python3
"""
T Vector Field Visualization Test
===================================

Test that visualizes the gradient field T = ∇ψ at intervals during optimization.
This helps diagnose instability in F optimization by showing how rough/discontinuous
the vector field becomes.

The test:
1. Generates a target measure from a known IFS
2. Runs optimization with F updates enabled
3. At regular intervals, saves visualizations of:
   - The T vector field (quiver plot)
   - T magnitude (heatmap)
   - T divergence and curl (to measure smoothness)

This visualization will help identify if T is becoming rough/unstable during F optimization.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import time
import os

# Import from optimizer structure
from optimizer.fixed_measure import FixedMeasureSolver
from optimizer.surrogate_gradients import SurrogateGradientSolver, compute_auxiliary_potential, compute_gradient_field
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
    p = jnp.ones(n, dtype=jnp.float32) / n  # Uniform probabilities

    return F, p


def create_random_ifs(key, n=5):
    """Create a random initialization IFS."""
    keys = jax.random.split(key, n)
    F_list = []

    for i in range(n):
        key_i = keys[i]

        scale = 0.2 + 0.25 * jax.random.uniform(key_i, (1,))[0]
        angle = jax.random.uniform(key_i, (1,), minval=0.0, maxval=2*jnp.pi)[0]

        cos_a = jnp.cos(angle) * scale
        sin_a = jnp.sin(angle) * scale

        tx = jax.random.uniform(key_i, (1,), minval=0.0, maxval=0.7)[0]
        ty = jax.random.uniform(key_i, (1,), minval=0.0, maxval=0.7)[0]

        F = jnp.array([
            [cos_a, -sin_a, tx],
            [sin_a, cos_a, ty],
            [0.0, 0.0, 1.0]
        ], dtype=jnp.float32)
        F_list.append(F)

    F = jnp.stack(F_list, axis=0)
    p = jax.random.uniform(key, (n,), dtype=jnp.float32)
    p = p / p.sum()

    return F, p


def compute_vector_field_stats(T):
    """
    Compute statistics about the vector field T to quantify roughness.

    Args:
        T: Vector field (2, d, d) where T[0] is y-component, T[1] is x-component

    Returns:
        stats: Dictionary with various measures of field smoothness
    """
    T_y, T_x = T[0], T[1]

    # Magnitude
    magnitude = jnp.sqrt(T_y**2 + T_x**2)

    # Compute spatial gradients to measure roughness
    grad_Ty_y, grad_Ty_x = jnp.gradient(T_y)
    grad_Tx_y, grad_Tx_x = jnp.gradient(T_x)

    # Divergence: ∇·T = ∂T_x/∂x + ∂T_y/∂y
    divergence = grad_Tx_x + grad_Ty_y

    # Curl (z-component in 2D): ∂T_x/∂y - ∂T_y/∂x
    curl = grad_Tx_y - grad_Ty_x

    # Laplacian magnitude (measure of smoothness/roughness)
    laplacian_Ty_y, laplacian_Ty_x = jnp.gradient(grad_Ty_y), jnp.gradient(grad_Ty_x)
    laplacian_Tx_y, laplacian_Tx_x = jnp.gradient(grad_Tx_y), jnp.gradient(grad_Tx_x)
    laplacian_T_y = laplacian_Ty_y[0] + laplacian_Ty_x[1]
    laplacian_T_x = laplacian_Tx_y[0] + laplacian_Tx_x[1]
    laplacian_magnitude = jnp.sqrt(laplacian_T_y**2 + laplacian_T_x**2)

    stats = {
        'magnitude_mean': float(jnp.mean(magnitude)),
        'magnitude_std': float(jnp.std(magnitude)),
        'magnitude_max': float(jnp.max(magnitude)),
        'divergence_mean': float(jnp.mean(jnp.abs(divergence))),
        'divergence_std': float(jnp.std(divergence)),
        'curl_mean': float(jnp.mean(jnp.abs(curl))),
        'curl_std': float(jnp.std(curl)),
        'laplacian_mean': float(jnp.mean(laplacian_magnitude)),
        'laplacian_max': float(jnp.max(laplacian_magnitude)),
    }

    return stats, magnitude, divergence, curl, laplacian_magnitude


def plot_vector_field(T, step, loss, stats, save_path=None, subsample=8):
    """
    Visualize the T vector field with multiple diagnostic plots.

    Args:
        T: Vector field (2, d, d)
        step: Current optimization step
        loss: Current loss value
        stats: Dictionary of vector field statistics
        save_path: Path to save the figure
        subsample: Factor to subsample vectors for quiver plot (for clarity)
    """
    T_y, T_x = T[0], T[1]
    d = T_y.shape[0]

    # Compute derived fields
    _, magnitude, divergence, curl, laplacian = compute_vector_field_stats(T)

    # Create figure with 6 subplots
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # Create coordinate grids for quiver plot
    y_coords = np.linspace(0, 1, d)
    x_coords = np.linspace(0, 1, d)
    X, Y = np.meshgrid(x_coords, y_coords)

    # Subsample for quiver plot (too many vectors otherwise)
    X_sub = X[::subsample, ::subsample]
    Y_sub = Y[::subsample, ::subsample]
    T_x_sub = T_x[::subsample, ::subsample]
    T_y_sub = T_y[::subsample, ::subsample]

    # 1. Vector field (quiver plot)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.quiver(X_sub, Y_sub, T_x_sub, T_y_sub,
               np.sqrt(T_x_sub**2 + T_y_sub**2),
               cmap='viridis', scale=None, scale_units='xy')
    ax1.set_aspect('equal')
    ax1.set_title(f'T Vector Field (Step {step})', fontsize=12, fontweight='bold')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')

    # 2. Magnitude
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(magnitude, origin='lower', cmap='hot', interpolation='nearest')
    ax2.set_title(f'||T|| Magnitude', fontsize=12, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2)

    # 3. Divergence
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(divergence, origin='lower', cmap='RdBu_r', interpolation='nearest',
                     vmin=-np.percentile(np.abs(divergence), 95),
                     vmax=np.percentile(np.abs(divergence), 95))
    ax3.set_title(f'Divergence (∇·T)', fontsize=12, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3)

    # 4. Curl
    ax4 = fig.add_subplot(gs[1, 0])
    im4 = ax4.imshow(curl, origin='lower', cmap='RdBu_r', interpolation='nearest',
                     vmin=-np.percentile(np.abs(curl), 95),
                     vmax=np.percentile(np.abs(curl), 95))
    ax4.set_title(f'Curl (∇×T)_z', fontsize=12, fontweight='bold')
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4)

    # 5. Laplacian magnitude (roughness indicator)
    ax5 = fig.add_subplot(gs[1, 1])
    im5 = ax5.imshow(laplacian, origin='lower', cmap='inferno', interpolation='nearest')
    ax5.set_title(f'||∇²T|| (Roughness)', fontsize=12, fontweight='bold')
    ax5.axis('off')
    plt.colorbar(im5, ax=ax5)

    # 6. Statistics text
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')

    stats_text = f"""Loss: {loss:.6e}

Magnitude Stats:
  Mean: {stats['magnitude_mean']:.6f}
  Std:  {stats['magnitude_std']:.6f}
  Max:  {stats['magnitude_max']:.6f}

Divergence Stats:
  Mean |∇·T|: {stats['divergence_mean']:.6f}
  Std:  {stats['divergence_std']:.6f}

Curl Stats:
  Mean |∇×T|: {stats['curl_mean']:.6f}
  Std:  {stats['curl_std']:.6f}

Roughness (Laplacian):
  Mean ||∇²T||: {stats['laplacian_mean']:.6f}
  Max:  {stats['laplacian_max']:.6f}
"""

    ax6.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
             verticalalignment='center', transform=ax6.transAxes)

    plt.suptitle(f'T Vector Field Analysis - Step {step}', fontsize=16, fontweight='bold')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved T field visualization to {save_path}")
    plt.close()


def find_next_results_dir(base_path='/home/spud/IFSOpt/results'):
    """Find the next available results directory."""
    os.makedirs(base_path, exist_ok=True)
    i = 1
    while True:
        results_dir = os.path.join(base_path, str(i))
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
            return results_dir
        i += 1


def main():
    print("=" * 80)
    print(" T VECTOR FIELD VISUALIZATION TEST")
    print("=" * 80)
    print(f" JAX backend: {jax.default_backend().upper()}")
    print(f" JAX version: {jax.__version__}")
    print("=" * 80)
    print()

    # ============================================================================
    # Configuration
    # ============================================================================
    d = 256
    n_transforms = 5
    num_steps = 200

    # MMD parameters
    bandwidths = (2.0, 5.0, 10.0, 20.0)

    # Learning rates
    lr_p = 0.01
    lr_A = 0.0001
    lr_b = 0.001

    vis_freq = 20  # Visualize T every 20 steps
    verbose_freq = 10

    results_dir = find_next_results_dir()
    print(f"Results will be saved to: {results_dir}")
    print()

    print("Configuration:")
    print(f"  Grid size: {d}×{d}")
    print(f"  Number of IFS maps: {n_transforms}")
    print(f"  Optimization steps: {num_steps}")
    print(f"  MMD bandwidths: {bandwidths}")
    print(f"  Learning rates: lr_p={lr_p}, lr_A={lr_A}, lr_b={lr_b}")
    print(f"  Updating: A=True, b=True, p=True (full optimization)")
    print(f"  Visualization frequency: every {vis_freq} steps")
    print()

    # ============================================================================
    # Generate Target and Initialize IFS
    # ============================================================================
    print("[1] Generating target measure from known IFS...")
    key = jax.random.PRNGKey(42)
    key, subkey = jax.random.split(key)

    F_target, p_target = create_target_ifs(subkey, n=n_transforms)

    # Compute target using fixed measure solver
    fixed_solver = FixedMeasureSolver(d=d, eps=1e-6)
    fixed_solver.warmup(n_transforms=n_transforms, verbose=False)
    target = fixed_solver.solve(F=[F_target[i] for i in range(n_transforms)], p=p_target, verbose=False)
    target = target / target.sum()

    print(f"  Target generated: {target.shape}, sum={float(target.sum()):.10f}")
    print()

    print("[2] Initializing IFS with random parameters...")
    key, subkey = jax.random.split(key)
    F_init, p_init = create_random_ifs(subkey, n=n_transforms)
    print(f"  F_init: {F_init.shape}")
    print(f"  p_init: {p_init}")
    print()

    # ============================================================================
    # Setup Solvers
    # ============================================================================
    print("[3] Setting up solvers...")
    print("-" * 80)

    # Surrogate gradient solver
    grad_solver = SurrogateGradientSolver(d=d)
    grad_solver.warmup(n_transforms=n_transforms, verbose=False)
    print("  ✓ Surrogate gradient solver initialized")

    # Parameter updater (all updates enabled)
    updater = ParameterUpdater(
        d=d,
        default_lr_p=lr_p,
        default_lr_A=lr_A,
        default_lr_b=lr_b,
        check_gradients=False,
        update_A=True,   # Enable A updates (this is what's unstable)
        update_b=True,   # Enable b updates
        update_p=True    # Enable p updates
    )
    updater.warmup(n_transforms=n_transforms, verbose=False)
    print("  ✓ Parameter updater initialized (all parameters updating)")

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
    # Optimization Loop with T Visualization
    # ============================================================================
    print("[4] Running optimization with T field visualization...")
    print("=" * 80)

    F = F_init
    p = p_init

    history = {
        'losses': [],
        'times': []
    }
    T_stats_history = []

    print(f"{'Step':>6} | {'Loss':>12} | {'T_mag_mean':>12} | {'T_roughness':>12} | {'Time':>10}")
    print("-" * 80)

    start_total = time.perf_counter()

    for step in range(num_steps):
        step_start = time.perf_counter()

        # Compute current measure
        rho_F = fixed_solver.solve(F=[F[i] for i in range(n_transforms)], p=p, verbose=False)

        # Compute MMD loss and potential
        loss, phi = compute_mmd_loss_and_potential(rho_F, target, kernel_ffts, len(bandwidths))

        # Compute auxiliary potential and T (gradient field)
        psi_flat = compute_auxiliary_potential(
            phi.ravel(), num_iterations=20, side_length=d
        )
        T = compute_gradient_field(psi_flat, side_length=d)
        T.block_until_ready()

        # Compute surrogate gradients
        grad_F = grad_solver.compute_F_gradients(F, p, T, rho_F, verbose=False)
        grad_p = grad_solver.compute_p_gradient(F, rho_F, psi_flat.reshape(d, d), verbose=False)

        # Update parameters (gradient descent)
        F = updater.update_F(F, -grad_F, verbose=False)
        p = updater.update_p(p, -grad_p, verbose=False)

        # Ensure arrays are materialized
        F.block_until_ready()
        p.block_until_ready()

        step_time = time.perf_counter() - step_start

        # Record history
        history['losses'].append(float(loss))
        history['times'].append(step_time)

        # Memory management
        optimize_memory_for_loop(step, sync_freq=10, gc_freq=100)

        # Periodically extract and visualize T
        if step % vis_freq == 0 or step == num_steps - 1:
            # Compute T statistics
            stats, _, _, _, _ = compute_vector_field_stats(T)
            T_stats_history.append(stats)

            # Visualize
            plot_vector_field(
                T, step, float(loss), stats,
                save_path=os.path.join(results_dir, f'T_field_step_{step:05d}.png'),
                subsample=8
            )

            print(f"{step:6d} | {float(loss):12.6e} | {stats['magnitude_mean']:12.6f} | "
                  f"{stats['laplacian_mean']:12.6e} | {step_time*1000:9.2f}ms")
        elif step % verbose_freq == 0:
            print(f"{step:6d} | {float(loss):12.6e} | {'---':>12} | {'---':>12} | {step_time*1000:9.2f}ms")

    total_time = time.perf_counter() - start_total

    print("-" * 80)
    print()

    # ============================================================================
    # Plot T Statistics Over Time
    # ============================================================================
    print("[5] Plotting T field evolution over time...")

    steps_vis = [i * vis_freq for i in range(len(T_stats_history))]
    if steps_vis[-1] != num_steps - 1:
        steps_vis[-1] = num_steps - 1  # Adjust last step

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Magnitude
    ax1 = axes[0, 0]
    mag_means = [s['magnitude_mean'] for s in T_stats_history]
    mag_stds = [s['magnitude_std'] for s in T_stats_history]
    ax1.plot(steps_vis, mag_means, 'b-', linewidth=2, label='Mean')
    ax1.fill_between(steps_vis,
                      [m - s for m, s in zip(mag_means, mag_stds)],
                      [m + s for m, s in zip(mag_means, mag_stds)],
                      alpha=0.3, color='b')
    ax1.set_xlabel('Step')
    ax1.set_ylabel('||T||')
    ax1.set_title('T Magnitude Evolution')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Divergence
    ax2 = axes[0, 1]
    div_means = [s['divergence_mean'] for s in T_stats_history]
    ax2.plot(steps_vis, div_means, 'r-', linewidth=2)
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Mean |∇·T|')
    ax2.set_title('Divergence Evolution')
    ax2.grid(True, alpha=0.3)

    # Curl
    ax3 = axes[1, 0]
    curl_means = [s['curl_mean'] for s in T_stats_history]
    ax3.plot(steps_vis, curl_means, 'g-', linewidth=2)
    ax3.set_xlabel('Step')
    ax3.set_ylabel('Mean |∇×T|')
    ax3.set_title('Curl Evolution')
    ax3.grid(True, alpha=0.3)

    # Roughness (Laplacian)
    ax4 = axes[1, 1]
    lap_means = [s['laplacian_mean'] for s in T_stats_history]
    lap_maxs = [s['laplacian_max'] for s in T_stats_history]
    ax4.semilogy(steps_vis, lap_means, 'purple', linewidth=2, label='Mean')
    ax4.semilogy(steps_vis, lap_maxs, 'orange', linewidth=2, label='Max')
    ax4.set_xlabel('Step')
    ax4.set_ylabel('||∇²T||')
    ax4.set_title('Roughness Evolution (log scale)')
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'T_field_stats_evolution.png'), dpi=150, bbox_inches='tight')
    print(f"  Saved T stats evolution to {results_dir}/T_field_stats_evolution.png")
    plt.close()

    # ============================================================================
    # Results Summary
    # ============================================================================
    print()
    print("=" * 80)
    print(" TEST COMPLETE!")
    print("=" * 80)
    print(f"""
Results saved to: {results_dir}
-----------------------------------
- T_field_step_*.png - Vector field visualizations at {vis_freq}-step intervals
- T_field_stats_evolution.png - Evolution of T statistics over time

Performance:
------------
Total time: {total_time:.2f}s
Average step time: {np.mean(history['times'])*1000:.2f}ms

Loss Evolution:
---------------
Initial loss: {history['losses'][0]:.6e}
Final loss:   {history['losses'][-1]:.6e}
Change:       {((history['losses'][-1] - history['losses'][0]) / history['losses'][0] * 100):.2f}%

T Field Diagnostics:
--------------------
The visualizations show:
1. Quiver plot: Direction and magnitude of T = ∇ψ
2. Magnitude heatmap: ||T|| at each point
3. Divergence: ∇·T (sources/sinks in the field)
4. Curl: ∇×T (rotation in the field)
5. Laplacian: ||∇²T|| (roughness/discontinuity measure)

HIGH ROUGHNESS (large Laplacian values) indicates instability in F optimization.
Watch for:
- Increasing roughness over time (growing Laplacian values)
- Discontinuities or sharp spikes in the vector field
- Wild oscillations in magnitude
- Extreme gradients that could cause numerical issues
""")


if __name__ == "__main__":
    main()
