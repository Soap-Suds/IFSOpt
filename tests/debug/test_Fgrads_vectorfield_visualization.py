#!/usr/bin/env python3
"""
F Gradients Vector Field Visualization Test
============================================

Test that visualizes the individual F gradient vector fields at intervals during optimization.
This shows the gradient contribution from each IFS map separately.

The test:
1. Generates a target measure from a known 3-map IFS
2. Runs optimization with F updates enabled
3. At regular intervals, saves visualizations of:
   - Each map's gradient vector field (quiver plot)
   - Each map's gradient magnitude (heatmap)
   - Each map's gradient divergence (to measure smoothness)

This helps identify which specific IFS maps have unstable/rough gradients.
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


def create_target_ifs(key, n=3):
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


def create_random_ifs(key, n=3):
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


def compute_single_gradient_field_stats(grad_field):
    """
    Compute statistics for a single gradient vector field (2, d, d).

    Args:
        grad_field: Vector field (2, d, d) where [0] is y-component, [1] is x-component

    Returns:
        stats: Dictionary with various measures of field properties
    """
    grad_y, grad_x = grad_field[0], grad_field[1]

    # Magnitude
    magnitude = jnp.sqrt(grad_y**2 + grad_x**2)

    # Compute spatial gradients
    grad_gy_y, grad_gy_x = jnp.gradient(grad_y)
    grad_gx_y, grad_gx_x = jnp.gradient(grad_x)

    # Divergence: ∇·grad = ∂grad_x/∂x + ∂grad_y/∂y
    divergence = grad_gx_x + grad_gy_y

    stats = {
        'magnitude_mean': float(jnp.mean(magnitude)),
        'magnitude_std': float(jnp.std(magnitude)),
        'magnitude_max': float(jnp.max(magnitude)),
        'magnitude_min': float(jnp.min(magnitude)),
        'divergence_mean': float(jnp.mean(divergence)),
        'divergence_std': float(jnp.std(divergence)),
        'divergence_absmax': float(jnp.max(jnp.abs(divergence))),
    }

    return stats, magnitude, divergence


def plot_Fgrads_vector_fields(Fgrads, step, loss, save_path=None, subsample=8):
    """
    Visualize all F gradient vector fields side by side.

    Args:
        Fgrads: Gradient vector fields (n, 2, d, d) for n maps
        step: Current optimization step
        loss: Current loss value
        save_path: Path to save the figure
        subsample: Factor to subsample vectors for quiver plot
    """
    # Convert to numpy arrays to ensure compatibility
    Fgrads_np = np.array(Fgrads)
    n_maps = Fgrads_np.shape[0]
    d = Fgrads_np.shape[2]

    # Create figure with 3 rows (vector field, magnitude, divergence) x n_maps columns
    fig = plt.figure(figsize=(7 * n_maps, 16))
    gs = fig.add_gridspec(3, n_maps, hspace=0.3, wspace=0.3)

    # Create coordinate grids for quiver plot
    y_coords = np.linspace(0, 1, d)
    x_coords = np.linspace(0, 1, d)
    X, Y = np.meshgrid(x_coords, y_coords)

    # Subsample for quiver plot
    X_sub = X[::subsample, ::subsample]
    Y_sub = Y[::subsample, ::subsample]

    # Process each map
    for map_idx in range(n_maps):
        grad_field = Fgrads_np[map_idx]  # (2, d, d)
        stats, magnitude, divergence = compute_single_gradient_field_stats(grad_field)

        # Convert to numpy
        magnitude_np = np.array(magnitude)
        divergence_np = np.array(divergence)

        grad_y, grad_x = grad_field[0], grad_field[1]
        grad_x_sub = grad_x[::subsample, ::subsample]
        grad_y_sub = grad_y[::subsample, ::subsample]

        # Row 1: Vector field (quiver plot)
        ax1 = fig.add_subplot(gs[0, map_idx])
        magnitude_sub = np.sqrt(grad_x_sub**2 + grad_y_sub**2)

        # Only plot if there are non-zero vectors
        max_mag = np.max(np.abs(magnitude_sub))
        if max_mag > 1e-10:
            ax1.quiver(X_sub, Y_sub, grad_x_sub, grad_y_sub,
                       magnitude_sub, cmap='viridis', scale=None, scale_units='xy')
        else:
            ax1.text(0.5, 0.5, 'Near-zero gradients',
                    transform=ax1.transAxes, ha='center', va='center')
        ax1.set_aspect('equal')
        ax1.set_title(f'Map {map_idx} Gradient Field\n(Step {step})',
                      fontsize=11, fontweight='bold')
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')

        # Add statistics text
        stats_str = f"mag: {stats['magnitude_mean']:.2e}±{stats['magnitude_std']:.2e}"
        ax1.text(0.5, -0.15, stats_str, transform=ax1.transAxes,
                ha='center', fontsize=9, family='monospace')

        # Row 2: Magnitude
        ax2 = fig.add_subplot(gs[1, map_idx])
        vmin_mag = np.min(magnitude_np)
        vmax_mag = np.max(magnitude_np)

        # Handle edge case where all values are the same
        if vmax_mag - vmin_mag < 1e-10:
            vmax_mag = vmin_mag + 1e-10

        im2 = ax2.imshow(magnitude_np, origin='lower', cmap='hot',
                        interpolation='nearest', vmin=vmin_mag, vmax=vmax_mag)
        ax2.set_title(f'||∇F_{map_idx}|| Magnitude', fontsize=11, fontweight='bold')
        ax2.axis('off')
        cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        cbar2.ax.tick_params(labelsize=8)

        # Row 3: Divergence
        ax3 = fig.add_subplot(gs[2, map_idx])
        # Use symmetric colormap centered at 0
        div_absmax = np.max(np.abs(divergence_np))

        if div_absmax < 1e-10:
            # All divergence values are near zero
            vmax = 1e-10
        else:
            vmax = np.percentile(np.abs(divergence_np), 99)
            if vmax < 1e-10:
                vmax = div_absmax

        im3 = ax3.imshow(divergence_np, origin='lower', cmap='RdBu_r',
                        interpolation='nearest', vmin=-vmax, vmax=vmax)
        ax3.set_title(f'∇·(∇F_{map_idx})', fontsize=11, fontweight='bold')
        ax3.axis('off')
        cbar3 = plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
        cbar3.ax.tick_params(labelsize=8)

        # Add divergence stats
        div_str = f"div: {stats['divergence_mean']:.2e}±{stats['divergence_std']:.2e}"
        ax3.text(0.5, -0.08, div_str, transform=ax3.transAxes,
                ha='center', fontsize=9, family='monospace')

    plt.suptitle(f'Pulled-back T Fields (T∘f_i) - Step {step} (Loss: {loss:.6e})',
                 fontsize=14, fontweight='bold', y=0.995)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved Fgrads visualization to {save_path}")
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
    print(" F GRADIENTS VECTOR FIELD VISUALIZATION TEST")
    print("=" * 80)
    print(f" JAX backend: {jax.default_backend().upper()}")
    print(f" JAX version: {jax.__version__}")
    print("=" * 80)
    print()

    # ============================================================================
    # Configuration
    # ============================================================================
    d = 256
    n_transforms = 3  # Using 3 maps for clearer visualization
    num_steps = 200

    # MMD parameters
    bandwidths = (2.0, 5.0, 10.0, 20.0)

    # Learning rates (VERY SMALL to prevent NaN explosion)
    lr_p = 0.01
    lr_A = 0.000001  # Reduced by 100x
    lr_b = 0.00001   # Reduced by 100x

    vis_freq = 20  # Visualize Fgrads every 20 steps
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
    print(f"  Updating: A=True, b=True, p=FROZEN (optimal)")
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

    print("[2] Initializing IFS with random F, but CORRECT p (frozen)...")
    key, subkey = jax.random.split(key)
    F_init, _ = create_random_ifs(subkey, n=n_transforms)
    # Use the CORRECT p from the target (frozen throughout optimization)
    p_init = p_target
    print(f"  F_init: {F_init.shape} (random)")
    print(f"  p_init: {p_init} (CORRECT, frozen)")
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

    # Parameter updater (F updates enabled, p FROZEN)
    updater = ParameterUpdater(
        d=d,
        default_lr_p=lr_p,
        default_lr_A=lr_A,
        default_lr_b=lr_b,
        check_gradients=False,
        update_A=True,   # Enable A updates (this is what's unstable)
        update_b=True,   # Enable b updates
        update_p=False   # FREEZE p at optimal values
    )
    updater.warmup(n_transforms=n_transforms, verbose=False)
    print("  ✓ Parameter updater initialized (F updating, p FROZEN at optimal values)")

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
    # Optimization Loop with Fgrads Visualization
    # ============================================================================
    print("[4] Running optimization with Fgrads visualization...")
    print("=" * 80)

    F = F_init
    p = p_init

    history = {
        'losses': [],
        'times': []
    }
    Fgrads_stats_history = [[] for _ in range(n_transforms)]  # Track stats for each map

    print(f"{'Step':>6} | {'Loss':>12} | " + " | ".join([f"Map{i}_mag" for i in range(n_transforms)]) + " | {'Time':>10}")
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

        # Compute T_pulled (the pullback of T through each map) for visualization
        # This shows the actual vector field geometry without the tiny weighting factors
        from optimizer.surrogate_gradients.core import _pullback_vector_field_single
        T_pulled_all = jax.vmap(
            lambda f: _pullback_vector_field_single(T, f, grad_solver.base_grid, d)
        )(F)  # (n, 2, d, d) - unweighted pullbacks
        T_pulled_all.block_until_ready()

        # Compute actual gradients for parameter updates (these are weighted and very small)
        Fgrads = grad_solver.compute_F_gradients(F, p, T, rho_F, verbose=False)  # (n, 2, d, d)

        # Update parameters (gradient descent for F only, p stays frozen)
        F = updater.update_F(F, -Fgrads, verbose=False)
        # p remains unchanged (frozen at optimal values)

        # Ensure arrays are materialized
        F.block_until_ready()

        step_time = time.perf_counter() - step_start

        # Record history
        history['losses'].append(float(loss))
        history['times'].append(step_time)

        # Memory management
        optimize_memory_for_loop(step, sync_freq=10, gc_freq=100)

        # Periodically extract and visualize T_pulled (the unweighted gradient fields)
        if step % vis_freq == 0 or step == num_steps - 1:
            # Debug: Check if T itself is going to zero
            T_mag = float(jnp.mean(jnp.sqrt(T[0]**2 + T[1]**2)))
            T_pulled_mag = float(jnp.mean(jnp.sqrt(T_pulled_all[:, 0, :, :]**2 + T_pulled_all[:, 1, :, :]**2)))
            print(f"\n  [DEBUG] Step {step}: T_mag={T_mag:.6e}, T_pulled_mag={T_pulled_mag:.6e}, phi_range=[{float(jnp.min(phi)):.3e}, {float(jnp.max(phi)):.3e}]")

            # Compute stats for each map using T_pulled
            map_stats = []
            for map_idx in range(n_transforms):
                grad_field = T_pulled_all[map_idx]  # (2, d, d)
                stats, _, _ = compute_single_gradient_field_stats(grad_field)
                map_stats.append(stats)
                Fgrads_stats_history[map_idx].append(stats)

            # Visualize T_pulled
            plot_Fgrads_vector_fields(
                T_pulled_all, step, float(loss),
                save_path=os.path.join(results_dir, f'T_pulled_step_{step:05d}.png'),
                subsample=8
            )

            # Print with map magnitudes
            mag_str = " | ".join([f"{s['magnitude_mean']:>9.2e}" for s in map_stats])
            print(f"{step:6d} | {float(loss):12.6e} | {mag_str} | {step_time*1000:9.2f}ms")
        elif step % verbose_freq == 0:
            print(f"{step:6d} | {float(loss):12.6e} | {' | '.join(['---']*n_transforms):>9} | {step_time*1000:9.2f}ms")

    total_time = time.perf_counter() - start_total

    print("-" * 80)
    print()

    # ============================================================================
    # Plot Fgrads Statistics Over Time
    # ============================================================================
    print("[5] Plotting Fgrads evolution over time...")

    steps_vis = [i * vis_freq for i in range(len(Fgrads_stats_history[0]))]
    if steps_vis and steps_vis[-1] != num_steps - 1:
        steps_vis[-1] = num_steps - 1  # Adjust last step

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = ['blue', 'red', 'green']

    # Magnitude mean evolution
    ax1 = axes[0, 0]
    for map_idx in range(n_transforms):
        mag_means = [s['magnitude_mean'] for s in Fgrads_stats_history[map_idx]]
        ax1.semilogy(steps_vis, mag_means, color=colors[map_idx],
                     linewidth=2, label=f'Map {map_idx}')
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Mean ||∇F_i||')
    ax1.set_title('Gradient Magnitude Evolution (log scale)')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Magnitude std evolution
    ax2 = axes[0, 1]
    for map_idx in range(n_transforms):
        mag_stds = [s['magnitude_std'] for s in Fgrads_stats_history[map_idx]]
        ax2.semilogy(steps_vis, mag_stds, color=colors[map_idx],
                     linewidth=2, label=f'Map {map_idx}')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Std ||∇F_i||')
    ax2.set_title('Gradient Magnitude Std Evolution (log scale)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Divergence mean evolution
    ax3 = axes[1, 0]
    for map_idx in range(n_transforms):
        div_means = [s['divergence_mean'] for s in Fgrads_stats_history[map_idx]]
        ax3.plot(steps_vis, div_means, color=colors[map_idx],
                linewidth=2, label=f'Map {map_idx}')
    ax3.set_xlabel('Step')
    ax3.set_ylabel('Mean ∇·(∇F_i)')
    ax3.set_title('Gradient Divergence Evolution')
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # Divergence absolute max evolution
    ax4 = axes[1, 1]
    for map_idx in range(n_transforms):
        div_maxs = [s['divergence_absmax'] for s in Fgrads_stats_history[map_idx]]
        ax4.semilogy(steps_vis, div_maxs, color=colors[map_idx],
                     linewidth=2, label=f'Map {map_idx}')
    ax4.set_xlabel('Step')
    ax4.set_ylabel('Max |∇·(∇F_i)|')
    ax4.set_title('Gradient Divergence Max Evolution (log scale)')
    ax4.grid(True, alpha=0.3)
    ax4.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'Fgrads_stats_evolution.png'), dpi=150, bbox_inches='tight')
    print(f"  Saved Fgrads stats evolution to {results_dir}/Fgrads_stats_evolution.png")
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
- Fgrads_step_*.png - F gradient visualizations at {vis_freq}-step intervals
- Fgrads_stats_evolution.png - Evolution of Fgrads statistics over time

Performance:
------------
Total time: {total_time:.2f}s
Average step time: {np.mean(history['times'])*1000:.2f}ms

Loss Evolution:
---------------
Initial loss: {history['losses'][0]:.6e}
Final loss:   {history['losses'][-1]:.6e}
Change:       {((history['losses'][-1] - history['losses'][0]) / history['losses'][0] * 100):.2f}%

F Gradients Diagnostics:
-------------------------
The visualizations show for EACH IFS map:
1. Vector field: Direction and magnitude of ∇F_i
2. Magnitude: ||∇F_i|| at each point
3. Divergence: ∇·(∇F_i) (measures compression/expansion of gradient field)

Watch for:
- Large or growing gradient magnitudes (potential instability)
- Extreme divergence values (discontinuities)
- Asymmetry between maps (some maps may be more unstable than others)
- Spiky or discontinuous gradient fields
- Growing trends over time indicating divergence
""")


if __name__ == "__main__":
    main()
