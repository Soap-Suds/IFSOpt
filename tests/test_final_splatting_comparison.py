"""
Final optimized splatting comparison on Sierpinski triangle.

Based on micro-benchmark results, the baseline implementation is already well-optimized.
This test focuses on full solver comparison with the best implementation.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from functools import partial
from typing import Tuple, Dict

from optimizer.fixed_measure.utils import create_sierpinski_ifs


# ============================================================================
# Optimized Forward Splatting Implementation
# ============================================================================

@partial(jax.jit, static_argnames=['d'])
def _compute_forward_coords(base_grid: jnp.ndarray, f: jnp.ndarray, d: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Apply forward transformation and return pixel coordinates."""
    transformed = f @ base_grid.T

    scale_factor = d - 1.0
    x_pixel = (transformed[0] / transformed[2]) * scale_factor
    y_pixel = (transformed[1] / transformed[2]) * scale_factor

    return y_pixel, x_pixel


@partial(jax.jit, static_argnames=['d'])
def _single_pushforward_splat(mu: jnp.ndarray, base_grid: jnp.ndarray, f: jnp.ndarray,
                               prob: float, d: int) -> jnp.ndarray:
    """
    Optimized forward splatting pushforward.
    """
    y_pixel, x_pixel = _compute_forward_coords(base_grid, f, d)

    mass_flat = mu.ravel()

    # Bilinear splatting
    y_floor = jnp.floor(y_pixel).astype(jnp.int32)
    x_floor = jnp.floor(x_pixel).astype(jnp.int32)
    y_ceil = y_floor + 1
    x_ceil = x_floor + 1

    # Compute bilinear weights
    dy = y_pixel - y_floor
    dx = x_pixel - x_floor

    w_tl = ((1 - dy) * (1 - dx)).reshape(d, d)
    w_tr = ((1 - dy) * dx).reshape(d, d)
    w_bl = (dy * (1 - dx)).reshape(d, d)
    w_br = (dy * dx).reshape(d, d)

    # Reshape coordinates
    y_floor = y_floor.reshape(d, d)
    x_floor = x_floor.reshape(d, d)
    y_ceil = y_ceil.reshape(d, d)
    x_ceil = x_ceil.reshape(d, d)
    mass_grid = mass_flat.reshape(d, d)

    # Splat
    output_mu = jnp.zeros_like(mu)
    output_mu = output_mu.at[y_floor, x_floor].add(mass_grid * w_tl)
    output_mu = output_mu.at[y_floor, x_ceil].add(mass_grid * w_tr)
    output_mu = output_mu.at[y_ceil, x_floor].add(mass_grid * w_bl)
    output_mu = output_mu.at[y_ceil, x_ceil].add(mass_grid * w_br)

    return prob * output_mu


@partial(jax.jit, static_argnames=['d'])
def _push_forward_step_splat(mu: jnp.ndarray, base_grid: jnp.ndarray, F: jnp.ndarray,
                              p: jnp.ndarray, d: int) -> jnp.ndarray:
    """Compute full push-forward using forward splatting."""
    pushed_components = jax.vmap(
        _single_pushforward_splat, in_axes=(None, None, 0, 0, None)
    )(mu, base_grid, F, p, d)

    mu_next = jnp.sum(pushed_components, axis=0)
    return mu_next / mu_next.sum()


@partial(jax.jit, static_argnames=['d', 'eps', 'max_iterations', 'min_iterations'])
def _solve_fixed_measure_splat(F: jnp.ndarray, p: jnp.ndarray, mu_initial: jnp.ndarray,
                                base_grid: jnp.ndarray, d: int, eps: float,
                                max_iterations: int, min_iterations: int
                                ) -> Tuple[jnp.ndarray, int, float]:
    """Solve for fixed measure using forward splatting."""
    def cond_fun(state):
        _, iteration, w_inf = state
        converged = (iteration >= min_iterations) & (w_inf < eps)
        not_done = iteration < max_iterations
        return not_done & (~converged)

    def body_fun(state):
        mu, iteration, _ = state
        mu_next = _push_forward_step_splat(mu, base_grid, F, p, d)
        w_inf = jnp.max(jnp.abs(mu - mu_next))
        return mu_next, iteration + 1, w_inf

    initial_state = (mu_initial, 0, jnp.inf)
    final_mu, iters, w_inf = jax.lax.while_loop(cond_fun, body_fun, initial_state)

    return final_mu, iters, w_inf


# ============================================================================
# Inverse Pullback Implementation (Current Method)
# ============================================================================

@jax.jit
def _precompute_transforms_pullback(F: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute inverse transformations and Jacobian determinants."""
    F_inv = jnp.linalg.inv(F)
    A = F[:, :2, :2]
    jac_dets = jnp.abs(jnp.linalg.det(A))
    return F_inv, jac_dets


@partial(jax.jit, static_argnames=['d'])
def _compute_inverse_transformed_grid(base_grid: jnp.ndarray, f_inv: jnp.ndarray, d: int) -> jnp.ndarray:
    """Apply inverse transformation to base grid."""
    transformed = f_inv @ base_grid.T

    x_norm = transformed[0] / transformed[2]
    y_norm = transformed[1] / transformed[2]

    x_pixel = x_norm * (d - 1.0)
    y_pixel = y_norm * (d - 1.0)

    coords = jnp.stack([
        y_pixel.reshape(d, d),
        x_pixel.reshape(d, d)
    ], axis=0)

    return coords


@partial(jax.jit, static_argnames=['d'])
def _single_pushforward_pullback(mu: jnp.ndarray, base_grid: jnp.ndarray, f_inv: jnp.ndarray,
                                  jac_det: float, prob: float, d: int) -> jnp.ndarray:
    """Compute push-forward using inverse pullback."""
    coords = _compute_inverse_transformed_grid(base_grid, f_inv, d)

    pushed = jax.scipy.ndimage.map_coordinates(
        mu, coords, order=1, mode='constant', cval=0.0
    )

    pushed = jnp.where(jac_det > 1e-9, pushed / jac_det, pushed)

    return prob * pushed


@partial(jax.jit, static_argnames=['d'])
def _push_forward_step_pullback(mu: jnp.ndarray, base_grid: jnp.ndarray, F_inv: jnp.ndarray,
                                 jac_dets: jnp.ndarray, p: jnp.ndarray, d: int) -> jnp.ndarray:
    """Compute full push-forward using inverse pullback."""
    pushed_components = jax.vmap(
        _single_pushforward_pullback, in_axes=(None, None, 0, 0, 0, None)
    )(mu, base_grid, F_inv, jac_dets, p, d)

    mu_next = jnp.sum(pushed_components, axis=0)
    return mu_next / mu_next.sum()


@partial(jax.jit, static_argnames=['d', 'eps', 'max_iterations', 'min_iterations'])
def _solve_fixed_measure_pullback(F_inv: jnp.ndarray, jac_dets: jnp.ndarray, p: jnp.ndarray,
                                   mu_initial: jnp.ndarray, base_grid: jnp.ndarray,
                                   d: int, eps: float, max_iterations: int, min_iterations: int
                                   ) -> Tuple[jnp.ndarray, int, float]:
    """Solve for fixed measure using inverse pullback."""
    def cond_fun(state):
        _, iteration, w_inf = state
        converged = (iteration >= min_iterations) & (w_inf < eps)
        not_done = iteration < max_iterations
        return not_done & (~converged)

    def body_fun(state):
        mu, iteration, _ = state
        mu_next = _push_forward_step_pullback(mu, base_grid, F_inv, jac_dets, p, d)
        w_inf = jnp.max(jnp.abs(mu - mu_next))
        return mu_next, iteration + 1, w_inf

    initial_state = (mu_initial, 0, jnp.inf)
    final_mu, iters, w_inf = jax.lax.while_loop(cond_fun, body_fun, initial_state)

    return final_mu, iters, w_inf


# ============================================================================
# Helper Functions
# ============================================================================

def create_base_grid(d: int) -> jnp.ndarray:
    """Create base grid in homogeneous coordinates."""
    y_coords = jnp.linspace(0.0, 1.0, d, dtype=jnp.float32)
    x_coords = jnp.linspace(0.0, 1.0, d, dtype=jnp.float32)
    grid_y, grid_x = jnp.meshgrid(y_coords, x_coords, indexing='ij')

    return jnp.stack([
        grid_x.ravel(),
        grid_y.ravel(),
        jnp.ones(d * d, dtype=jnp.float32)
    ], axis=1)


def format_time(seconds: float) -> str:
    """Format time in a human-readable way."""
    if seconds < 1:
        return f"{seconds*1000:.2f} ms"
    elif seconds < 60:
        return f"{seconds:.2f} s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"


# ============================================================================
# Main Comparison Function
# ============================================================================

def run_final_comparison(d: int = 1024, eps: float = 1e-6,
                         max_iterations: int = 1000,
                         min_iterations: int = 100,
                         output_dir: str = "results/trials/final_splatting_comparison"
                         ) -> Dict:
    """Run final comparison between pullback and optimized splatting."""

    print("="*80)
    print("FINAL COMPARISON: INVERSE PULLBACK vs OPTIMIZED FORWARD SPLATTING")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Grid size: {d} × {d}")
    print(f"  Convergence threshold: {eps:.0e}")
    print(f"  Max iterations: {max_iterations}")
    print(f"  Min iterations: {min_iterations}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get Sierpinski IFS
    F, p = create_sierpinski_ifs()
    F_jax = jnp.stack(F, axis=0)

    print(f"\nIFS: Sierpinski Triangle (3 maps, p = [1/3, 1/3, 1/3])")

    # Create base grid
    print(f"\nSetup...")
    base_grid = create_base_grid(d)
    mu_initial = jnp.ones((d, d), dtype=jnp.float32) / (d * d)

    # ========================================================================
    # Method 1: Inverse Pullback (Current)
    # ========================================================================
    print(f"\n{'-'*80}")
    print("METHOD 1: INVERSE PULLBACK")
    print("-"*80)

    F_inv, jac_dets = _precompute_transforms_pullback(F_jax)

    print("  Warming up JIT...")
    _ = _solve_fixed_measure_pullback(F_inv, jac_dets, p, mu_initial, base_grid, d, eps, max_iterations, min_iterations)

    print("  Running solver...")
    start_time = time.time()
    result_pullback, iters_pullback, w_inf_pullback = _solve_fixed_measure_pullback(
        F_inv, jac_dets, p, mu_initial, base_grid, d, eps, max_iterations, min_iterations
    )
    result_pullback.block_until_ready()
    time_pullback = time.time() - start_time

    mass_pullback = result_pullback.sum()

    print(f"\n  ✓ Completed")
    print(f"    Iterations:  {iters_pullback}")
    print(f"    Total time:  {format_time(time_pullback)}")
    print(f"    Time/iter:   {format_time(time_pullback / iters_pullback)}")
    print(f"    Final W∞:    {w_inf_pullback:.2e}")
    print(f"    Mass:        {mass_pullback:.8f}")

    # ========================================================================
    # Method 2: Forward Splatting (Optimized)
    # ========================================================================
    print(f"\n{'-'*80}")
    print("METHOD 2: FORWARD SPLATTING (OPTIMIZED)")
    print("-"*80)

    print("  Warming up JIT...")
    _ = _solve_fixed_measure_splat(F_jax, p, mu_initial, base_grid, d, eps, max_iterations, min_iterations)

    print("  Running solver...")
    start_time = time.time()
    result_splatting, iters_splatting, w_inf_splatting = _solve_fixed_measure_splat(
        F_jax, p, mu_initial, base_grid, d, eps, max_iterations, min_iterations
    )
    result_splatting.block_until_ready()
    time_splatting = time.time() - start_time

    mass_splatting = result_splatting.sum()

    print(f"\n  ✓ Completed")
    print(f"    Iterations:  {iters_splatting}")
    print(f"    Total time:  {format_time(time_splatting)}")
    print(f"    Time/iter:   {format_time(time_splatting / iters_splatting)}")
    print(f"    Final W∞:    {w_inf_splatting:.2e}")
    print(f"    Mass:        {mass_splatting:.8f}")

    # ========================================================================
    # Comparison
    # ========================================================================
    print(f"\n{'='*80}")
    print("RESULTS SUMMARY")
    print("="*80)

    diff = jnp.abs(result_pullback - result_splatting)
    max_diff = jnp.max(diff)
    l2_diff = jnp.sqrt(jnp.sum(diff**2))

    speedup = time_pullback / time_splatting

    print(f"\n  Performance:")
    print(f"    Pullback:   {format_time(time_pullback):>12s}")
    print(f"    Splatting:  {format_time(time_splatting):>12s}")
    if speedup > 1.0:
        print(f"    → Splatting is {speedup:.2f}x FASTER")
    else:
        print(f"    → Pullback is {1/speedup:.2f}x faster")

    print(f"\n  Accuracy:")
    print(f"    Max difference: {max_diff:.2e}")
    print(f"    L2 difference:  {l2_diff:.2e}")

    print(f"\n  Convergence:")
    print(f"    Pullback W∞:   {w_inf_pullback:.2e}")
    print(f"    Splatting W∞:  {w_inf_splatting:.2e}")

    # Visualizations
    print(f"\n{'-'*80}")
    print("Generating visualizations...")
    print("-"*80)

    fig, axes = plt.subplots(2, 2, figsize=(16, 16))

    im0 = axes[0, 0].imshow(np.array(result_pullback), origin='lower', extent=[0, 1, 0, 1], cmap='gray_r')
    axes[0, 0].set_title(f'Inverse Pullback\n{iters_pullback} iters, {format_time(time_pullback)}', fontsize=14)
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('y')
    plt.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].imshow(np.array(result_splatting), origin='lower', extent=[0, 1, 0, 1], cmap='gray_r')
    axes[0, 1].set_title(f'Forward Splatting\n{iters_splatting} iters, {format_time(time_splatting)}', fontsize=14)
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('y')
    plt.colorbar(im1, ax=axes[0, 1])

    im2 = axes[1, 0].imshow(np.array(diff), origin='lower', extent=[0, 1, 0, 1], cmap='hot')
    axes[1, 0].set_title(f'Absolute Difference\nmax = {max_diff:.2e}', fontsize=14)
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('y')
    plt.colorbar(im2, ax=axes[1, 0])

    # Cross-section at y = 0.5
    center_idx = d // 2
    result_pullback_np = np.array(result_pullback)
    result_splatting_np = np.array(result_splatting)

    axes[1, 1].plot(result_pullback_np[center_idx, :], label='Inverse Pullback', alpha=0.8, linewidth=2)
    axes[1, 1].plot(result_splatting_np[center_idx, :], label='Forward Splatting', alpha=0.8, linewidth=2, linestyle='--')
    axes[1, 1].set_title(f'Cross-section at y = 0.5', fontsize=14)
    axes[1, 1].set_xlabel('x (pixel)')
    axes[1, 1].set_ylabel('Measure density')
    axes[1, 1].legend(fontsize=11)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    viz_path = os.path.join(output_dir, 'final_comparison.png')
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {viz_path}")
    plt.close()

    # Save summary
    summary_path = os.path.join(output_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("FINAL COMPARISON: INVERSE PULLBACK vs FORWARD SPLATTING\n")
        f.write("="*80 + "\n\n")
        f.write(f"Configuration: {d}×{d} grid, ε={eps:.0e}\n\n")
        f.write(f"Inverse Pullback:\n")
        f.write(f"  Time: {format_time(time_pullback)}\n")
        f.write(f"  Iterations: {iters_pullback}\n")
        f.write(f"  Final W∞: {w_inf_pullback:.2e}\n\n")
        f.write(f"Forward Splatting:\n")
        f.write(f"  Time: {format_time(time_splatting)}\n")
        f.write(f"  Iterations: {iters_splatting}\n")
        f.write(f"  Final W∞: {w_inf_splatting:.2e}\n\n")
        f.write(f"Speedup: {speedup:.2f}x\n")
        f.write(f"Max difference: {max_diff:.2e}\n")

    print(f"  Saved: {summary_path}")

    print(f"\n{'='*80}")
    print("DONE")
    print("="*80)

    return {
        'pullback': {'time': time_pullback, 'iters': iters_pullback, 'result': result_pullback},
        'splatting': {'time': time_splatting, 'iters': iters_splatting, 'result': result_splatting},
        'speedup': speedup,
        'max_diff': max_diff
    }


if __name__ == '__main__':
    results = run_final_comparison(
        d=1024,
        eps=1e-6,
        max_iterations=1000,
        min_iterations=100,
        output_dir='results/trials/final_splatting_comparison'
    )
