#!/usr/bin/env python3
"""
Complete pipeline example: Fixed Measure → Surrogate Gradients → Parameter Update

This demonstrates the full optimization loop:
1. Compute fixed measure ρ_F
2. Compute surrogate gradients for p
3. Update p using mirror descent
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import time
from fixed_measure import FixedMeasureSolver
from surrogate_gradients import SurrogateGradientSolver, compute_auxiliary_potential, compute_gradient_field
from parameter_update import ParameterUpdater


def main():
    print("=" * 70)
    print("FULL PIPELINE INTEGRATION TEST")
    print("=" * 70)
    print(f"JAX backend: {jax.default_backend().upper()}\n")

    # ========================================================================
    # Configuration
    # ========================================================================
    d = 256  # Grid dimension
    n_transforms = 3  # Number of IFS transformations
    n_steps = 10  # Optimization steps

    print("Configuration:")
    print(f"  Grid size: {d}x{d}")
    print(f"  Number of transforms: {n_transforms}")
    print(f"  Optimization steps: {n_steps}\n")

    # ========================================================================
    # Initialize All Solvers
    # ========================================================================
    print("[1] Initializing solvers...")
    print("-" * 70)

    # Fixed measure solver
    fixed_solver = FixedMeasureSolver(d=d, eps=1e-6)
    fixed_solver.warmup(n_transforms=n_transforms, verbose=False)
    print("✓ Fixed measure solver initialized")

    # Surrogate gradient solver
    grad_solver = SurrogateGradientSolver(d=d)
    grad_solver.warmup(n_transforms=n_transforms, verbose=False)
    print("✓ Surrogate gradient solver initialized")

    # Parameter updater
    updater = ParameterUpdater(default_lr_p=0.01, check_gradients=True)
    updater.warmup(n_transforms=n_transforms, verbose=False)
    print("✓ Parameter updater initialized\n")

    # ========================================================================
    # Initialize IFS (Sierpinski Triangle)
    # ========================================================================
    print("[2] Setting up initial IFS...")
    print("-" * 70)

    F = [
        jnp.array([[0.5, 0.0, 0.0],
                   [0.0, 0.5, 0.0],
                   [0.0, 0.0, 1.0]], dtype=jnp.float32),
        jnp.array([[0.5, 0.0, 0.5],
                   [0.0, 0.5, 0.0],
                   [0.0, 0.0, 1.0]], dtype=jnp.float32),
        jnp.array([[0.5, 0.0, 0.0],
                   [0.0, 0.5, 0.5],
                   [0.0, 0.0, 1.0]], dtype=jnp.float32)
    ]
    F_jax = jnp.stack(F, axis=0)

    # Start with non-uniform probabilities to make optimization interesting
    p = jnp.array([0.5, 0.3, 0.2], dtype=jnp.float32)
    print(f"Initial p: {p}")
    print(f"Sum: {jnp.sum(p):.6f}\n")

    # ========================================================================
    # Optimization Loop
    # ========================================================================
    print("[3] Running optimization loop...")
    print("-" * 70)
    print(f"{'Step':>4} | {'Fixed Time':>11} | {'Grad Time':>10} | "
          f"{'Update Time':>12} | {'p[0]':>8} | {'p[1]':>8} | {'p[2]':>8}")
    print("-" * 70)

    times_fixed = []
    times_grad = []
    times_update = []

    for step in range(n_steps):
        # Step 1: Compute fixed measure
        start = time.perf_counter()
        rho_F = fixed_solver.solve(F=F, p=p, verbose=False)
        time_fixed = time.perf_counter() - start
        times_fixed.append(time_fixed)

        # Step 2: Compute surrogate gradients
        # (In real use, you'd get phi from Sinkhorn solver)
        # For this demo, we use dummy potentials
        phi_flat = jnp.ones(d * d, dtype=jnp.float32) * 0.1
        psi_flat = compute_auxiliary_potential(phi_flat, num_iterations=20, side_length=d)
        T = compute_gradient_field(psi_flat, side_length=d)
        psi = psi_flat.reshape(d, d)

        start = time.perf_counter()
        grad_p = grad_solver.compute_p_gradient(F_jax, rho_F, psi, verbose=False)
        time_grad = time.perf_counter() - start
        times_grad.append(time_grad)

        # Step 3: Update p with mirror descent
        # Use negative gradient for descent direction
        start = time.perf_counter()
        p = updater.update_p(p, -grad_p, verbose=False)
        time_update = time.perf_counter() - start
        times_update.append(time_update)

        # Report
        print(f"{step:4d} | {time_fixed*1000:8.2f} ms | {time_grad*1000:7.2f} ms | "
              f"{time_update*1e6:9.1f} µs | {p[0]:.6f} | {p[1]:.6f} | {p[2]:.6f}")

    print("-" * 70)
    print()

    # ========================================================================
    # Performance Summary
    # ========================================================================
    print("[4] Performance Summary")
    print("-" * 70)

    times_fixed = np.array(times_fixed)
    times_grad = np.array(times_grad)
    times_update = np.array(times_update)

    total_time = np.sum(times_fixed + times_grad + times_update)

    print(f"Fixed Measure Computation:")
    print(f"  Mean: {np.mean(times_fixed)*1000:.2f} ms")
    print(f"  Total: {np.sum(times_fixed):.3f} s")
    print()

    print(f"Gradient Computation:")
    print(f"  Mean: {np.mean(times_grad)*1000:.2f} ms")
    print(f"  Total: {np.sum(times_grad):.3f} s")
    print()

    print(f"Parameter Update:")
    print(f"  Mean: {np.mean(times_update)*1e6:.1f} µs")
    print(f"  Total: {np.sum(times_update)*1000:.2f} ms")
    print()

    print(f"Total Pipeline Time: {total_time:.3f} s")
    print(f"Average per step: {total_time/n_steps*1000:.2f} ms")
    print()

    # Breakdown
    pct_fixed = np.sum(times_fixed) / total_time * 100
    pct_grad = np.sum(times_grad) / total_time * 100
    pct_update = np.sum(times_update) / total_time * 100

    print(f"Time Breakdown:")
    print(f"  Fixed measure: {pct_fixed:.1f}%")
    print(f"  Gradients:     {pct_grad:.1f}%")
    print(f"  Updates:       {pct_update:.1f}%")
    print()

    # ========================================================================
    # Verify Results
    # ========================================================================
    print("[5] Verification")
    print("-" * 70)

    print(f"Final p: {p}")
    print(f"Sum: {jnp.sum(p):.10f}")
    print(f"All positive: {jnp.all(p > 0)}")
    print(f"Min value: {jnp.min(p):.6e}")

    assert jnp.allclose(jnp.sum(p), 1.0, atol=1e-6), "p should sum to 1"
    assert jnp.all(p >= updater.min_prob), "All components should be >= min_prob"
    print("✓ All constraints satisfied\n")

    # ========================================================================
    # Summary
    # ========================================================================
    print("=" * 70)
    print("PIPELINE TEST COMPLETED")
    print("=" * 70)
    print(f"""
Results:
  - Successfully completed {n_steps} optimization steps
  - Average step time: {total_time/n_steps*1000:.2f} ms
  - Parameter update is {pct_update:.2f}% of total time (very fast!)
  - All probability constraints maintained

Performance Characteristics:
  - Fixed measure computation: ~{np.mean(times_fixed)*1000:.1f} ms (dominant cost)
  - Gradient computation: ~{np.mean(times_grad)*1000:.1f} ms
  - Parameter update: ~{np.mean(times_update)*1e6:.1f} µs (negligible)

The parameter update is extremely fast compared to other pipeline components,
which means it won't be a bottleneck in your optimization loop!

Next Steps:
  1. Replace dummy potentials with real Sinkhorn solver output
  2. Add target measure and loss monitoring
  3. Implement convergence criteria
  4. Add F parameter updates (future work)
  5. Test with real IFS optimization problems
""")


if __name__ == "__main__":
    main()
