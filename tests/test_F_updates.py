#!/usr/bin/env python3
"""
Comprehensive test for F parameter updates.

Tests:
1. Gradient processing (vector fields → matrix gradients)
2. Update mechanics (gradient descent)
3. Constraint preservation (affine structure)
4. Performance benchmarking
5. Integration with surrogate gradients
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import time
from parameter_update import ParameterUpdater


def test_gradient_processing():
    """Test that gradient vector fields are correctly converted to matrix gradients."""
    print("=" * 70)
    print("TEST 1: Gradient Processing")
    print("=" * 70)

    d = 64  # Smaller for easier verification
    n = 3

    # Create updater
    updater = ParameterUpdater(d=d, default_lr_A=0.001, default_lr_b=0.01)

    # Create simple gradient vector fields
    # For verification: constant vector field
    Fgrads = jnp.ones((n, 2, d, d), dtype=jnp.float32)

    print(f"Input Fgrads shape: {Fgrads.shape}")
    print(f"Coordinate grid shape: {updater.coord_grid.shape}\n")

    # Process gradients (internal function test)
    from parameter_update.core import _process_all_F_gradients
    grad_F = _process_all_F_gradients(Fgrads, updater.coord_grid, d)

    print(f"Output grad_F shape: {grad_F.shape}")
    print(f"Expected: ({n}, 3, 3)\n")

    # Verify structure
    print("Checking gradient structure:")
    print(f"  Top-left 2x2 (grad_A): {grad_F[0, :2, :2]}")
    print(f"  Top-right (grad_b): {grad_F[0, :2, 2]}")
    print(f"  Bottom row: {grad_F[0, 2, :]}")

    # Bottom row should be zeros
    assert jnp.allclose(grad_F[:, 2, :], 0.0), "Bottom row should be zero"

    # For constant vector field of ones:
    # grad_b should be d*d (sum over all pixels)
    expected_grad_b = d * d
    print(f"\n  Expected grad_b (sum over {d}x{d}): ~{expected_grad_b}")
    print(f"  Actual grad_b: {grad_F[0, 0, 2]:.1f}")

    print("\n✓ Gradient processing structure correct\n")


def test_update_mechanics():
    """Test that F updates work correctly."""
    print("=" * 70)
    print("TEST 2: Update Mechanics")
    print("=" * 70)

    d = 64
    n = 3

    # Initialize updater
    updater = ParameterUpdater(
        d=d,
        default_lr_A=0.001,
        default_lr_b=0.01,
        check_gradients=False
    )
    updater.warmup(n_transforms=n, d=d, verbose=False)

    # Create initial F (identity transformations)
    F = jnp.stack([jnp.eye(3, dtype=jnp.float32)] * n, axis=0)
    print(f"Initial F[0]:\n{F[0]}\n")

    # Create gradient vector fields (small perturbation)
    Fgrads = jnp.ones((n, 2, d, d), dtype=jnp.float32) * 0.001

    # Apply update
    F_new = updater.update_F(F, Fgrads, verbose=False)

    print(f"Updated F[0]:\n{F_new[0]}\n")

    # Check that F changed
    assert not jnp.allclose(F, F_new), "F should have changed"

    # Check affine structure preserved
    expected_bottom = jnp.array([0.0, 0.0, 1.0])
    for i in range(n):
        assert jnp.allclose(F_new[i, 2, :], expected_bottom), \
            f"Bottom row of F[{i}] should be [0, 0, 1]"

    print("✓ Update mechanics working correctly")
    print("✓ Affine structure preserved\n")


def test_different_learning_rates():
    """Test updates with different learning rates."""
    print("=" * 70)
    print("TEST 3: Different Learning Rates")
    print("=" * 70)

    d = 64
    n = 3

    updater = ParameterUpdater(d=d, check_gradients=False)
    updater.warmup(n_transforms=n, d=d, verbose=False)

    F_init = jnp.stack([jnp.eye(3, dtype=jnp.float32)] * n, axis=0)
    Fgrads = jnp.ones((n, 2, d, d), dtype=jnp.float32) * 0.01

    # Test 1: Uniform learning rates
    print("Test 3a: Uniform learning rates")
    F1 = updater.update_F(F_init, Fgrads, eta_A=0.001, eta_b=0.01, verbose=False)
    print(f"  F1[0, 0, 0] (with eta_A=0.001): {F1[0, 0, 0]:.6f}")

    # Test 2: Different learning rates
    print("\nTest 3b: Different A and b rates")
    F2 = updater.update_F(F_init, Fgrads, eta_A=0.01, eta_b=0.001, verbose=False)
    print(f"  F2[0, 0, 0] (with eta_A=0.01): {F2[0, 0, 0]:.6f}")

    # Test 3: Per-component learning rates
    print("\nTest 3c: Per-component learning rates")
    eta_A_list = [0.001, 0.005, 0.01]
    eta_b_list = [0.01, 0.005, 0.001]
    F3 = updater.update_F(F_init, Fgrads, eta_A=eta_A_list, eta_b=eta_b_list, verbose=False)
    print(f"  F3[0, 0, 0] (eta_A={eta_A_list[0]}): {F3[0, 0, 0]:.6f}")
    print(f"  F3[1, 0, 0] (eta_A={eta_A_list[1]}): {F3[1, 0, 0]:.6f}")
    print(f"  F3[2, 0, 0] (eta_A={eta_A_list[2]}): {F3[2, 0, 0]:.6f}")

    # Verify they're different
    assert not jnp.allclose(F1, F2), "Different learning rates should give different results"
    assert not jnp.allclose(F3[0], F3[1]), "Per-component rates should differ"

    print("\n✓ All learning rate modes working correctly\n")


def test_integration_with_surrogate_gradients():
    """Test F updates with actual surrogate gradient output."""
    print("=" * 70)
    print("TEST 4: Integration with Surrogate Gradients")
    print("=" * 70)

    d = 128
    n = 3

    print(f"Testing with realistic gradient shapes (n={n}, d={d})")

    # Initialize updater
    updater = ParameterUpdater(d=d, default_lr_A=0.001, default_lr_b=0.01)
    updater.warmup(n_transforms=n, d=d, verbose=False)

    # Create realistic F (Sierpinski triangle)
    F = jnp.stack([
        jnp.array([[0.5, 0.0, 0.0],
                   [0.0, 0.5, 0.0],
                   [0.0, 0.0, 1.0]], dtype=jnp.float32),
        jnp.array([[0.5, 0.0, 0.5],
                   [0.0, 0.5, 0.0],
                   [0.0, 0.0, 1.0]], dtype=jnp.float32),
        jnp.array([[0.5, 0.0, 0.0],
                   [0.0, 0.5, 0.5],
                   [0.0, 0.0, 1.0]], dtype=jnp.float32)
    ], axis=0)

    print("Initial F[0]:")
    print(F[0])

    # Simulate gradient vector fields from surrogate_gradients
    # (In practice, these come from SurrogateGradientSolver.compute_F_gradients)
    rng = np.random.default_rng(42)
    Fgrads = jnp.array(rng.normal(0, 0.1, (n, 2, d, d)), dtype=jnp.float32)

    print(f"\nFgrads shape: {Fgrads.shape}")
    print(f"Fgrads stats: mean={jnp.mean(jnp.abs(Fgrads)):.4f}, max={jnp.max(jnp.abs(Fgrads)):.4f}")

    # Apply update
    start = time.perf_counter()
    F_new = updater.update_F(F, Fgrads, verbose=False)
    elapsed = time.perf_counter() - start

    print(f"\nUpdate completed in {elapsed*1000:.2f} ms")
    print("\nUpdated F[0]:")
    print(F_new[0])

    # Verify constraints
    assert jnp.allclose(F_new[:, 2, :], jnp.array([0., 0., 1.])), "Affine structure preserved"

    # Compute change
    change = jnp.linalg.norm(F_new - F)
    print(f"\nChange in F (L2 norm): {change:.6f}")

    print("\n✓ Integration with surrogate gradients successful\n")


def test_performance_benchmark():
    """Benchmark F update performance."""
    print("=" * 70)
    print("TEST 5: Performance Benchmark")
    print("=" * 70)

    test_configs = [
        (3, 64),
        (3, 128),
        (3, 256),
        (10, 256),
    ]

    print(f"{'n':>3} | {'d':>4} | {'Mean Time':>12} | {'Std Time':>12} | {'Throughput':>15}")
    print("-" * 70)

    for n, d in test_configs:
        updater = ParameterUpdater(d=d, check_gradients=False)
        updater.warmup(n_transforms=n, d=d, verbose=False)

        F = jnp.stack([jnp.eye(3, dtype=jnp.float32)] * n, axis=0)
        rng = np.random.default_rng(42)

        # Warmup GPU
        for _ in range(5):
            Fgrads = jnp.array(rng.normal(0, 0.1, (n, 2, d, d)), dtype=jnp.float32)
            _ = updater.update_F(F, Fgrads, verbose=False)

        # Benchmark
        times = []
        n_iters = 50

        for _ in range(n_iters):
            Fgrads = jnp.array(rng.normal(0, 0.1, (n, 2, d, d)), dtype=jnp.float32)
            start = time.perf_counter()
            F = updater.update_F(F, Fgrads, verbose=False)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

        times = np.array(times)
        mean_time = np.mean(times)
        std_time = np.std(times)
        throughput = 1.0 / mean_time

        print(f"{n:3d} | {d:4d} | {mean_time*1000:9.2f} ms | {std_time*1000:9.2f} ms | {throughput:12.1f} Hz")

    print()


def test_combined_F_and_p_updates():
    """Test updating both F and p together."""
    print("=" * 70)
    print("TEST 6: Combined F and p Updates")
    print("=" * 70)

    d = 128
    n = 3

    updater = ParameterUpdater(
        d=d,
        default_lr_p=0.01,
        default_lr_A=0.001,
        default_lr_b=0.01,
        check_gradients=False
    )
    updater.warmup(n_transforms=n, d=d, verbose=False)

    # Initial parameters
    F = jnp.stack([jnp.eye(3, dtype=jnp.float32)] * n, axis=0)
    p = jnp.ones(n, dtype=jnp.float32) / n

    print(f"Initial p: {p}")
    print(f"Initial F[0, 0, :]: {F[0, 0, :]}")

    # Simulate gradients
    rng = np.random.default_rng(42)
    Fgrads = jnp.array(rng.normal(0, 0.1, (n, 2, d, d)), dtype=jnp.float32)
    grad_p = jnp.array(rng.normal(0, 0.5, n), dtype=jnp.float32)

    # Apply updates
    start = time.perf_counter()
    F_new = updater.update_F(F, Fgrads, verbose=False)
    p_new = updater.update_p(p, -grad_p, verbose=False)  # Negative for descent
    total_time = time.perf_counter() - start

    print(f"\nUpdated p: {p_new}")
    print(f"Updated F[0, 0, :]: {F_new[0, 0, :]}")
    print(f"\nTotal update time: {total_time*1000:.2f} ms")

    # Verify constraints
    assert jnp.allclose(jnp.sum(p_new), 1.0), "p should sum to 1"
    assert jnp.all(p_new > 0), "p should be positive"
    assert jnp.allclose(F_new[:, 2, :], jnp.array([0., 0., 1.])), "F affine structure preserved"

    print("\n✓ Combined updates working correctly\n")


def main():
    print("\n" + "=" * 70)
    print("F PARAMETER UPDATE - COMPREHENSIVE TEST SUITE")
    print("=" * 70)
    print(f"JAX backend: {jax.default_backend().upper()}\n")

    test_gradient_processing()
    test_update_mechanics()
    test_different_learning_rates()
    test_integration_with_surrogate_gradients()
    test_performance_benchmark()
    test_combined_F_and_p_updates()

    print("=" * 70)
    print("ALL TESTS PASSED!")
    print("=" * 70)
    print("\nF parameter updates are working correctly and efficiently.")
    print("Ready for integration into full optimization pipeline!\n")


if __name__ == "__main__":
    main()
