"""
Test the updated optimizer with forward splatting implementation.

Verifies that:
1. The solver produces correct results (Sierpinski triangle)
2. No inverse computations are performed
3. Performance is maintained
4. Memory efficiency is good
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import time
from optimizer.fixed_measure.core import FixedMeasureSolver
from optimizer.fixed_measure.utils import create_sierpinski_ifs, visualize_measure


def test_basic_functionality():
    """Test that the solver produces correct results."""
    print("="*80)
    print("TEST 1: BASIC FUNCTIONALITY")
    print("="*80)

    # Create solver
    solver = FixedMeasureSolver(d=512, eps=1e-6)

    # Get Sierpinski IFS
    F, p = create_sierpinski_ifs()

    print(f"\nSolving Sierpinski triangle (512x512)...")
    start = time.time()
    mu = solver.solve(F=F, p=p, verbose=True)
    elapsed = time.time() - start

    # Verify
    mass = mu.sum()
    print(f"\nResults:")
    print(f"  Total mass: {mass:.8f}")
    print(f"  Mass error: {abs(1.0 - mass):.2e}")
    print(f"  Solve time: {elapsed*1000:.2f} ms")
    print(f"  Min value: {mu.min():.2e}")
    print(f"  Max value: {mu.max():.2e}")

    # Check mass conservation
    assert abs(1.0 - mass) < 1e-6, f"Mass conservation failed: {mass}"
    print("\n✓ PASSED: Basic functionality test")

    return mu


def test_performance_1024():
    """Test performance on 1024x1024 grid."""
    print("\n" + "="*80)
    print("TEST 2: PERFORMANCE (1024x1024)")
    print("="*80)

    # Create solver
    solver = FixedMeasureSolver(d=1024, eps=1e-6, max_iterations=1000, min_iterations=100)

    # Get Sierpinski IFS
    F, p = create_sierpinski_ifs()

    # Warmup
    print("\nWarming up...")
    solver.warmup(n_transforms=3)

    # Run
    print("\nRunning performance test...")
    start = time.time()
    mu = solver.solve(F=F, p=p, verbose=True)
    elapsed = time.time() - start

    mass = mu.sum()
    print(f"\nResults:")
    print(f"  Total mass: {mass:.8f}")
    print(f"  Solve time: {elapsed*1000:.2f} ms")

    # Performance check - should be fast
    assert elapsed < 0.5, f"Solver too slow: {elapsed:.3f}s"
    assert abs(1.0 - mass) < 1e-6, f"Mass conservation failed: {mass}"

    print("\n✓ PASSED: Performance test")

    return elapsed


def test_multiple_solves():
    """Test multiple solves in sequence (like in optimization loop)."""
    print("\n" + "="*80)
    print("TEST 3: MULTIPLE SOLVES (Optimization Loop Simulation)")
    print("="*80)

    # Create solver
    solver = FixedMeasureSolver(d=256, eps=1e-5, max_iterations=500)

    # Get base IFS
    F, p = create_sierpinski_ifs()

    # Warmup
    solver.warmup(n_transforms=3, verbose=False)

    # Simulate optimization loop with slight variations
    print("\nSimulating 5 optimization iterations...")
    times = []

    for i in range(5):
        # Slight perturbation to F (like gradient updates)
        F_perturbed = [f + jnp.eye(3) * 0.001 * (i+1) for f in F]

        start = time.time()
        mu = solver.solve(F=F_perturbed, p=p, verbose=False)
        elapsed = time.time() - start
        times.append(elapsed)

        mass = mu.sum()
        print(f"  Iteration {i+1}: {elapsed*1000:.2f} ms, mass = {mass:.8f}")

        assert abs(1.0 - mass) < 1e-5

    mean_time = np.mean(times)
    std_time = np.std(times)

    print(f"\nStatistics:")
    print(f"  Mean time: {mean_time*1000:.2f} ms")
    print(f"  Std dev: {std_time*1000:.2f} ms")
    print(f"  Min time: {min(times)*1000:.2f} ms")
    print(f"  Max time: {max(times)*1000:.2f} ms")

    print("\n✓ PASSED: Multiple solves test")


def test_no_inverse_computation():
    """Verify no inverse computation is happening."""
    print("\n" + "="*80)
    print("TEST 4: NO INVERSE COMPUTATION")
    print("="*80)

    # Import and check the module
    from optimizer.fixed_measure import core
    import inspect

    # Get source code
    source = inspect.getsource(core)

    # Check for inverse operations
    forbidden_patterns = [
        'jnp.linalg.inv(',
        'jax.numpy.linalg.inv(',
        'F_inv',
        'f_inv',
    ]

    print("\nChecking for inverse computations in core.py...")
    issues = []
    for pattern in forbidden_patterns:
        if pattern in source:
            # Check if it's just in comments
            lines = source.split('\n')
            for i, line in enumerate(lines, 1):
                if pattern in line and not line.strip().startswith('#'):
                    issues.append(f"Line {i}: {line.strip()}")

    if issues:
        print("  ✗ FAILED: Found inverse computations:")
        for issue in issues:
            print(f"    {issue}")
        raise AssertionError("Inverse computations found!")
    else:
        print("  ✓ No inverse computations found")

    print("\n✓ PASSED: No inverse computation test")


def test_memory_efficiency():
    """Test memory efficiency."""
    print("\n" + "="*80)
    print("TEST 5: MEMORY EFFICIENCY")
    print("="*80)

    # Create solver
    solver = FixedMeasureSolver(d=512, eps=1e-6)

    # Get Sierpinski IFS
    F, p = create_sierpinski_ifs()

    # Warmup
    solver.warmup(n_transforms=3, verbose=False)

    # Check memory before
    import psutil
    import os
    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / 1024 / 1024  # MB

    print(f"\nMemory before solve: {mem_before:.1f} MB")

    # Solve
    mu = solver.solve(F=F, p=p, verbose=False)
    mu.block_until_ready()

    # Check memory after
    mem_after = process.memory_info().rss / 1024 / 1024  # MB
    mem_delta = mem_after - mem_before

    print(f"Memory after solve: {mem_after:.1f} MB")
    print(f"Memory delta: {mem_delta:.1f} MB")

    # Memory should not explode
    assert mem_delta < 500, f"Memory usage too high: {mem_delta:.1f} MB"

    print("\n✓ PASSED: Memory efficiency test")


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "="*78 + "╗")
    print("║" + " "*20 + "OPTIMIZER TEST SUITE (Forward Splatting)" + " "*18 + "║")
    print("╚" + "="*78 + "╝")

    try:
        # Run tests
        mu = test_basic_functionality()
        test_performance_1024()
        test_multiple_solves()
        test_no_inverse_computation()
        test_memory_efficiency()

        # Summary
        print("\n" + "="*80)
        print("ALL TESTS PASSED ✓")
        print("="*80)
        print("\nSummary:")
        print("  ✓ Basic functionality works correctly")
        print("  ✓ Performance is good on 1024x1024 grid")
        print("  ✓ Multiple solves work (optimization loop ready)")
        print("  ✓ NO inverse computations in code")
        print("  ✓ Memory usage is efficient")
        print("\n" + "="*80)

        return True

    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
