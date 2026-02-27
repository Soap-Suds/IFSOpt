#!/usr/bin/env python
"""Quick test script to verify Sinkhorn package is working."""

import sys
import os

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'Sinkhorn', 'src'))

def test_imports():
    """Test that all imports work."""
    print("Testing imports...")
    try:
        import jax
        import jax.numpy as jnp
        from ifst import Grid, LinearProblem, Sinkhorn
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def test_jax_gpu():
    """Test JAX GPU availability."""
    print("\nTesting JAX GPU availability...")
    try:
        import jax
        devices = jax.devices()
        backend = jax.default_backend()
        print(f"✓ JAX backend: {backend}")
        print(f"✓ Available devices: {devices}")
        return backend == 'gpu'
    except Exception as e:
        print(f"✗ JAX test failed: {e}")
        return False

def test_sinkhorn_basic():
    """Test basic Sinkhorn functionality."""
    print("\nTesting basic Sinkhorn solver...")
    try:
        import jax.numpy as jnp
        from ifst import Grid, LinearProblem, Sinkhorn

        # Small test problem
        size = 16
        a = jnp.ones(size * size) / (size * size)
        b = jnp.ones(size * size) / (size * size)

        geom = Grid(grid_size=(size, size), epsilon=0.1)
        problem = LinearProblem(geom=geom, a=a, b=b)
        solver = Sinkhorn(threshold=1e-2, max_iterations=100)

        output = solver(problem)

        print(f"✓ Sinkhorn converged: {output.converged}")
        print(f"✓ OT cost: {output.reg_ot_cost:.6f}")
        return True
    except Exception as e:
        print(f"✗ Sinkhorn test failed: {e}")
        return False

def test_fixed_measure():
    """Test Fixed Measure solver."""
    print("\nTesting Fixed Measure solver...")
    try:
        import jax.numpy as jnp
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "fixed_measure", os.path.join(SCRIPT_DIR, "Fixed-Measure.py")
        )
        fixed_measure = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixed_measure)

        solver = fixed_measure.FixedMeasureSolver(d=16, eps=1e-3)
        F = [jnp.eye(3) for _ in range(2)]
        p = jnp.array([0.5, 0.5])

        mu = solver.solve(F, p, verbose=False)

        print(f"✓ Fixed measure computed, shape: {mu.shape}")
        print(f"✓ Sum (should be ≈1): {mu.sum():.6f}")
        return True
    except Exception as e:
        print(f"✗ Fixed measure test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("="*60)
    print("Sinkhorn Package Quick Test")
    print("="*60)

    results = []

    results.append(("Imports", test_imports()))
    results.append(("JAX GPU", test_jax_gpu()))
    results.append(("Sinkhorn", test_sinkhorn_basic()))
    results.append(("Fixed Measure", test_fixed_measure()))

    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)

    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{name:20s} {status}")

    all_passed = all(r[1] for r in results)
    print("="*60)
    if all_passed:
        print("✓ ALL TESTS PASSED")
    else:
        print("✗ SOME TESTS FAILED")
    print("="*60)

    return 0 if all_passed else 1

if __name__ == '__main__':
    sys.exit(main())
