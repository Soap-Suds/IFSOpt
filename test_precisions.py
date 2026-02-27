#!/usr/bin/env python
"""Test Fixed Measure solver with different precision settings."""

import sys
import os
import time
import importlib.util
import jax.numpy as jnp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def test_precision(precision):
    """Test the solver with a specific precision setting."""
    print(f"\n{'='*70}")
    print(f"Testing with PRECISION = '{precision}'")
    print('='*70)

    # Create a temporary modified version
    fixed_measure_path = os.path.join(SCRIPT_DIR, "Fixed-Measure.py")

    with open(fixed_measure_path, 'r') as f:
        content = f.read()

    # Temporarily modify the PRECISION setting
    modified_content = content.replace(
        f"PRECISION = 'float32'",
        f"PRECISION = '{precision}'"
    )

    # Create a temporary file
    temp_path = os.path.join(SCRIPT_DIR, f"_temp_fixed_measure_{precision}.py")
    with open(temp_path, 'w') as f:
        f.write(modified_content)

    try:
        # Load the module
        spec = importlib.util.spec_from_file_location(
            f"fixed_measure_{precision}", temp_path
        )
        fixed_measure = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixed_measure)

        print(f"\n✓ Module loaded with {fixed_measure.DTYPE}")

        # Create solver
        d = 64
        solver = fixed_measure.FixedMeasureSolver(d=d, eps=1e-3, max_iterations=100)

        # Create test transformations
        F1 = jnp.array([
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 1.0]
        ])

        F2 = jnp.array([
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [0.0, 0.0, 1.0]
        ])

        F = [F1, F2]
        p = jnp.array([0.5, 0.5])

        # Warm up
        print(f"✓ Warming up solver...")
        solver.warmup(n_transforms=2, verbose=False)

        # Solve and time it
        print(f"✓ Solving for fixed measure ({d}x{d} grid)...")
        start_time = time.time()
        mu = solver.solve(F, p, verbose=False)
        mu.block_until_ready()  # Ensure GPU computation completes
        elapsed = time.time() - start_time

        # Check results
        sum_val = float(mu.sum())
        min_val = float(mu.min())
        max_val = float(mu.max())

        print(f"\nResults:")
        print(f"  Shape: {mu.shape}")
        print(f"  Dtype: {mu.dtype}")
        print(f"  Sum: {sum_val:.10f}")
        print(f"  Min: {min_val:.6e}")
        print(f"  Max: {max_val:.6e}")
        print(f"  Time: {elapsed:.4f} seconds")

        # Validate
        sum_error = abs(sum_val - 1.0)
        print(f"\n  Validation:")
        print(f"    Sum error: {sum_error:.6e} {'✓' if sum_error < 1e-3 else '✗'}")
        print(f"    Non-negative: {'✓' if min_val >= 0 else '✗'}")

        return True, elapsed, mu.dtype

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False, 0, None

    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

def main():
    """Test all precisions."""
    print("="*70)
    print("Fixed Measure Solver - Precision Comparison")
    print("="*70)

    precisions = ['float64', 'float32', 'float16']
    results = {}

    for precision in precisions:
        success, elapsed, dtype = test_precision(precision)
        results[precision] = {
            'success': success,
            'time': elapsed,
            'dtype': dtype
        }

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    print(f"{'Precision':<15} {'Status':<10} {'Time (s)':<12} {'Dtype'}")
    print('-'*70)

    for precision in precisions:
        r = results[precision]
        status = "✓ PASS" if r['success'] else "✗ FAIL"
        time_str = f"{r['time']:.4f}" if r['success'] else "N/A"
        dtype_str = str(r['dtype']) if r['dtype'] else "N/A"
        print(f"{precision:<15} {status:<10} {time_str:<12} {dtype_str}")

    print('='*70)

    # Performance comparison
    if results['float32']['success'] and results['float64']['success']:
        speedup = results['float64']['time'] / results['float32']['time']
        print(f"\nfloat32 is {speedup:.2f}x {'faster' if speedup > 1 else 'slower'} than float64")

    if results['float32']['success'] and results['float16']['success']:
        speedup = results['float32']['time'] / results['float16']['time']
        print(f"float16 is {speedup:.2f}x {'faster' if speedup > 1 else 'slower'} than float32")

    print("\nRecommendation:")
    print("  • Use float32 (default) for best balance of speed and accuracy")
    print("  • Use float64 only if you need maximum precision")
    print("  • Use float16 for maximum speed (may have stability issues)")

if __name__ == '__main__':
    main()
