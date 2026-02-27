"""Test script for Fixed Measure solver."""

import sys
sys.path.insert(0, '/home/spud/IFSCollage')

import jax.numpy as jnp
import importlib.util

# Load the Fixed-Measure module
spec = importlib.util.spec_from_file_location("fixed_measure", "/home/spud/IFSCollage/Fixed-Measure.py")
fixed_measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed_measure)

FixedMeasureSolver = fixed_measure.FixedMeasureSolver

def test_fixed_measure_solver():
    """Test the Fixed Measure solver with simple transformations."""
    print('='*60)
    print('Testing Fixed Measure Solver')
    print('='*60)

    # Test with small grid for speed
    d = 64
    print(f'\nInitializing solver with grid size: {d}x{d}')
    solver = FixedMeasureSolver(d=d, eps=1e-4, max_iterations=100, min_iterations=10)
    print(f'  Epsilon: {solver.eps}')
    print(f'  Max iterations: {solver.max_iterations}')

    # Create simple affine transformations (contractions)
    # Transformation 1: scale by 0.5 and translate to upper-left
    F1 = jnp.array([
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=jnp.float64)

    # Transformation 2: scale by 0.5 and translate to lower-right
    F2 = jnp.array([
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.0, 0.0, 1.0]
    ], dtype=jnp.float64)

    F = [F1, F2]
    p = jnp.array([0.5, 0.5], dtype=jnp.float64)

    print(f'\nCreated IFS with {len(F)} transformations')
    print(f'  Probability weights: {p}')

    # Warm up the solver
    print('\nWarming up solver...')
    solver.warmup(n_transforms=len(F), verbose=False)
    print('✓ Warmup complete')

    # Solve for the fixed measure
    print('\nSolving for fixed measure...')
    mu = solver.solve(F, p, verbose=True)

    # Check results
    print(f'\n{"="*60}')
    print('Results:')
    print(f'{"="*60}')
    print(f'  Solution shape: {mu.shape}')
    print(f'  Solution sum: {mu.sum():.10f}')
    print(f'  Solution min: {mu.min():.6e}')
    print(f'  Solution max: {mu.max():.6e}')
    print(f'  Solution mean: {mu.mean():.6e}')
    print(f'  Solution std: {jnp.std(mu):.6e}')

    # Verify it's a probability measure
    sum_check = abs(mu.sum() - 1.0)
    print(f'\n  Probability measure check (sum ≈ 1): {sum_check:.6e}')
    if sum_check < 1e-6:
        print('  ✓ Valid probability measure')
    else:
        print('  ⚠ Warning: sum deviates from 1')

    # Check non-negativity
    if jnp.all(mu >= 0):
        print('  ✓ All values non-negative')
    else:
        print(f'  ⚠ Warning: found {jnp.sum(mu < 0)} negative values')

    print(f'\n{"="*60}')
    print('✓ Fixed Measure Solver test completed successfully!')
    print('='*60)

if __name__ == '__main__':
    test_fixed_measure_solver()
