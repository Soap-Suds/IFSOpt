"""
Simple API Test - Minimal Example
==================================

This demonstrates the simplest possible usage of the IFS optimizer.
Just initialize with a target and call solve()!
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax.numpy as jnp
import matplotlib.pyplot as plt
from optimizer import IFSOptimizer


def create_circle_target(d: int = 128) -> jnp.ndarray:
    """Create a simple circular target."""
    y = jnp.linspace(0, 1, d)
    x = jnp.linspace(0, 1, d)
    yy, xx = jnp.meshgrid(y, x, indexing='ij')

    # Circle in center
    dist = jnp.sqrt((xx - 0.5)**2 + (yy - 0.5)**2)
    target = jnp.exp(-dist**2 / 0.05)

    return target


def test_minimal_usage():
    """
    Minimal usage example - this is how simple it should be!
    """
    print("="*70)
    print("MINIMAL USAGE TEST")
    print("="*70)

    # Create target
    target = create_circle_target(d=128)

    # Initialize optimizer - that's it!
    optimizer = IFSOptimizer(target, n_transforms=3)

    # Solve - one function call!
    result = optimizer.solve(num_steps=50, verbose=True)

    # Access results
    print("\nResults:")
    print(f"  Final loss: {result['loss']:.6e}")
    print(f"  Final p: {result['p']}")
    print(f"  Total time: {result['total_time']:.2f}s")

    return result


def test_with_visualization():
    """
    Test with result visualization.
    """
    print("\n" + "="*70)
    print("VISUALIZATION TEST")
    print("="*70)

    target = create_circle_target(d=128)

    optimizer = IFSOptimizer(target, n_transforms=3)
    result = optimizer.solve(num_steps=50, verbose=True)

    # Visualize results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Target
    axes[0].imshow(target, cmap='hot', origin='lower')
    axes[0].set_title('Target', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Final measure
    axes[1].imshow(result['measure'], cmap='hot', origin='lower')
    axes[1].set_title(f"Optimized IFS\nLoss: {result['loss']:.2e}",
                     fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # Loss curve
    axes[2].plot(result['losses'], linewidth=2)
    axes[2].set_xlabel('Step', fontsize=12)
    axes[2].set_ylabel('MMD Loss', fontsize=12)
    axes[2].set_title('Convergence', fontsize=14, fontweight='bold')
    axes[2].set_yscale('log')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('/home/spud/IFSOpt/results/simple_api_test.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Results saved to results/simple_api_test.png")
    plt.close()


if __name__ == '__main__':
    # Run tests
    print("IFS OPTIMIZER - SIMPLE API TESTS")
    print("="*70)

    # Test 1: Minimal usage
    test_minimal_usage()

    # Test 2: With visualization
    test_with_visualization()

    print("\n" + "="*70)
    print("ALL TESTS COMPLETE! ✓")
    print("="*70)
