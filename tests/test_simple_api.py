"""
Simple API Test - IFS Recovery
===============================

This test generates a target measure from a known IFS (F_true, p_true),
then attempts to recover it through optimization. It tracks and saves:
- The true IFS parameters (ground truth)
- The best solution found during optimization
- The final solution

This allows us to evaluate how well the optimizer recovers the true IFS.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from optimizer import IFSOptimizer
from optimizer.fixed_measure import FixedMeasureSolver

# Set random seed for reproducibility
SEED = 42
np.random.seed(SEED)


def generate_random_ifs(n_transforms: int, key: jax.random.PRNGKey) -> tuple:
    """
    Generate random contractive IFS transformations.

    Args:
        n_transforms: Number of transformations
        key: JAX random key

    Returns:
        F: Transformation matrices (n, 3, 3)
        p: Probability vector (n,)
    """
    F_list = []

    for i in range(n_transforms):
        key, subkey = jax.random.split(key)

        # Random contractive scale
        scale = jax.random.uniform(subkey, minval=0.25, maxval=0.55)

        # Random rotation
        key, subkey = jax.random.split(key)
        angle = jax.random.uniform(subkey, minval=0.0, maxval=2*np.pi)
        c, s = jnp.cos(angle), jnp.sin(angle)

        # Random translation (ensure maps stay in [0,1])
        key, subkey = jax.random.split(key)
        tx = jax.random.uniform(subkey, minval=0.0, maxval=1.0-scale)
        key, subkey = jax.random.split(key)
        ty = jax.random.uniform(subkey, minval=0.0, maxval=1.0-scale)

        # Build transformation matrix (rotation + scale + translation)
        F_i = jnp.array([
            [scale*c, -scale*s, tx],
            [scale*s,  scale*c, ty],
            [0.0,      0.0,     1.0]
        ], dtype=jnp.float32)

        F_list.append(F_i)

    F = jnp.stack(F_list, axis=0)

    # Random probability vector
    key, subkey = jax.random.split(key)
    p_unnormalized = jax.random.uniform(subkey, shape=(n_transforms,), minval=0.5, maxval=2.0)
    p = p_unnormalized / p_unnormalized.sum()

    return F, p


def generate_target_from_ifs(F: jnp.ndarray, p: jnp.ndarray, d: int = 256) -> jnp.ndarray:
    """
    Generate target measure by solving for fixed point of IFS.

    Args:
        F: Transformation matrices (n, 3, 3)
        p: Probability vector (n,)
        d: Grid resolution

    Returns:
        target: Fixed measure of the IFS (d, d)
    """
    print(f"Generating target from IFS with {F.shape[0]} transforms...")

    solver = FixedMeasureSolver(d=d, eps=1e-6, max_iterations=2000)
    F_list = [F[i] for i in range(F.shape[0])]
    target = solver.solve(F=F_list, p=p, verbose=True)

    return target


# def test_minimal_usage():
#     """
#     Minimal usage example - this is how simple it should be!
#     """
#     print("="*70)
#     print("MINIMAL USAGE TEST")
#     print("="*70)

#     # Create target
#     target = create_circle_target(d=256)

#     # Initialize optimizer - that's it!
#     optimizer = IFSOptimizer(target, n_transforms=3)

#     # Solve - one function call!
#     result = optimizer.solve(num_steps=50, verbose=True)

#     # Access results
#     print("\nResults:")
#     print(f"  Final loss: {result['loss']:.6e}")
#     print(f"  Final p: {result['p']}")
#     print(f"  Total time: {result['total_time']:.2f}s")

#     return result


def test_ifs_recovery():
    """
    Test IFS recovery: generate target from known IFS, then try to recover it.
    Saves the true solution, best solution found, and final solution.
    """
    print("\n" + "="*70)
    print("IFS RECOVERY TEST")
    print("="*70)

    # Configuration
    d = 512  # Grid resolution
    n_transforms = 4  # Number of IFS maps
    num_steps = 2000  # Optimization steps

    # ========================================================================
    # STEP 1: Generate true IFS and target
    # ========================================================================
    print("\n[1/4] Generating ground truth IFS...")
    key = jax.random.PRNGKey(SEED)
    F_true, p_true = generate_random_ifs(n_transforms, key)

    print(f"  True IFS parameters:")
    print(f"    n_transforms: {n_transforms}")
    print(f"    p_true: {p_true}")
    print()

    target = generate_target_from_ifs(F_true, p_true, d=d)
    print(f"  Target generated! (shape: {target.shape})")

    # ========================================================================
    # STEP 2: Run optimization
    # ========================================================================
    print(f"\n[2/4] Running optimization ({num_steps} steps)...")
    print("  NOTE: Initializing with true p and freezing it (update_p=False)")
    optimizer = IFSOptimizer(target, n_transforms=n_transforms, p=p_true)
    result = optimizer.solve(
        num_steps=num_steps,
        lr_F=0.05,
        lr_p=0.01,
        momentum=0.0,
        use_annealing=True,
        annealing_schedule='cosine',
        verbose=True,
        update_p=False
    )

    # ========================================================================
    # STEP 3: Extract best solution
    # ========================================================================
    print("\n[3/4] Extracting best solution...")

    # Get tracked best solution
    F_best = result['F_best']
    p_best = result['p_best']
    best_loss = result['best_loss']
    best_step = result['best_step']

    print(f"  Best loss: {best_loss:.6e} at step {best_step}")
    print(f"  Final loss: {result['loss']:.6e}")
    print(f"  Best vs Final: {((result['loss'] - best_loss) / best_loss * 100):+.2f}%")

    if best_step == num_steps - 1:
        print("  (Best solution is the final solution)")
    else:
        print(f"  (Best solution was at step {best_step}, now recovered!)")

    # ========================================================================
    # STEP 4: Save results and visualize
    # ========================================================================
    print("\n[4/4] Saving results and creating visualization...")

    # Save numerical results
    save_path = '/home/spud/IFSOpt/results/trials/ifs_recovery_results.npz'
    np.savez(
        save_path,
        # Ground truth
        F_true=np.array(F_true),
        p_true=np.array(p_true),
        # Best solution
        F_best=np.array(F_best),
        p_best=np.array(p_best),
        best_loss=best_loss,
        best_step=best_step,
        # Final solution
        F_final=np.array(result['F']),
        p_final=np.array(result['p']),
        final_loss=result['loss'],
        # Optimization history
        losses=np.array(result['losses']),
        times=np.array(result['times'])
    )
    print(f"  Results saved to: {save_path}")

    # Compute best and final measures
    solver = FixedMeasureSolver(d=d)
    F_best_list = [F_best[i] for i in range(n_transforms)]
    F_final_list = [result['F'][i] for i in range(n_transforms)]

    measure_best = solver.solve(F=F_best_list, p=p_best, verbose=False)
    measure_final = result['measure']

    # Visualize
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Row 1: Measures
    ax = axes[0, 0]
    im = ax.imshow(target, cmap='hot', origin='lower')
    ax.set_title('Ground Truth Target\n(from true IFS)', fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[0, 1]
    im = ax.imshow(measure_best, cmap='hot', origin='lower')
    ax.set_title(f'Best Found Solution\nLoss: {best_loss:.2e} (step {best_step})',
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[0, 2]
    im = ax.imshow(measure_final, cmap='hot', origin='lower')
    ax.set_title(f'Final Solution\nLoss: {result["loss"]:.2e}',
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Row 2: Analysis
    ax = axes[1, 0]
    ax.plot(result['losses'], linewidth=2, color='#2E86AB')
    ax.axhline(best_loss, color='red', linestyle='--', linewidth=2, label=f'Best: {best_loss:.2e}')
    ax.axvline(best_step, color='red', linestyle=':', linewidth=1, alpha=0.5)
    ax.set_xlabel('Optimization Step', fontsize=12)
    ax.set_ylabel('MMD Loss', fontsize=12)
    ax.set_title('Convergence History', fontsize=14, fontweight='bold')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    # Compare probability vectors
    x = np.arange(n_transforms)
    width = 0.35
    ax.bar(x - width/2, p_true, width, label='True', alpha=0.8, color='#A23B72')
    ax.bar(x + width/2, p_best, width, label='Best Found', alpha=0.8, color='#F18F01')
    ax.set_xlabel('Transform Index', fontsize=12)
    ax.set_ylabel('Probability', fontsize=12)
    ax.set_title('Probability Vector Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1, 2]
    # Summary statistics
    ax.axis('off')
    summary_text = f"""
    IFS Recovery Summary
    ====================

    Configuration:
      Grid size: {d}×{d}
      Transforms: {n_transforms}
      Opt steps: {num_steps}

    Ground Truth:
      p_true: [{', '.join([f'{x:.3f}' for x in p_true])}]

    Best Solution (step {best_step}):
      Loss: {best_loss:.6e}
      p_best: [{', '.join([f'{x:.3f}' for x in p_best])}]

    Final Solution (step {num_steps-1}):
      Loss: {result['loss']:.6e}
      p_final: [{', '.join([f'{x:.3f}' for x in result['p']])}]

    Performance:
      Total time: {result['total_time']:.2f}s
      Avg step: {result['total_time']/num_steps*1000:.2f}ms
      Best improvement: {((result['losses'][0] - best_loss) / result['losses'][0] * 100):.1f}%
    """
    ax.text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
            family='monospace', transform=ax.transAxes)

    plt.tight_layout()
    plot_path = '/home/spud/IFSOpt/results/trials/ifs_recovery_visualization.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"  Visualization saved to: {plot_path}")
    plt.close()

    print("\n" + "="*70)
    print("RECOVERY TEST COMPLETE!")
    print(f"  Best loss achieved: {best_loss:.6e}")
    print(f"  Files saved:")
    print(f"    - {save_path}")
    print(f"    - {plot_path}")
    print("="*70)

    return {
        'F_true': F_true,
        'p_true': p_true,
        'F_best': F_best,
        'p_best': p_best,
        'F_final': result['F'],
        'p_final': result['p'],
        'best_loss': best_loss,
        'final_loss': result['loss']
    }


if __name__ == '__main__':
    # Run test
    print("IFS OPTIMIZER - RECOVERY TEST")
    print("="*70)
    print(f"Random seed: {SEED}")

    test_ifs_recovery()

    print("\n" + "="*70)
    print("ALL TESTS COMPLETE! ✓")
    print("="*70)
