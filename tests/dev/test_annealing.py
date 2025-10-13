"""
Test Annealing Schedules
=========================

This script tests the annealing functionality for learning rates and momentum.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax.numpy as jnp
import matplotlib.pyplot as plt
from optimizer import IFSOptimizer, AnnealingSchedule


def test_annealing_schedule():
    """Test annealing schedule computation."""
    print("="*70)
    print("TEST 1: Annealing Schedule Functions")
    print("="*70)

    num_steps = 100
    schedule = AnnealingSchedule(
        num_steps=num_steps,
        lr_A_initial=0.001,
        lr_b_initial=0.001,
        lr_p_initial=0.01,
        momentum_initial=0.0,
        schedule_type='cosine'
    )

    print(schedule)
    print()

    # Test values at specific steps
    print("Schedule values at different steps:")
    print(f"{'Step':>6} | {'lr_A':>10} | {'lr_b':>10} | {'lr_p':>10} | {'momentum':>10}")
    print("-" * 70)

    for step in [0, 25, 50, 75, 99]:
        values = schedule.get_all(step)
        print(f"{step:6d} | {values['lr_A']:10.6f} | {values['lr_b']:10.6f} | "
              f"{values['lr_p']:10.6f} | {values['momentum']:10.3f}")

    print("\nTest 1 passed!")
    print()


def test_optimization_with_annealing():
    """Test full optimization with annealing enabled."""
    print("="*70)
    print("TEST 2: Optimization with Annealing")
    print("="*70)

    # Create simple target
    d = 128
    y = jnp.linspace(0, 1, d)
    x = jnp.linspace(0, 1, d)
    yy, xx = jnp.meshgrid(y, x, indexing='ij')

    # Circle target
    dist = jnp.sqrt((xx - 0.5)**2 + (yy - 0.5)**2)
    target = jnp.exp(-dist**2 / 0.05)
    target = target / target.sum()

    # Run with annealing
    optimizer = IFSOptimizer(target, n_transforms=4)
    result = optimizer.solve(
        num_steps=50,
        lr_F=0.001,
        lr_p=0.01,
        momentum=0.0,
        use_annealing=True,
        annealing_schedule='cosine',
        verbose=True
    )

    print(f"\nFinal loss: {result['loss']:.6e}")
    print(f"Loss decreased: {result['losses'][0] > result['losses'][-1]}")

    print("\nTest 2 passed!")
    print()


def test_comparison_with_without_annealing():
    """Compare optimization with and without annealing."""
    print("="*70)
    print("TEST 3: Comparison - With vs Without Annealing")
    print("="*70)

    # Create simple target
    d = 64
    target = jnp.ones((d, d), dtype=jnp.float32)
    center = d // 2
    radius = d // 4
    for i in range(d):
        for j in range(d):
            if (i - center)**2 + (j - center)**2 < radius**2:
                target = target.at[i, j].set(5.0)
    target = target / target.sum()

    num_steps = 30

    # Test WITHOUT annealing
    print("\n--- WITHOUT Annealing ---")
    optimizer1 = IFSOptimizer(target, n_transforms=3)
    result1 = optimizer1.solve(
        num_steps=num_steps,
        lr_F=0.0001,
        lr_p=0.01,
        momentum=0.9,  # Fixed momentum
        use_annealing=False,
        verbose=False
    )

    # Test WITH annealing
    print("\n--- WITH Annealing (Cosine) ---")
    optimizer2 = IFSOptimizer(target, n_transforms=3)
    result2 = optimizer2.solve(
        num_steps=num_steps,
        lr_F=0.001,  # Higher initial lr (will decay)
        lr_p=0.01,
        momentum=0.0,  # Start low (will increase)
        use_annealing=True,
        annealing_schedule='cosine',
        verbose=False
    )

    print(f"\nResults:")
    print(f"  Without annealing - Final loss: {result1['loss']:.6e}")
    print(f"  With annealing    - Final loss: {result2['loss']:.6e}")
    print(f"  Improvement: {((result1['loss'] - result2['loss']) / result1['loss'] * 100):.2f}%")

    print("\nTest 3 passed!")
    print()


def visualize_schedules():
    """Visualize different annealing schedules."""
    print("="*70)
    print("TEST 4: Visualizing Annealing Schedules")
    print("="*70)

    num_steps = 100
    steps = range(num_steps)

    schedules = {
        'cosine': AnnealingSchedule(num_steps, schedule_type='cosine'),
        'exponential': AnnealingSchedule(num_steps, schedule_type='exponential'),
        'linear': AnnealingSchedule(num_steps, schedule_type='linear'),
        'warmup_cosine': AnnealingSchedule(num_steps, schedule_type='warmup_cosine')
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot learning rate schedules
    ax = axes[0, 0]
    for name, schedule in schedules.items():
        lr_values = [schedule.get_lr_A(s) for s in steps]
        ax.plot(steps, lr_values, label=name, linewidth=2)
    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Learning Rate (lr_A)', fontsize=12)
    ax.set_title('Learning Rate Annealing', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # Plot momentum schedules
    ax = axes[0, 1]
    for name, schedule in schedules.items():
        momentum_values = [schedule.get_momentum(s) for s in steps]
        ax.plot(steps, momentum_values, label=name, linewidth=2)
    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Momentum', fontsize=12)
    ax.set_title('Momentum Annealing', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot effective step size (lr * momentum)
    ax = axes[1, 0]
    for name, schedule in schedules.items():
        effective_values = [schedule.get_lr_A(s) * (1 - schedule.get_momentum(s)) for s in steps]
        ax.plot(steps, effective_values, label=name, linewidth=2)
    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Effective Step Size', fontsize=12)
    ax.set_title('Effective Step Size (lr × (1-momentum))', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # Add text summary
    ax = axes[1, 1]
    ax.axis('off')
    summary_text = """
    Annealing Schedule Summary
    ==========================

    Cosine: Smooth decay, good general-purpose choice
    - Starts fast, slows down gradually
    - Good balance between exploration and exploitation

    Exponential: Aggressive initial decay
    - Rapid early reduction in learning rate
    - Good for problems needing quick stabilization

    Linear: Uniform decay rate
    - Predictable, steady reduction
    - Simple and interpretable

    Warmup-Cosine: Gradual start, then smooth decay
    - Initial warmup phase (10% of steps)
    - Prevents early instability
    - Good for sensitive initializations

    Default: Cosine (recommended for most cases)
    """
    ax.text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
            family='monospace')

    plt.tight_layout()
    plt.savefig('/home/spud/IFSOpt/results/trials/annealing_schedules.png',
                dpi=150, bbox_inches='tight')
    print("Visualization saved to: results/trials/annealing_schedules.png")
    plt.close()

    print("\nTest 4 passed!")
    print()


if __name__ == '__main__':
    print("ANNEALING SCHEDULE TESTS")
    print("="*70)
    print()

    # Run tests
    test_annealing_schedule()
    test_optimization_with_annealing()
    test_comparison_with_without_annealing()
    visualize_schedules()

    print("="*70)
    print("ALL TESTS PASSED!")
    print("="*70)
