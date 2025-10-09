#!/usr/bin/env python3
"""
Test with fully-supported target measure (smooth Gaussian).
This avoids the sparse support issue and tests if the optimizer works
when both source and target have full support on the grid.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
from ifs_opt import IFSOptimizer, TrainingConfig
import json
import time

print("=" * 70)
print("FULL SUPPORT TEST - Gaussian Target")
print("=" * 70)
print(f"JAX backend: {jax.default_backend().upper()}")
print()

# Configuration
d = 256
n_transforms = 3
max_steps = 200

config = TrainingConfig(
    d=d,
    num_steps=max_steps,
    lr_A=0.00001,
    lr_b=0.0001,
    lr_p=0.001,
    sinkhorn_eps=0.01,
    verbose_freq=20
)

# ============================================================================
# Create smooth Gaussian target with FULL SUPPORT (no zeros!)
# ============================================================================
print("Creating fully-supported Gaussian target...")
y = jnp.linspace(0, 1, d)
x = jnp.linspace(0, 1, d)
yy, xx = jnp.meshgrid(y, x, indexing='ij')

# Gaussian with wide support
target = jnp.exp(-((xx - 0.5)**2 + (yy - 0.5)**2) / 0.05)

# Add small constant to ensure NO EXACT ZEROS anywhere
min_density = 1e-6
target = target + min_density

# Normalize
target = target / target.sum()

print(f"Target measure:")
print(f"  Shape: {target.shape}")
print(f"  Sum: {target.sum():.10f}")
print(f"  Min: {target.min():.6e} (no zeros!)")
print(f"  Max: {target.max():.6e}")
print(f"  Support: {(target > 1e-9).sum()} / {target.size} pixels (100%)")
print()

# ============================================================================
# Initialize IFS with overlapping maps (will also have near-full support)
# ============================================================================
print("Initializing IFS with large overlapping maps...")

# Use large scales (0.7) to ensure good coverage
F_init = jnp.array([
    # Map 1: Scale 0.7, centered at (0.25, 0.25)
    [[0.7, 0.0, 0.0],
     [0.0, 0.7, -0.1],
     [0.0, 0.0, 1.0]],
    # Map 2: Scale 0.7, centered at (0.75, 0.25)
    [[0.7, 0.0, 0.2],
     [0.0, 0.7, -0.1],
     [0.0, 0.0, 1.0]],
    # Map 3: Scale 0.7, centered at (0.5, 0.75)
    [[0.7, 0.0, 0.1],
     [0.0, 0.7, 0.2],
     [0.0, 0.0, 1.0]]
], dtype=jnp.float32)

p_init = jnp.array([1/3, 1/3, 1/3], dtype=jnp.float32)

print(f"Initial IFS: 3 transforms with scale=0.7 (large overlap)")
print(f"  p_init: {p_init}")
print()

# ============================================================================
# Optimize
# ============================================================================
print("Creating optimizer...")
optimizer = IFSOptimizer(config, n_transforms=n_transforms)
optimizer.warmup(verbose=True)

print("\nStarting optimization...")
print("=" * 70)

# Manual training loop to catch issues early
train_step = optimizer.train_step
state = optimizer.initialize_state(F_init, p_init, target)

# Get initial loss
state = train_step(state, target, optimizer.static_grids, config)
state.loss.block_until_ready()
initial_loss = float(state.loss)

print(f"Initial loss: {initial_loss:.6e}")

# Check if initial loss is valid
if jnp.isnan(initial_loss) or jnp.isinf(initial_loss):
    print("\n❌ FAIL: Initial loss is NaN or Inf!")
    print("   Even with full support, Sinkhorn is failing.")
    sys.exit(1)

print(f"✓ Initial loss is valid\n")
print(f"{'Step':>6} | {'Loss':>12} | {'Improvement':>12} | {'Time':>10}")
print("-" * 70)

losses = [initial_loss]
times = []
nan_detected = False

for step in range(1, max_steps + 1):
    t0 = time.time()
    state = train_step(state, target, optimizer.static_grids, config)
    state.loss.block_until_ready()
    t1 = time.time()

    loss = float(state.loss)
    step_time = t1 - t0

    losses.append(loss)
    times.append(step_time)

    # Check for NaN
    if jnp.isnan(loss):
        print(f"\n❌ NaN detected at step {step}!")
        nan_detected = True
        break

    # Print progress
    if step % config.verbose_freq == 0 or step == 1:
        improvement = (initial_loss - loss) / initial_loss * 100
        print(f"{step:6d} | {loss:12.6e} | {improvement:11.2f}% | {step_time*1000:9.1f}ms")

print("-" * 70)

# ============================================================================
# Results
# ============================================================================
print("\n" + "=" * 70)
print("TEST RESULTS")
print("=" * 70)

if nan_detected:
    print("\n❌ FAIL: Optimization diverged (NaN detected)")
    print(f"   Diverged at step {len(losses) - 1}")
else:
    print(f"\n✓ No NaN detected - optimization ran successfully!")

    final_loss = losses[-1]
    improvement = (initial_loss - final_loss) / initial_loss * 100

    print(f"\nLoss statistics:")
    print(f"  Initial loss:  {initial_loss:.6e}")
    print(f"  Final loss:    {final_loss:.6e}")
    print(f"  Best loss:     {np.min(losses):.6e} (step {np.argmin(losses)})")
    print(f"  Improvement:   {improvement:.2f}%")

    # Check trend
    if final_loss < initial_loss:
        print(f"  Status: ✓ Loss decreased (converging)")
    else:
        print(f"  Status: ⚠ Loss increased (diverging)")

    print(f"\nFinal parameters:")
    print(f"  p: {np.array(state.p)}")
    print(f"  p sum: {float(state.p.sum()):.10f}")

# ============================================================================
# Visualization
# ============================================================================
if not nan_detected:
    print(f"\nGenerating visualization...")

    # Compute final IFS measure
    from fixed_measure import FixedMeasureSolver
    solver = FixedMeasureSolver(d=d)
    F_final_list = [state.F[i] for i in range(n_transforms)]
    mu_final = solver.solve(F=F_final_list, p=state.p, verbose=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Loss curve (log scale)
    ax = axes[0, 0]
    ax.plot(losses, linewidth=2)
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('Loss (Log Scale)')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # Loss curve (linear scale)
    ax = axes[0, 1]
    ax.plot(losses, linewidth=2, color='orange')
    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title('Loss (Linear Scale)')
    ax.grid(True, alpha=0.3)

    # Step time
    ax = axes[0, 2]
    if len(times) > 0:
        ax.plot(np.array(times) * 1000, linewidth=2, color='green')
        ax.set_xlabel('Step')
        ax.set_ylabel('Time (ms)')
        ax.set_title('Step Time')
        ax.grid(True, alpha=0.3)

    # Target
    ax = axes[1, 0]
    im = ax.imshow(target, cmap='hot', origin='lower')
    ax.set_title('Target (Gaussian, Full Support)')
    ax.axis('off')
    plt.colorbar(im, ax=ax)

    # Final IFS measure
    ax = axes[1, 1]
    im = ax.imshow(mu_final, cmap='hot', origin='lower')
    ax.set_title(f'Final IFS Measure')
    ax.axis('off')
    plt.colorbar(im, ax=ax)

    # Difference
    ax = axes[1, 2]
    diff = jnp.abs(mu_final - target)
    im = ax.imshow(diff, cmap='hot', origin='lower')
    ax.set_title(f'Absolute Difference (L1={float(diff.sum()):.4f})')
    ax.axis('off')
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig('/home/spud/IFSOpt/full_support_test.png', dpi=150, bbox_inches='tight')
    print(f"  Saved to: /home/spud/IFSOpt/full_support_test.png")

print("\n" + "=" * 70)
print("TEST COMPLETE")
print("=" * 70)
