#!/usr/bin/env python3
"""
Test script for selective parameter updates (A, b, p).
This verifies that the update_A, update_b, update_p flags work correctly.
"""

import sys
sys.path.insert(0, '/home/spud/IFSOpt/optimizer')

import jax.numpy as jnp
from parameter_update import ParameterUpdater

def test_update_flags():
    print("=" * 70)
    print("TESTING SELECTIVE PARAMETER UPDATES")
    print("=" * 70)
    print()

    # Configuration
    d = 64
    n_transforms = 3

    # ========================================================================
    # Test 1: All updates enabled (default behavior)
    # ========================================================================
    print("[1] Test all updates enabled (default)...")
    print("-" * 70)

    updater_all = ParameterUpdater(
        d=d,
        default_lr_p=0.01,
        default_lr_A=0.001,
        default_lr_b=0.01,
        update_A=True,
        update_b=True,
        update_p=True
    )

    print(f"  update_A: {updater_all._update_A}")
    print(f"  update_b: {updater_all._update_b}")
    print(f"  update_p: {updater_all._update_p}")
    print("  ✓ Updater created successfully\n")

    # ========================================================================
    # Test 2: Only p frozen
    # ========================================================================
    print("[2] Test with p frozen (update_p=False)...")
    print("-" * 70)

    updater_no_p = ParameterUpdater(
        d=d,
        default_lr_p=0.01,
        default_lr_A=0.001,
        default_lr_b=0.01,
        update_A=True,
        update_b=True,
        update_p=False  # Freeze p
    )

    # Initial p vector
    p_init = jnp.array([0.3, 0.4, 0.3], dtype=jnp.float32)
    grad_p = jnp.array([0.1, -0.2, 0.1], dtype=jnp.float32)

    print(f"  Initial p: {p_init}")
    print(f"  Gradient: {grad_p}")

    # Update (should return unchanged p)
    p_new = updater_no_p.update_p(p_init, grad_p, verbose=False)

    print(f"  Updated p: {p_new}")
    print(f"  Unchanged: {jnp.allclose(p_init, p_new)}")

    assert jnp.allclose(p_init, p_new), "p should be unchanged when update_p=False"
    print("  ✓ p correctly frozen\n")

    # ========================================================================
    # Test 3: Only A and b frozen
    # ========================================================================
    print("[3] Test with A and b frozen (update_A=False, update_b=False)...")
    print("-" * 70)

    updater_no_F = ParameterUpdater(
        d=d,
        default_lr_p=0.01,
        default_lr_A=0.001,
        default_lr_b=0.01,
        update_A=False,  # Freeze A
        update_b=False,  # Freeze b
        update_p=True
    )

    # Initial F matrices
    F_init = jnp.stack([
        jnp.array([[0.5, 0.0, 0.0],
                   [0.0, 0.5, 0.0],
                   [0.0, 0.0, 1.0]]),
        jnp.array([[0.5, 0.0, 0.5],
                   [0.0, 0.5, 0.0],
                   [0.0, 0.0, 1.0]]),
        jnp.array([[0.5, 0.0, 0.25],
                   [0.0, 0.5, 0.5],
                   [0.0, 0.0, 1.0]])
    ], dtype=jnp.float32)

    # Dummy gradient vector fields
    Fgrads = jnp.ones((3, 2, d, d), dtype=jnp.float32) * 0.1

    print(f"  Initial F[0]:\n{F_init[0]}")

    # Update (should return unchanged F)
    F_new = updater_no_F.update_F(F_init, Fgrads, verbose=False)

    print(f"  Updated F[0]:\n{F_new[0]}")
    print(f"  Unchanged: {jnp.allclose(F_init, F_new)}")

    assert jnp.allclose(F_init, F_new), "F should be unchanged when update_A=False and update_b=False"
    print("  ✓ F correctly frozen\n")

    # ========================================================================
    # Test 4: Only A frozen (b still updates)
    # ========================================================================
    print("[4] Test with only A frozen (update_A=False, update_b=True)...")
    print("-" * 70)

    updater_no_A = ParameterUpdater(
        d=d,
        default_lr_p=0.01,
        default_lr_A=0.001,
        default_lr_b=0.01,
        update_A=False,  # Freeze A
        update_b=True,   # Update b
        update_p=True
    )

    print(f"  Initial F[0] translation (b): {F_init[0, :2, 2]}")

    # Update
    F_new = updater_no_A.update_F(F_init, Fgrads, verbose=False)

    print(f"  Updated F[0] translation (b): {F_new[0, :2, 2]}")
    print(f"  A matrix unchanged: {jnp.allclose(F_init[0, :2, :2], F_new[0, :2, :2])}")
    print(f"  b vector changed: {not jnp.allclose(F_init[0, :2, 2], F_new[0, :2, 2])}")

    # Check that A is unchanged but b has changed
    assert jnp.allclose(F_init[:, :2, :2], F_new[:, :2, :2]), "A should be unchanged"
    assert not jnp.allclose(F_init[:, :2, 2], F_new[:, :2, 2]), "b should have changed"
    print("  ✓ Only b updated correctly\n")

    # ========================================================================
    # Test 5: Only b frozen (A still updates)
    # ========================================================================
    print("[5] Test with only b frozen (update_A=True, update_b=False)...")
    print("-" * 70)

    updater_no_b = ParameterUpdater(
        d=d,
        default_lr_p=0.01,
        default_lr_A=0.001,
        default_lr_b=0.01,
        update_A=True,   # Update A
        update_b=False,  # Freeze b
        update_p=True
    )

    print(f"  Initial F[0] A matrix:\n{F_init[0, :2, :2]}")

    # Update
    F_new = updater_no_b.update_F(F_init, Fgrads, verbose=False)

    print(f"  Updated F[0] A matrix:\n{F_new[0, :2, :2]}")
    print(f"  A matrix changed: {not jnp.allclose(F_init[0, :2, :2], F_new[0, :2, :2])}")
    print(f"  b vector unchanged: {jnp.allclose(F_init[0, :2, 2], F_new[0, :2, 2])}")

    # Check that A has changed but b is unchanged
    assert not jnp.allclose(F_init[:, :2, :2], F_new[:, :2, :2]), "A should have changed"
    assert jnp.allclose(F_init[:, :2, 2], F_new[:, :2, 2]), "b should be unchanged"
    print("  ✓ Only A updated correctly\n")

    # ========================================================================
    # Summary
    # ========================================================================
    print("=" * 70)
    print("ALL TESTS PASSED!")
    print("=" * 70)
    print()
    print("Summary:")
    print("  ✓ update_A flag works correctly")
    print("  ✓ update_b flag works correctly")
    print("  ✓ update_p flag works correctly")
    print("  ✓ Flags can be combined independently")
    print()
    print("You can now use these flags in TrainingConfig to control which")
    print("parameters get optimized during training!")


if __name__ == "__main__":
    test_update_flags()
