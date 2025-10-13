#!/usr/bin/env python3
"""Test momentum-based optimization."""

import sys
sys.path.insert(0, '/home/spud/IFSOpt')

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import os

from optimizer.fixed_measure import FixedMeasureSolver
from optimizer.surrogate_gradients import SurrogateGradientSolver
from optimizer.parameter_update.core import _process_all_F_gradients, _create_coord_grid
from MMD.src.mmd import (
    create_multiscale_kernel_ffts,
    compute_mmd_loss_and_potential,
    compute_gradient_field_from_potential
)


def create_target_ifs(key, n=5):
    keys = jax.random.split(key, n)
    F_list = []
    for i in range(n):
        scale = 0.25 + 0.2 * jax.random.uniform(keys[i], (1,))[0]
        angle = jax.random.uniform(keys[i], (1,), minval=0.0, maxval=2*jnp.pi)[0]
        cos_a, sin_a = jnp.cos(angle) * scale, jnp.sin(angle) * scale
        tx = jax.random.uniform(keys[i], (1,), minval=0.0, maxval=0.6)[0]
        ty = jax.random.uniform(keys[i], (1,), minval=0.0, maxval=0.6)[0]
        F = jnp.array([[cos_a, -sin_a, tx], [sin_a, cos_a, ty], [0.0, 0.0, 1.0]], dtype=jnp.float32)
        F_list.append(F)
    return jnp.stack(F_list, axis=0), jnp.ones(n, dtype=jnp.float32) / n


def create_random_ifs(key, n=5):
    keys = jax.random.split(key, n)
    F_list = []
    for i in range(n):
        scale = 0.2 + 0.25 * jax.random.uniform(keys[i], (1,))[0]
        angle = jax.random.uniform(keys[i], (1,), minval=0.0, maxval=2*jnp.pi)[0]
        cos_a, sin_a = jnp.cos(angle) * scale, jnp.sin(angle) * scale
        tx = jax.random.uniform(keys[i], (1,), minval=0.0, maxval=0.7)[0]
        ty = jax.random.uniform(keys[i], (1,), minval=0.0, maxval=0.7)[0]
        F = jnp.array([[cos_a, -sin_a, tx], [sin_a, cos_a, ty], [0.0, 0.0, 1.0]], dtype=jnp.float32)
        F_list.append(F)
    p = jax.random.uniform(key, (n,), dtype=jnp.float32)
    return jnp.stack(F_list, axis=0), p / p.sum()


def run_with_momentum(F_init, p_init, target, fixed_solver, grad_solver,
                     kernel_ffts, n_bandwidths, lr_F, lr_p, momentum, num_steps=1000):
    F, p = F_init, p_init
    losses = []
    coord_grid = _create_coord_grid(256)

    # Momentum buffers
    v_F = jnp.zeros_like(F)
    v_p = jnp.zeros_like(p)

    for step in range(num_steps):
        rho_F = fixed_solver.solve(F=[F[i] for i in range(len(F))], p=p, verbose=False)
        loss, phi = compute_mmd_loss_and_potential(rho_F, target, kernel_ffts, n_bandwidths)
        losses.append(float(loss))

        T = compute_gradient_field_from_potential(phi)
        T.block_until_ready()

        grad_F = grad_solver.compute_F_gradients(F, p, T, rho_F, verbose=False)
        grad_p = grad_solver.compute_p_gradient(F, rho_F, phi, verbose=False)

        grad_F_mat = _process_all_F_gradients(grad_F, coord_grid, 256)

        # Momentum update for F
        v_F = momentum * v_F + lr_F * grad_F_mat
        F = F - v_F
        F = F.at[:, 2, :].set(jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32))

        # Momentum update for p (in log space)
        v_p = momentum * v_p + lr_p * grad_p
        p = p * jnp.exp(-v_p)
        p = jnp.maximum(p, 1e-6)
        p = p / p.sum()

        F.block_until_ready()
        p.block_until_ready()

        if step % 100 == 0:
            print(f"  Step {step:4d}: Loss={losses[-1]:.6e}")

    return losses


def main():
    print("=" * 80)
    print(" MOMENTUM TEST")
    print("=" * 80)

    d, n_transforms, num_steps = 256, 5, 10000
    bandwidths = (2.0, 5.0, 10.0, 20.0)

    key = jax.random.PRNGKey(42)
    key, subkey1, subkey2 = jax.random.split(key, 3)
    F_target, p_target = create_target_ifs(subkey1, n=n_transforms)
    F_init, p_init = create_random_ifs(subkey2, n=n_transforms)

    fixed_solver = FixedMeasureSolver(d=d, eps=1e-6)
    fixed_solver.warmup(n_transforms=n_transforms, verbose=False)
    target = fixed_solver.solve(F=[F_target[i] for i in range(n_transforms)], p=p_target, verbose=False)

    grad_solver = SurrogateGradientSolver(d=d)
    grad_solver.warmup(n_transforms=n_transforms, verbose=False)
    kernel_ffts = create_multiscale_kernel_ffts(d, bandwidths)

    print("\n[1] No Momentum")
    losses_vanilla = run_with_momentum(F_init, p_init, target, fixed_solver, grad_solver,
                                      kernel_ffts, len(bandwidths), 0.0001, 0.01, 0.0, num_steps)

    print("\n[2] Momentum 0.9")
    losses_m9 = run_with_momentum(F_init, p_init, target, fixed_solver, grad_solver,
                                 kernel_ffts, len(bandwidths), 0.0001, 0.01, 0.9, num_steps)

    print("\n[3] Momentum 0.95")
    losses_m95 = run_with_momentum(F_init, p_init, target, fixed_solver, grad_solver,
                                  kernel_ffts, len(bandwidths), 0.0001, 0.01, 0.95, num_steps)

    plt.figure(figsize=(10, 6))
    plt.semilogy(losses_vanilla, label='No Momentum', linewidth=2)
    plt.semilogy(losses_m9, label='Momentum 0.9', linewidth=2)
    plt.semilogy(losses_m95, label='Momentum 0.95', linewidth=2)
    plt.xlabel('Step')
    plt.ylabel('MMD² Loss')
    plt.title('Momentum Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    os.makedirs('/home/spud/IFSOpt/results/optimizer_test', exist_ok=True)
    plt.savefig('/home/spud/IFSOpt/results/optimizer_test/momentum.png', dpi=150)
    print(f"\nSaved to results/optimizer_test/momentum.png")
    print(f"\nFinal losses:")
    print(f"  No momentum: {losses_vanilla[-1]:.6e}")
    print(f"  Momentum 0.9: {losses_m9[-1]:.6e}")
    print(f"  Momentum 0.95: {losses_m95[-1]:.6e}")


if __name__ == "__main__":
    main()
