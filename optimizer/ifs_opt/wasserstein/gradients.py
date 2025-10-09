"""
Surrogate Gradient Computation
===============================

This module provides a clean interface to the surrogate gradient solver
for computing gradients of the IFS parameters with respect to the optimal
transport loss.
"""

import jax.numpy as jnp
from typing import Tuple
from surrogate_gradients import (
    SurrogateGradientSolver,
    compute_auxiliary_potential,
    compute_gradient_field
)


def compute_surrogate_gradients(
    solver: SurrogateGradientSolver,
    F: jnp.ndarray,
    p: jnp.ndarray,
    rho_F: jnp.ndarray,
    brenier_potential: jnp.ndarray,
    num_power_series_terms: int,
    d: int
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute surrogate gradients for IFS parameters F and p.

    This function orchestrates the complete gradient computation pipeline:
    1. Compute auxiliary potential ψ from Brenier potential φ
    2. Compute gradient field T from ψ
    3. Compute F gradients (vector fields)
    4. Compute p gradients (scalars)

    Args:
        solver: SurrogateGradientSolver instance
        F: Transformation matrices (n, 3, 3)
        p: Probability vector (n,)
        rho_F: Fixed measure of IFS (d, d)
        brenier_potential: Brenier potential from Sinkhorn (d²,)
        num_power_series_terms: Number of terms in power series for ψ
        d: Grid dimension

    Returns:
        Fgrads: Gradient vector fields for F (n, 2, d, d)
        pgrad: Gradient vector for p (n,)

    Mathematical Background:
        The surrogate gradient method computes gradients using optimal transport
        theory. Given the Brenier potential φ from the Sinkhorn solver:

        1. Compute auxiliary potential:
           ψ = Σ_{k=0}^K (T*)^k φ

        2. Compute gradient field:
           T = ∇ψ

        3. F gradients measure sensitivity to transformation changes:
           grad_F[i](x) = p_i * ρ_F(x) * T(f_i(x))

        4. p gradients measure sensitivity to mixing weight changes:
           grad_p[i] = ∫ ρ_F(x) * ψ(f_i(x)) dx
    """
    # Step 1: Compute auxiliary potential ψ from Brenier potential φ
    psi_flat = compute_auxiliary_potential(
        brenier_potential,
        num_iterations=num_power_series_terms,
        side_length=d
    )
    psi = psi_flat.reshape(d, d)

    # Step 2: Compute gradient field T = ∇ψ
    T = compute_gradient_field(psi_flat, side_length=d)

    # Step 3: Compute F gradients (vector fields)
    Fgrads = solver.compute_F_gradients(
        F=F,
        p=p,
        T=T,
        rho_F=rho_F,
        verbose=False
    )

    # Step 4: Compute p gradient (scalars)
    pgrad = solver.compute_p_gradient(
        F=F,
        rho_F=rho_F,
        psi=psi,
        verbose=False
    )

    return Fgrads, pgrad


def compute_F_gradients_only(
    solver: SurrogateGradientSolver,
    F: jnp.ndarray,
    p: jnp.ndarray,
    rho_F: jnp.ndarray,
    T: jnp.ndarray
) -> jnp.ndarray:
    """
    Compute only F gradients (useful for fixed-p optimization).

    Args:
        solver: SurrogateGradientSolver instance
        F: Transformation matrices (n, 3, 3)
        p: Probability vector (n,)
        rho_F: Fixed measure (d, d)
        T: Gradient field (2, d, d)

    Returns:
        Fgrads: Gradient vector fields (n, 2, d, d)
    """
    return solver.compute_F_gradients(F, p, T, rho_F, verbose=False)


def compute_p_gradients_only(
    solver: SurrogateGradientSolver,
    F: jnp.ndarray,
    rho_F: jnp.ndarray,
    psi: jnp.ndarray
) -> jnp.ndarray:
    """
    Compute only p gradients (useful for fixed-F optimization).

    Args:
        solver: SurrogateGradientSolver instance
        F: Transformation matrices (n, 3, 3)
        rho_F: Fixed measure (d, d)
        psi: Auxiliary potential (d, d)

    Returns:
        pgrad: Gradient vector (n,)
    """
    return solver.compute_p_gradient(F, rho_F, psi, verbose=False)
