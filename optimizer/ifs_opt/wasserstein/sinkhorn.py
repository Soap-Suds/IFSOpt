"""
Sinkhorn Optimal Transport Solver Wrapper
==========================================

This module provides a clean interface to the Sinkhorn solver for use
in the IFS optimization pipeline. It wraps the custom Sinkhorn implementation
and provides convenience functions for common operations.
"""

import jax.numpy as jnp
import sys
sys.path.insert(0, '/home/spud/IFSOpt/Sinkhorn/src')

from ifst import Sinkhorn, SinkhornOutput, LinearProblem, Grid


def solve_sinkhorn(
    solver: Sinkhorn,
    a: jnp.ndarray,
    b: jnp.ndarray,
    epsilon: float,
    init_f: jnp.ndarray = None,
    init_g: jnp.ndarray = None,
    d: int = None
) -> SinkhornOutput:
    """
    Solve optimal transport between two measures using Sinkhorn algorithm.

    This is a convenience wrapper around the Sinkhorn solver that:
    1. Creates the appropriate Grid geometry
    2. Sets up the LinearProblem
    3. Handles warm-starting with previous potentials
    4. Returns the complete SinkhornOutput

    Args:
        solver: Sinkhorn solver instance
        a: Source measure (d², ) - flattened grid measure
        b: Target measure (d², ) - flattened grid measure
        epsilon: Entropic regularization parameter
        init_f: Initial f potential (d², ) for warm-starting
        init_g: Initial g potential (d², ) for warm-starting
        d: Grid dimension (inferred from a if not provided)

    Returns:
        SinkhornOutput containing:
            - f, g: Dual potentials
            - reg_ot_cost: Regularized OT cost (the loss)
            - converged: Whether Sinkhorn converged
            - errors: Convergence errors per iteration
    """
    # Infer grid dimension if not provided
    if d is None:
        d = int(jnp.sqrt(a.shape[0]))
        assert d * d == a.shape[0], "Measure must be on square grid"

    # Reshape measures to grid format
    grid_size = (d, d)

    # Create grid geometry (separable squared Euclidean cost)
    geom = Grid(
        grid_size=grid_size,
        epsilon=epsilon
    )

    # Create OT problem with optional warm-starting
    ot_prob = LinearProblem(
        geom=geom,
        a=a,
        b=b,
        init_f=init_f,
        init_g=init_g
    )

    # Solve (this is JIT-compiled inside the Sinkhorn solver)
    output = solver(ot_prob)

    return output


def extract_brenier_potential(sinkhorn_output: SinkhornOutput) -> jnp.ndarray:
    """
    Extract Brenier potential φ from Sinkhorn output.

    The Brenier potential is related to the dual potentials by:
        φ(x) = f(x) / ε

    This potential is used to compute the surrogate gradients.

    Args:
        sinkhorn_output: Output from solve_sinkhorn

    Returns:
        Brenier potential (d², ) as flat array
    """
    epsilon = float(sinkhorn_output.ot_prob.epsilon)
    phi = sinkhorn_output.f / epsilon
    return phi


def compute_transport_cost(
    mu: jnp.ndarray,
    target: jnp.ndarray,
    epsilon: float,
    d: int
) -> float:
    """
    Compute regularized optimal transport cost between two measures.

    This is a convenience function for evaluating the loss without
    needing the full Sinkhorn output.

    Args:
        mu: Source measure (d, d)
        target: Target measure (d, d)
        epsilon: Regularization parameter
        d: Grid dimension

    Returns:
        Regularized OT cost (scalar)
    """
    # Create temporary solver
    solver = Sinkhorn(
        lse_mode=True,
        threshold=1e-3,
        max_iterations=2000
    )

    # Flatten measures
    mu_flat = mu.ravel()
    target_flat = target.ravel()

    # Solve
    output = solve_sinkhorn(solver, mu_flat, target_flat, epsilon, d=d)

    return float(output.reg_ot_cost)
