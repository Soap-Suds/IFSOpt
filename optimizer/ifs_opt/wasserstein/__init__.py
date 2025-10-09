"""
Wasserstein Distance and Optimal Transport Module
==================================================

This module provides optimal transport solvers and gradient computation
for IFS optimization using Wasserstein distances.
"""

from ifs_opt.wasserstein.sinkhorn import (
    solve_sinkhorn,
    extract_brenier_potential,
    compute_transport_cost,
)

from ifs_opt.wasserstein.gradients import (
    compute_surrogate_gradients,
    compute_F_gradients_only,
    compute_p_gradients_only,
)

__all__ = [
    # Sinkhorn solver
    'solve_sinkhorn',
    'extract_brenier_potential',
    'compute_transport_cost',

    # Gradient computation
    'compute_surrogate_gradients',
    'compute_F_gradients_only',
    'compute_p_gradients_only',
]
