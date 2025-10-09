"""
Surrogate Gradient Computation for IFS Optimization
====================================================

High-performance JAX implementation for computing surrogate gradients
for Iterated Function Systems (IFS) optimization using optimal transport.

Optimized for use in optimization loops with minimal recompilation overhead.
"""

from .core import (
    SurrogateGradientSolver,
    compute_auxiliary_potential,
    compute_gradient_field,
    T_star_operator
)

__all__ = [
    'SurrogateGradientSolver',
    'compute_auxiliary_potential',
    'compute_gradient_field',
    'T_star_operator'
]
__version__ = '1.0.0'
