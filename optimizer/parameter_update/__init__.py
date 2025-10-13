"""
Parameter Update Module for IFS Optimization
=============================================

High-performance JAX implementation for updating IFS parameters (F, p)
using momentum-based optimization:
- Momentum mirror descent for probability vector p
- Momentum gradient descent for transformation matrices F

Optimized for use in optimization loops with minimal recompilation overhead.
"""

from .adaptive import (
    MomentumParameterUpdater
)

__all__ = [
    'MomentumParameterUpdater'
]
__version__ = '2.0.0'
