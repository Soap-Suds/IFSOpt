"""
Parameter Update Module for IFS Optimization
=============================================

High-performance JAX implementation for updating IFS parameters (F, p)
using various optimization methods:
- Mirror descent for probability vector p
- Gradient descent for transformation matrices F

Optimized for use in optimization loops with minimal recompilation overhead.
"""

from .core import (
    ParameterUpdater
)

__all__ = [
    'ParameterUpdater'
]
__version__ = '2.0.0'
