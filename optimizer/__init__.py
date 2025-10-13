"""
IFS Optimizer Package
=====================

A complete optimization framework for Iterated Function Systems (IFS) using JAX.

Simple Usage:
    ```python
    from optimizer import IFSOptimizer
    import jax.numpy as jnp

    # Load target
    target = jnp.array(...)  # (d, d)

    # Initialize and solve
    optimizer = IFSOptimizer(target, n_transforms=3)
    result = optimizer.solve(num_steps=100)

    # Access results
    print(f"Loss: {result['loss']:.6e}")
    ```

Core Components:
- IFSOptimizer: Simple, high-level API (recommended)
- fixed_measure: Fixed measure computations for IFS
- parameter_update: Momentum-based parameter updates
- surrogate_gradients: Surrogate gradient methods
- ifs_opt: Low-level orchestrator for advanced usage
"""

__version__ = "2.0.0"

# Export simple API
from .simple_api import IFSOptimizer

# Export memory utilities for convenience
from .memory_utils import (
    clear_jax_caches,
    force_device_sync,
    optimize_memory_for_loop,
    get_memory_info
)

__all__ = [
    'IFSOptimizer',
    'clear_jax_caches',
    'force_device_sync',
    'optimize_memory_for_loop',
    'get_memory_info',
]
