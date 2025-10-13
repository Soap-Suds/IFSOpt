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

    # Initialize and solve with automatic annealing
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
- annealing: Automatic learning rate and momentum scheduling
- ifs_opt: Low-level orchestrator for advanced usage
"""

__version__ = "2.1.0"

# Export simple API
from .simple_api import IFSOptimizer

# Export memory utilities for convenience
from .memory_utils import (
    clear_jax_caches,
    force_device_sync,
    optimize_memory_for_loop,
    get_memory_info
)

# Export annealing utilities for advanced users
from .annealing import AnnealingSchedule

__all__ = [
    'IFSOptimizer',
    'AnnealingSchedule',
    'clear_jax_caches',
    'force_device_sync',
    'optimize_memory_for_loop',
    'get_memory_info',
]
