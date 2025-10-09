"""
IFS Optimizer Package
=====================

A complete optimization framework for Iterated Function Systems (IFS) using JAX.

Core Components:
- fixed_measure: Fixed measure computations for IFS
- parameter_update: Parameter gradient computation and updates
- surrogate_gradients: Surrogate gradient methods for discrete optimization
- ifs_opt: Main orchestrator that combines all components
- memory_utils: Memory management utilities for long optimization runs

Usage:
    ```python
    from optimizer.ifs_opt import optimize_ifs

    # Run optimization
    result = optimize_ifs(config)
    ```
"""

__version__ = "0.1.0"

# Export memory utilities for convenience
from .memory_utils import (
    clear_jax_caches,
    force_device_sync,
    optimize_memory_for_loop,
    get_memory_info
)
