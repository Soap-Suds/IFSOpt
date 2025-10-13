"""
IFS Optimization Package
========================

High-performance JAX-based optimization for Iterated Function Systems (IFS)
using optimal transport and surrogate gradients.

Main Components:
- orchestrator: Training loop and state management
- ifs: Fixed measure computation and transformations
- mmd: MMD loss computation

Quick Start:
    ```python
    from ifs_opt import IFSOptimizer, TrainingConfig
    import jax.numpy as jnp

    # Configure
    config = TrainingConfig(d=256, num_steps=100)
    optimizer = IFSOptimizer(config, n_transforms=3)

    # Initialize IFS
    F_init = jnp.stack([...])  # (3, 3, 3)
    p_init = jnp.array([1/3, 1/3, 1/3])

    # Load target
    target = load_image(...)  # (256, 256)

    # Optimize
    final_state, history = optimizer.train(F_init, p_init, target)
    ```
"""

__version__ = '1.0.0'

# Note: This module contains low-level orchestrator components.
# For simple usage, use optimizer.IFSOptimizer instead.

__all__ = []
