"""
IFS Optimization Package
========================

High-performance JAX-based optimization for Iterated Function Systems (IFS)
using optimal transport and surrogate gradients.

Main Components:
- orchestrator: Training loop and state management
- ifs: Fixed measure computation and transformations
- wasserstein: Optimal transport and gradient computation
- optimizer: Parameter update rules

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

from ifs_opt.orchestrator import (
    IFSOptimizer,
    TrainingConfig,
    TrainingState,
    StaticGrids,
)

# MMD loss components
from ifs_opt.mmd import (
    create_gaussian_kernel_fft,
    create_multiscale_kernel_ffts,
    compute_mmd_potential,
    compute_mmd_distance,
    compute_mmd_loss_and_potential,
)

__version__ = '1.0.0'

__all__ = [
    # Core orchestrator
    'IFSOptimizer',
    'TrainingConfig',
    'TrainingState',
    'StaticGrids',

    # MMD loss functions
    'create_gaussian_kernel_fft',
    'create_multiscale_kernel_ffts',
    'compute_mmd_potential',
    'compute_mmd_distance',
    'compute_mmd_loss_and_potential',
]
