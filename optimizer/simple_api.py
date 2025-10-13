"""
Simple API Facade for IFS Optimization
=======================================

This provides a dead-simple interface that wraps the existing working orchestrator.

Usage:
    >>> from optimizer import IFSOptimizer
    >>> import jax.numpy as jnp
    >>>
    >>> # Load target
    >>> target = jnp.array(...)  # (d, d)
    >>>
    >>> # Initialize and solve - that's it!
    >>> optimizer = IFSOptimizer(target, n_transforms=3)
    >>> result = optimizer.solve(num_steps=100)
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Optional, Dict

# Import the working orchestrator components
from optimizer.ifs_opt.orchestrator import (
    IFSOptimizer as _IFSOptimizerInternal,
    TrainingConfig,
    TrainingState
)


class IFSOptimizer:
    """
    Simple, user-friendly interface for IFS optimization.

    This is a thin wrapper around the existing working orchestrator that provides
    a simpler initialization interface.

    Example:
        >>> target = load_image("target.png")
        >>> opt = IFSOptimizer(target, n_transforms=3)
        >>> result = opt.solve(num_steps=100)
        >>> print(f"Final loss: {result['loss']:.6e}")
    """

    def __init__(self,
                 target: jnp.ndarray,
                 n_transforms: int = 3,
                 F: Optional[jnp.ndarray] = None,
                 p: Optional[jnp.ndarray] = None,
                 d: Optional[int] = None):
        """
        Initialize the IFS optimizer.

        Args:
            target: Target measure to approximate (d, d) - will be normalized
            n_transforms: Number of IFS transformations
            F: Optional initial transformations (n_transforms, 3, 3).
               If None, will be randomly initialized.
            p: Optional initial probabilities (n_transforms,).
               If None, will use uniform distribution.
            d: Grid dimension. If None, inferred from target shape.
        """
        # Normalize and store target
        self.target = jnp.array(target, dtype=jnp.float32)
        self.target = self.target / self.target.sum()

        # Infer grid dimension
        if d is None:
            d = self.target.shape[0]
            if self.target.shape[0] != self.target.shape[1]:
                raise ValueError(f"Target must be square, got shape {self.target.shape}")

        self.d = d
        self.n_transforms = n_transforms

        # Initialize F if not provided
        if F is None:
            self.F = self._initialize_random_F()
        else:
            self.F = jnp.array(F, dtype=jnp.float32)
            if self.F.shape != (n_transforms, 3, 3):
                raise ValueError(f"F must have shape ({n_transforms}, 3, 3), got {self.F.shape}")

        # Initialize p if not provided
        if p is None:
            self.p = jnp.ones(n_transforms, dtype=jnp.float32) / n_transforms
        else:
            self.p = jnp.array(p, dtype=jnp.float32)
            if not jnp.allclose(self.p.sum(), 1.0):
                print(f"Warning: p doesn't sum to 1 ({self.p.sum():.6f}), normalizing...")
                self.p = self.p / self.p.sum()

        # The internal optimizer (created on first solve)
        self._optimizer = None

    def _initialize_random_F(self) -> jnp.ndarray:
        """Initialize random contractive transformations."""
        key = jax.random.PRNGKey(42)
        F_list = []

        for i in range(self.n_transforms):
            key, subkey = jax.random.split(key)

            # Random scale (contractive)
            scale = jax.random.uniform(subkey, minval=0.3, maxval=0.7)

            # Random rotation
            key, subkey = jax.random.split(key)
            angle = jax.random.uniform(subkey, minval=0.0, maxval=2*np.pi)
            c, s = jnp.cos(angle), jnp.sin(angle)

            # Random translation
            key, subkey = jax.random.split(key)
            tx = jax.random.uniform(subkey, minval=0.0, maxval=1.0-scale)
            key, subkey = jax.random.split(key)
            ty = jax.random.uniform(subkey, minval=0.0, maxval=1.0-scale)

            # Build transformation matrix
            F_i = jnp.array([
                [scale*c, -scale*s, tx],
                [scale*s, scale*c, ty],
                [0.0, 0.0, 1.0]
            ], dtype=jnp.float32)

            F_list.append(F_i)

        return jnp.stack(F_list, axis=0)

    def solve(self,
              num_steps: int = 100,
              lr_F: float = 0.0001,
              lr_p: float = 0.01,
              momentum: float = 0.0,
              use_annealing: bool = True,
              annealing_schedule: str = 'cosine',
              loss_type: str = 'mmd',
              mmd_bandwidths: tuple = (1.0, 5.0, 10.0, 50.0),
              track_best: bool = True,
              verbose: bool = True,
              update_F: bool = True,
              update_p: bool = True) -> Dict:
        """
        Solve the IFS optimization problem.

        Args:
            num_steps: Number of optimization steps
            lr_F: Learning rate for F transformations (initial value if annealing)
            lr_p: Learning rate for probabilities p (initial value if annealing)
            momentum: Initial momentum coefficient (0.0 = no momentum, will anneal to 0.95)
            use_annealing: Whether to use automatic annealing schedules
            annealing_schedule: Type of schedule ('cosine', 'exponential', 'linear', 'warmup_cosine')
            loss_type: Loss function ('mmd' or 'sinkhorn')
            mmd_bandwidths: MMD kernel bandwidths (if using MMD)
            track_best: Track best solution during training (default: True, ~160 bytes overhead)
            verbose: Print progress during optimization
            update_F: Whether to update F transformations during optimization (default: True)
            update_p: Whether to update probabilities p during optimization (default: True)

        Returns:
            Dictionary containing:
                - 'F': Final transformations (n_transforms, 3, 3)
                - 'p': Final probabilities (n_transforms,)
                - 'measure': Final fixed measure (d, d)
                - 'loss': Final loss value
                - 'losses': Loss history
                - 'times': Time per step
                - 'total_time': Total optimization time
                - 'F_best': Best F found (if track_best=True)
                - 'p_best': Best p found (if track_best=True)
                - 'best_loss': Best loss value (if track_best=True)
                - 'best_step': Step where best was found (if track_best=True)

        Note:
            When use_annealing=True (default), learning rates automatically decay from
            their initial values to 1% of initial, and momentum increases from initial
            to 0.95. This typically improves convergence significantly.
        """
        # Create config
        config = TrainingConfig(
            d=self.d,
            loss_type=loss_type,
            num_steps=num_steps,
            lr_A=lr_F,
            lr_b=lr_F,
            lr_p=lr_p,
            momentum=momentum,
            use_annealing=use_annealing,
            annealing_schedule=annealing_schedule,
            mmd_bandwidths=mmd_bandwidths,
            mmd_num_kernels=len(mmd_bandwidths),
            verbose_freq=max(1, num_steps // 10),
            update_A=update_F,
            update_b=update_F,
            update_p=update_p
        )

        # Create internal optimizer if first time
        if self._optimizer is None:
            self._optimizer = _IFSOptimizerInternal(config, self.n_transforms)

        # Run optimization
        final_state, history = self._optimizer.train(
            F_init=self.F,
            p_init=self.p,
            target=self.target,
            num_steps=num_steps,
            verbose=verbose,
            return_history=True,
            track_best=track_best
        )

        # Update stored parameters
        self.F = final_state.F
        self.p = final_state.p

        # Get final measure
        from optimizer.fixed_measure import FixedMeasureSolver
        solver = FixedMeasureSolver(d=self.d)
        F_list = [self.F[i] for i in range(self.n_transforms)]
        final_measure = solver.solve(F=F_list, p=self.p, verbose=False)

        # Build result dictionary
        result = {
            'F': final_state.F,
            'p': final_state.p,
            'measure': final_measure,
            'loss': float(final_state.loss),
            'losses': history['losses'],
            'times': history['times'],
            'total_time': history['total_time']
        }

        # Add best solution if tracked
        if track_best:
            result['F_best'] = history['F_best']
            result['p_best'] = history['p_best']
            result['best_loss'] = history['best_loss']
            result['best_step'] = history['best_step']

        return result

    def get_current_measure(self) -> jnp.ndarray:
        """
        Compute the fixed measure of the current IFS parameters.

        Returns:
            Fixed measure (d, d)
        """
        from optimizer.fixed_measure import FixedMeasureSolver
        solver = FixedMeasureSolver(d=self.d)
        F_list = [self.F[i] for i in range(self.n_transforms)]
        return solver.solve(F=F_list, p=self.p, verbose=False)
