"""
Momentum-based parameter updater - significantly improves convergence over vanilla gradient descent.
"""

import jax
import jax.numpy as jnp
from typing import Tuple


@jax.jit
def _process_single_F_gradient(grad_f_i: jnp.ndarray, coord_grid: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Process gradient vector field for a single transformation.

    Args:
        grad_f_i: Gradient vector field (2, d, d)
        coord_grid: Coordinate grid (2, d, d)

    Returns:
        grad_A: Gradient for linear part (2, 2)
        grad_b: Gradient for translation part (2,)
    """
    # Compute A gradient using einsum
    grad_A = jnp.einsum('sij,tij->st', grad_f_i, coord_grid)

    # Compute b gradient
    grad_b = jnp.sum(grad_f_i, axis=(1, 2))

    return grad_A, grad_b


@jax.jit
def _process_all_F_gradients(Fgrads: jnp.ndarray, coord_grid: jnp.ndarray) -> jnp.ndarray:
    """
    Process gradient vector fields for all transformations.

    Args:
        Fgrads: Gradient vector fields from surrogate_gradients (n, 2, d, d)
        coord_grid: Coordinate grid (2, d, d)

    Returns:
        grad_F: Gradients in (3, 3) homogeneous format (n, 3, 3)
    """
    # Vectorize over all n transformations
    compute_fn = lambda grad_f_i: _process_single_F_gradient(grad_f_i, coord_grid)
    grad_A_all, grad_b_all = jax.vmap(compute_fn)(Fgrads)

    # Convert to (3, 3) homogeneous format
    n = Fgrads.shape[0]
    grad_F = jnp.zeros((n, 3, 3), dtype=jnp.float32)

    # Top-left 2x2: A gradients
    grad_F = grad_F.at[:, :2, :2].set(grad_A_all)

    # Top-right 2x1: b gradients
    grad_F = grad_F.at[:, :2, 2].set(grad_b_all)

    return grad_F


@jax.jit
def _momentum_update_F(F: jnp.ndarray, grad_F: jnp.ndarray, v_F: jnp.ndarray,
                       lr: float, momentum: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Momentum update for F."""
    v_F = momentum * v_F + lr * grad_F
    F_new = F - v_F
    # Enforce affine structure
    F_new = F_new.at[:, 2, :].set(jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32))
    return F_new, v_F


@jax.jit
def _momentum_update_p(p: jnp.ndarray, grad_p: jnp.ndarray, v_p: jnp.ndarray,
                       lr: float, momentum: float, min_prob: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Momentum update for p with mirror descent."""
    v_p = momentum * v_p + lr * grad_p
    p_updated = p * jnp.exp(-v_p)
    p_updated = jnp.maximum(p_updated, min_prob)
    p_normalized = p_updated / jnp.sum(p_updated)
    return p_normalized, v_p


class MomentumParameterUpdater:
    """
    Momentum-based parameter updater for IFS optimization.

    Provides significant speedup over vanilla gradient descent by accumulating
    velocity in consistent gradient directions.
    """

    def __init__(self, d: int, lr_F: float = 0.0001, lr_p: float = 0.01,
                 momentum: float = 0.9, min_prob: float = 1e-6):
        """
        Args:
            d: Grid dimension
            lr_F: Learning rate for F transformations
            lr_p: Learning rate for probabilities p
            momentum: Momentum coefficient (typically 0.9 or 0.95)
            min_prob: Minimum probability threshold
        """
        self.d = d
        self.lr_F = lr_F
        self.lr_p = lr_p
        self.momentum = momentum
        self.min_prob = min_prob

        # Create coordinate grid for F gradient processing
        from optimizer.ifs_opt.ifs.transformations import create_coord_grid
        self.coord_grid = create_coord_grid(d)

        # Velocity buffers (initialized on first call)
        self.v_F = None
        self.v_p = None

    def warmup(self, n_transforms: int):
        """Initialize velocity buffers."""
        self.v_F = jnp.zeros((n_transforms, 3, 3), dtype=jnp.float32)
        self.v_p = jnp.zeros(n_transforms, dtype=jnp.float32)

    def update_F(self, F: jnp.ndarray, Fgrads: jnp.ndarray) -> jnp.ndarray:
        """
        Update F with momentum.

        Args:
            F: Current transformations (n, 3, 3)
            Fgrads: Gradient vector fields (n, 2, d, d)

        Returns:
            Updated F (n, 3, 3)
        """
        if self.v_F is None:
            self.warmup(F.shape[0])

        # Process vector field gradients into matrix gradients
        grad_F = _process_all_F_gradients(Fgrads, self.coord_grid)

        F_new, self.v_F = _momentum_update_F(F, grad_F, self.v_F, self.lr_F, self.momentum)
        F_new.block_until_ready()
        return F_new

    def update_p(self, p: jnp.ndarray, grad_p: jnp.ndarray) -> jnp.ndarray:
        """Update p with momentum."""
        if self.v_p is None:
            self.warmup(p.shape[0])

        p_new, self.v_p = _momentum_update_p(p, grad_p, self.v_p, self.lr_p, self.momentum, self.min_prob)
        p_new.block_until_ready()
        return p_new
