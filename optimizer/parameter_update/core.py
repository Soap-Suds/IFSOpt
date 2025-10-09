"""
Core implementation of parameter updates for IFS optimization.

Design Philosophy:
-----------------
1. **JIT Compilation**: All update functions are JIT-compiled for GPU acceleration
2. **Numerical Stability**: Includes safeguards against overflow/underflow
3. **Flexible Learning Rates**: Support both fixed and per-component learning rates
4. **Gradient Monitoring**: Warns when gradients are unusually large
5. **Probability Constraints**: Enforces minimum threshold and normalization

Performance Optimizations:
-------------------------
- JIT-compiled update kernels
- GPU-accelerated operations via JAX
- Vectorized operations using einsum and vmap
- Minimal recompilation overhead
- Pre-computed coordinate grids
"""

import jax
import jax.numpy as jnp
from functools import partial
from typing import Optional, Tuple, Union, List
import warnings


# ============================================================================
# Coordinate Grid Creation (for F gradient computation)
# ============================================================================

@partial(jax.jit, static_argnames=['d'])
def _create_coord_grid(d: int) -> jnp.ndarray:
    """
    Create coordinate grid in [0, 1] x [0, 1] for gradient computation.

    This matches the coordinate system used in fixed_measure and surrogate_gradients.

    Args:
        d: Grid dimension

    Returns:
        Coordinate grid (2, d, d) where [0] is x-coords and [1] is y-coords
    """
    y_coords = jnp.linspace(0.0, 1.0, d, dtype=jnp.float32)
    x_coords = jnp.linspace(0.0, 1.0, d, dtype=jnp.float32)
    grid_y, grid_x = jnp.meshgrid(y_coords, x_coords, indexing='ij')

    coord_grid = jnp.stack([grid_x, grid_y], axis=0)  # (2, d, d)
    return coord_grid


# ============================================================================
# F Gradient Processing (Vector Field → Matrix Gradients)
# ============================================================================

@jax.jit
def _process_single_F_gradient(grad_f_i: jnp.ndarray, coord_grid: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Process gradient vector field for a single transformation f_i.

    Given:
        f_i(x) = A_i @ x + b_i
        grad_f_i: gradient vector field (2, d, d)

    Compute:
        grad_A[s, t] = sum over x: grad_f_i(x)[s] * x[t]
        grad_b[s] = sum over x: grad_f_i(x)[s]

    Args:
        grad_f_i: Gradient vector field (2, d, d)
        coord_grid: Coordinate grid (2, d, d)

    Returns:
        grad_A: Gradient for linear part (2, 2)
        grad_b: Gradient for translation part (2,)
    """
    # Compute A gradient using einsum: grad_A[s,t] = sum_ij grad_f_i[s,i,j] * coord_grid[t,i,j]
    grad_A = jnp.einsum('sij,tij->st', grad_f_i, coord_grid)

    # Compute b gradient: grad_b[s] = sum_ij grad_f_i[s,i,j]
    grad_b = jnp.sum(grad_f_i, axis=(1, 2))

    return grad_A, grad_b


@partial(jax.jit, static_argnames=['d'])
def _process_all_F_gradients(Fgrads: jnp.ndarray, coord_grid: jnp.ndarray, d: int) -> jnp.ndarray:
    """
    Process gradient vector fields for all transformations.

    Args:
        Fgrads: Gradient vector fields from surrogate_gradients (n, 2, d, d)
        coord_grid: Coordinate grid (2, d, d)
        d: Grid dimension

    Returns:
        grad_F: Gradients in (3, 3) homogeneous format (n, 3, 3)
    """
    # Vectorize over all n transformations
    compute_fn = lambda grad_f_i: _process_single_F_gradient(grad_f_i, coord_grid)
    grad_A_all, grad_b_all = jax.vmap(compute_fn)(Fgrads)
    # grad_A_all: (n, 2, 2)
    # grad_b_all: (n, 2)

    # Convert to (3, 3) homogeneous format
    n = Fgrads.shape[0]
    grad_F = jnp.zeros((n, 3, 3), dtype=jnp.float32)

    # Top-left 2x2: A gradients
    grad_F = grad_F.at[:, :2, :2].set(grad_A_all)

    # Top-right 2x1: b gradients
    grad_F = grad_F.at[:, :2, 2].set(grad_b_all)

    # Bottom row remains [0, 0, 0]

    return grad_F


# ============================================================================
# Gradient Descent Updates for F
# ============================================================================

@jax.jit
def _gradient_descent_F_uniform(F: jnp.ndarray, grad_F: jnp.ndarray,
                                 eta_A: float, eta_b: float) -> jnp.ndarray:
    """
    Apply gradient descent to F with uniform learning rates.

    Args:
        F: Current transformations (n, 3, 3)
        grad_F: Gradients (n, 3, 3)
        eta_A: Learning rate for A (linear part)
        eta_b: Learning rate for b (translation)

    Returns:
        Updated F (n, 3, 3)
    """
    # Create learning rate matrix
    n = F.shape[0]
    lr_matrix = jnp.ones((3, 3), dtype=jnp.float32)
    lr_matrix = lr_matrix.at[:2, :2].set(eta_A)  # A part
    lr_matrix = lr_matrix.at[:2, 2].set(eta_b)    # b part
    lr_matrix = lr_matrix.at[2, :].set(0.0)       # Bottom row (no update)

    # Gradient descent: F_new = F - lr * grad_F
    F_new = F - lr_matrix[None, :, :] * grad_F

    # Enforce affine structure: bottom row = [0, 0, 1]
    F_new = F_new.at[:, 2, :].set(jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32))

    return F_new


@jax.jit
def _gradient_descent_F_percomponent(F: jnp.ndarray, grad_F: jnp.ndarray,
                                      eta_A: jnp.ndarray, eta_b: jnp.ndarray) -> jnp.ndarray:
    """
    Apply gradient descent to F with per-transformation learning rates.

    Args:
        F: Current transformations (n, 3, 3)
        grad_F: Gradients (n, 3, 3)
        eta_A: Learning rates for A, per transformation (n,)
        eta_b: Learning rates for b, per transformation (n,)

    Returns:
        Updated F (n, 3, 3)
    """
    n = F.shape[0]

    # Create per-transformation learning rate matrices
    lr_matrices = jnp.ones((n, 3, 3), dtype=jnp.float32)

    # A part: apply eta_A to top-left 2x2
    for i in range(2):
        for j in range(2):
            lr_matrices = lr_matrices.at[:, i, j].set(eta_A)

    # b part: apply eta_b to top-right column
    lr_matrices = lr_matrices.at[:, 0, 2].set(eta_b)
    lr_matrices = lr_matrices.at[:, 1, 2].set(eta_b)

    # Bottom row: no update
    lr_matrices = lr_matrices.at[:, 2, :].set(0.0)

    # Gradient descent
    F_new = F - lr_matrices * grad_F

    # Enforce affine structure
    F_new = F_new.at[:, 2, :].set(jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32))

    return F_new


# ============================================================================
# Mirror Descent Updates for p
# ============================================================================

@jax.jit
def _mirror_descent_p_uniform(p: jnp.ndarray, grad_p: jnp.ndarray,
                               eta_p: float, min_prob: float) -> jnp.ndarray:
    """
    Mirror descent update with uniform learning rate.

    Args:
        p: Current probability vector (n,)
        grad_p: Gradient vector (n,)
        eta_p: Learning rate
        min_prob: Minimum probability threshold

    Returns:
        Updated probability vector (n,)
    """
    p_updated = p * jnp.exp(eta_p * grad_p)
    p_updated = jnp.maximum(p_updated, min_prob)
    p_normalized = p_updated / jnp.sum(p_updated)
    return p_normalized


@jax.jit
def _mirror_descent_p_percomponent(p: jnp.ndarray, grad_p: jnp.ndarray,
                                    eta_p: jnp.ndarray, min_prob: float) -> jnp.ndarray:
    """
    Mirror descent update with per-component learning rates.

    Args:
        p: Current probability vector (n,)
        grad_p: Gradient vector (n,)
        eta_p: Learning rates per component (n,)
        min_prob: Minimum probability threshold

    Returns:
        Updated probability vector (n,)
    """
    p_updated = p * jnp.exp(eta_p * grad_p)
    p_updated = jnp.maximum(p_updated, min_prob)
    p_normalized = p_updated / jnp.sum(p_updated)
    return p_normalized


# ============================================================================
# Gradient Statistics (for monitoring)
# ============================================================================

@jax.jit
def _compute_gradient_stats_vector(grad: jnp.ndarray) -> Tuple[float, float, float]:
    """Compute statistics for vector gradient (p)."""
    l2_norm = jnp.linalg.norm(grad)
    max_abs = jnp.max(jnp.abs(grad))
    mean_abs = jnp.mean(jnp.abs(grad))
    return l2_norm, max_abs, mean_abs


@jax.jit
def _compute_gradient_stats_matrix(grad: jnp.ndarray) -> Tuple[float, float, float]:
    """Compute statistics for matrix gradient (F)."""
    l2_norm = jnp.linalg.norm(grad.reshape(-1))
    max_abs = jnp.max(jnp.abs(grad))
    mean_abs = jnp.mean(jnp.abs(grad))
    return l2_norm, max_abs, mean_abs


# ============================================================================
# Solver Class
# ============================================================================

class ParameterUpdater:
    """
    High-performance parameter updater for IFS optimization.

    Supports updates for both F (transformation matrices) and p (probabilities)
    with flexible per-component learning rates.

    Usage:
    ------
    ```python
    # Initialize once
    updater = ParameterUpdater(
        d=256,
        default_lr_p=0.01,
        default_lr_A=0.001,
        default_lr_b=0.01
    )

    # Warmup
    updater.warmup(n_transforms=3, d=256)

    # In optimization loop
    for step in range(n_steps):
        # Update F
        grad_F = grad_solver.compute_F_gradients(F, p, T, rho_F)
        F = updater.update_F(F, grad_F)

        # Update p
        grad_p = grad_solver.compute_p_gradient(F, rho_F, psi)
        p = updater.update_p(p, -grad_p)  # Negative for descent
    ```
    """

    def __init__(self, d: int,
                 default_lr_p: Union[float, List[float]] = 0.01,
                 default_lr_A: Union[float, List[float]] = 0.001,
                 default_lr_b: Union[float, List[float]] = 0.01,
                 min_prob: float = 1e-6,
                 check_gradients: bool = True,
                 gradient_threshold_p: float = 10.0,
                 gradient_threshold_F: float = 10.0,
                 update_A: bool = True,
                 update_b: bool = True,
                 update_p: bool = True):
        """
        Initialize parameter updater.

        Args:
            d: Grid dimension (needed for coordinate grid)
            default_lr_p: Default learning rate(s) for p (scalar or list of n floats)
            default_lr_A: Default learning rate(s) for A matrix (scalar or list of n floats)
            default_lr_b: Default learning rate(s) for b vector (scalar or list of n floats)
            min_prob: Minimum probability threshold
            check_gradients: Whether to monitor gradient magnitudes
            gradient_threshold_p: Warn if |grad_p| > this value
            gradient_threshold_F: Warn if |grad_F| > this value
            update_A: Whether to update A matrix (if False, A is frozen)
            update_b: Whether to update b vector (if False, b is frozen)
            update_p: Whether to update p vector (if False, p is frozen)
        """
        self.d = d
        self.default_lr_p = default_lr_p
        self.default_lr_A = default_lr_A
        self.default_lr_b = default_lr_b
        self.min_prob = min_prob
        self.check_gradients = check_gradients
        self.gradient_threshold_p = gradient_threshold_p
        self.gradient_threshold_F = gradient_threshold_F
        self._update_A = update_A
        self._update_b = update_b
        self._update_p = update_p

        # Pre-compute coordinate grid for F gradient processing
        self.coord_grid = _create_coord_grid(d)

        self._warmed_up_p = False
        self._warmed_up_F = False

    def warmup(self, n_transforms: int = 3, d: Optional[int] = None, verbose: bool = True) -> None:
        """
        Warm up the updater by triggering JIT compilation.

        Args:
            n_transforms: Number of transformations
            d: Grid dimension (uses self.d if None)
            verbose: Print warmup status
        """
        if d is None:
            d = self.d

        if verbose:
            print(f"Warming up ParameterUpdater (n={n_transforms}, d={d})...")

        # Warmup p updates
        dummy_p = jnp.ones(n_transforms, dtype=jnp.float32) / n_transforms
        dummy_grad_p = jnp.zeros(n_transforms, dtype=jnp.float32)
        _ = self.update_p(dummy_p, dummy_grad_p, verbose=False)
        self._warmed_up_p = True

        # Warmup F updates
        dummy_F = jnp.stack([jnp.eye(3, dtype=jnp.float32)] * n_transforms, axis=0)
        dummy_Fgrads = jnp.zeros((n_transforms, 2, d, d), dtype=jnp.float32)
        _ = self.update_F(dummy_F, dummy_Fgrads, verbose=False)
        self._warmed_up_F = True

        if verbose:
            print("✓ Updater warmed up! Subsequent calls will be fast.")

    def update_p(self, p: jnp.ndarray, grad_p: jnp.ndarray,
                 eta_p: Optional[Union[float, jnp.ndarray, List[float]]] = None,
                 verbose: bool = True) -> jnp.ndarray:
        """
        Update probability vector p using mirror descent.

        Args:
            p: Current probability vector (n,)
            grad_p: Gradient vector (n,). For minimization, pass NEGATIVE gradient.
            eta_p: Learning rate (scalar, list, or array). Uses default if None.
            verbose: Print warnings

        Returns:
            Updated probability vector (n,)
        """
        # If p update is disabled, return p unchanged
        if not self._update_p:
            return p

        # Handle learning rate
        if eta_p is None:
            eta_p = self.default_lr_p

        # Convert to appropriate format
        if isinstance(eta_p, (list, tuple)):
            eta_p = jnp.array(eta_p, dtype=jnp.float32)

        # Check gradients if enabled
        if self.check_gradients and verbose:
            l2_norm, max_abs, mean_abs = _compute_gradient_stats_vector(grad_p)
            l2_norm, max_abs, mean_abs = float(l2_norm), float(max_abs), float(mean_abs)

            if max_abs > self.gradient_threshold_p:
                warnings.warn(
                    f"Large gradient detected in p update!\n"
                    f"  Max |grad_p|: {max_abs:.4e}\n"
                    f"  L2 norm:      {l2_norm:.4e}\n"
                    f"  Mean |grad|:  {mean_abs:.4e}",
                    RuntimeWarning
                )

        # Apply update
        if isinstance(eta_p, (float, int)):
            p_new = _mirror_descent_p_uniform(p, grad_p, float(eta_p), self.min_prob)
        else:
            p_new = _mirror_descent_p_percomponent(p, grad_p, eta_p, self.min_prob)

        p_new.block_until_ready()

        if verbose and not self._warmed_up_p:
            print("Note: First call includes JIT compilation overhead. Use warmup() to avoid this.")

        return p_new

    def update_F(self, F: jnp.ndarray, Fgrads: jnp.ndarray,
                 eta_A: Optional[Union[float, jnp.ndarray, List[float]]] = None,
                 eta_b: Optional[Union[float, jnp.ndarray, List[float]]] = None,
                 verbose: bool = True) -> jnp.ndarray:
        """
        Update transformation matrices F using gradient descent.

        Args:
            F: Current transformations (n, 3, 3)
            Fgrads: Gradient vector fields from surrogate_gradients (n, 2, d, d)
            eta_A: Learning rate for A matrix (scalar, list, or array). Uses default if None.
            eta_b: Learning rate for b vector (scalar, list, or array). Uses default if None.
            verbose: Print warnings

        Returns:
            Updated F (n, 3, 3)
        """
        # If both A and b updates are disabled, return F unchanged
        if not self._update_A and not self._update_b:
            return F

        # Handle learning rates - set to 0 if update is disabled
        if eta_A is None:
            eta_A = self.default_lr_A if self._update_A else 0.0
        else:
            eta_A = eta_A if self._update_A else 0.0

        if eta_b is None:
            eta_b = self.default_lr_b if self._update_b else 0.0
        else:
            eta_b = eta_b if self._update_b else 0.0

        # Convert to appropriate format
        if isinstance(eta_A, (list, tuple)):
            eta_A = jnp.array(eta_A, dtype=jnp.float32)
        if isinstance(eta_b, (list, tuple)):
            eta_b = jnp.array(eta_b, dtype=jnp.float32)

        # Process gradient vector fields into matrix gradients
        grad_F = _process_all_F_gradients(Fgrads, self.coord_grid, self.d)

        # Check gradients if enabled
        if self.check_gradients and verbose:
            l2_norm, max_abs, mean_abs = _compute_gradient_stats_matrix(grad_F)
            l2_norm, max_abs, mean_abs = float(l2_norm), float(max_abs), float(mean_abs)

            if max_abs > self.gradient_threshold_F:
                warnings.warn(
                    f"Large gradient detected in F update!\n"
                    f"  Max |grad_F|: {max_abs:.4e}\n"
                    f"  L2 norm:      {l2_norm:.4e}\n"
                    f"  Mean |grad|:  {mean_abs:.4e}",
                    RuntimeWarning
                )

        # Apply update
        if isinstance(eta_A, (float, int)) and isinstance(eta_b, (float, int)):
            F_new = _gradient_descent_F_uniform(F, grad_F, float(eta_A), float(eta_b))
        else:
            # Convert scalars to arrays if needed
            n = F.shape[0]
            if isinstance(eta_A, (float, int)):
                eta_A = jnp.full(n, float(eta_A), dtype=jnp.float32)
            if isinstance(eta_b, (float, int)):
                eta_b = jnp.full(n, float(eta_b), dtype=jnp.float32)

            F_new = _gradient_descent_F_percomponent(F, grad_F, eta_A, eta_b)

        F_new.block_until_ready()

        if verbose and not self._warmed_up_F:
            print("Note: First call includes JIT compilation overhead. Use warmup() to avoid this.")

        return F_new
