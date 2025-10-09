"""
Centralized Grid Transformation Utilities for IFS Optimization
===============================================================

This module provides the core coordinate grid creation and transformation
functions used across all IFS optimization components. By centralizing these
operations, we:

1. Eliminate code duplication between fixed_measure and surrogate_gradients
2. Ensure consistency in coordinate systems across the pipeline
3. Maximize JIT compilation efficiency through shared compilation

Performance Notes:
------------------
- All functions are JIT-compiled with static grid dimension (d)
- Grid creation functions are typically called once at initialization
- Transformation functions are called repeatedly in hot loops
- Using homogeneous coordinates enables efficient affine transformations
"""

import jax
import jax.numpy as jnp
from functools import partial
from typing import Tuple


# ============================================================================
# Grid Creation Functions (called once at initialization)
# ============================================================================

@partial(jax.jit, static_argnames=['d'])
def create_base_grid_homogeneous(d: int) -> jnp.ndarray:
    """
    Create base grid in homogeneous coordinates [0,1]² → R³.

    This format is used by fixed_measure and surrogate_gradients modules
    for applying projective transformations efficiently.

    Args:
        d: Grid dimension (typically a power of 2: 128, 256, 512, ...)

    Returns:
        Base grid (d², 3) in homogeneous coordinates:
            grid[i] = [x, y, 1] where (x,y) ∈ [0,1]²

    Example:
        For d=2, output is:
        [[0.0, 0.0, 1.0],   # (0,0)
         [1.0, 0.0, 1.0],   # (1,0)
         [0.0, 1.0, 1.0],   # (0,1)
         [1.0, 1.0, 1.0]]   # (1,1)
    """
    y_coords = jnp.linspace(0.0, 1.0, d, dtype=jnp.float32)
    x_coords = jnp.linspace(0.0, 1.0, d, dtype=jnp.float32)
    grid_y, grid_x = jnp.meshgrid(y_coords, x_coords, indexing='ij')

    base_grid = jnp.stack([
        grid_x.ravel(),
        grid_y.ravel(),
        jnp.ones(d * d, dtype=jnp.float32)
    ], axis=1)  # (d², 3)

    return base_grid


@partial(jax.jit, static_argnames=['d'])
def create_coord_grid(d: int) -> jnp.ndarray:
    """
    Create coordinate grid in normalized format [0,1]².

    This format is used by parameter_update module for computing
    gradients with respect to transformation parameters.

    Args:
        d: Grid dimension

    Returns:
        Coordinate grid (2, d, d) where:
            grid[0] = x-coordinates (column index / (d-1))
            grid[1] = y-coordinates (row index / (d-1))
    """
    y_coords = jnp.linspace(0.0, 1.0, d, dtype=jnp.float32)
    x_coords = jnp.linspace(0.0, 1.0, d, dtype=jnp.float32)
    grid_y, grid_x = jnp.meshgrid(y_coords, x_coords, indexing='ij')

    coord_grid = jnp.stack([grid_x, grid_y], axis=0)  # (2, d, d)
    return coord_grid


# ============================================================================
# Coordinate Transformation Functions (hot-path, called in inner loops)
# ============================================================================

@partial(jax.jit, static_argnames=['d'])
def compute_transformed_coords(f: jnp.ndarray, base_grid: jnp.ndarray,
                               d: int) -> jnp.ndarray:
    """
    Apply affine transformation f to base grid and convert to pixel coordinates.

    This is the core transformation kernel used by both fixed_measure and
    surrogate_gradients modules. It performs the sequence:
        1. Apply transformation: f @ grid (matrix-vector product)
        2. De-homogenize: (x/w, y/w)
        3. Convert to pixel indices: normalized → [0, d-1]

    Args:
        f: Affine transformation matrix (3, 3) in homogeneous coordinates
        base_grid: Base grid in homogeneous coords (d², 3)
        d: Grid dimension

    Returns:
        Pixel coordinates (2, d, d) suitable for jax.scipy.ndimage.map_coordinates
        where coords[0] = y-indices, coords[1] = x-indices (row-major indexing)

    Mathematical Details:
        For transformation f = [A | b] where A is 2×2 linear part, b is 2×1 translation:
                           [0 | 1]

        Transformed point: f @ [x, y, 1]ᵀ = [A @ [x,y]ᵀ + b, 1]ᵀ

    Performance Notes:
        - Matrix multiply is O(d²) operations
        - JAX fuses division and multiplication operations
        - Output coordinates may fall outside [0, d-1] (handled by map_coordinates)
    """
    # Apply transformation: (3, 3) @ (3, d²) = (3, d²)
    transformed = f @ base_grid.T

    # De-homogenize: project back to affine plane
    x_norm = transformed[0] / transformed[2]
    y_norm = transformed[1] / transformed[2]

    # Convert normalized [0,1] to pixel indices [0, d-1]
    x_pixel = x_norm * (d - 1.0)
    y_pixel = y_norm * (d - 1.0)

    # Stack as (y, x) for map_coordinates (row-major convention)
    coords = jnp.stack([
        y_pixel.reshape(d, d),
        x_pixel.reshape(d, d)
    ], axis=0)

    return coords


@partial(jax.jit, static_argnames=['d'])
def compute_inverse_transformed_coords(f_inv: jnp.ndarray, base_grid: jnp.ndarray,
                                      d: int) -> jnp.ndarray:
    """
    Apply inverse transformation f⁻¹ to base grid.

    This is a specialized version of compute_transformed_coords for the
    fixed_measure module, which works with inverse transformations to
    implement the pullback operator.

    Args:
        f_inv: Inverse transformation matrix (3, 3)
        base_grid: Base grid in homogeneous coords (d², 3)
        d: Grid dimension

    Returns:
        Pixel coordinates (2, d, d) for map_coordinates

    Note: This is functionally identical to compute_transformed_coords,
    but kept separate for semantic clarity (forward vs inverse transform).
    """
    return compute_transformed_coords(f_inv, base_grid, d)


# ============================================================================
# Batch Transformation Functions (vectorized across multiple transforms)
# ============================================================================

@partial(jax.jit, static_argnames=['d'])
def compute_all_transformed_coords(F: jnp.ndarray, base_grid: jnp.ndarray,
                                   d: int) -> jnp.ndarray:
    """
    Apply multiple transformations to base grid in parallel.

    Uses vmap to vectorize coordinate transformation across all n transformations
    in the IFS. This is more efficient than a Python loop because:
    1. Single JIT compilation for all transforms
    2. Parallel execution on GPU
    3. Optimized memory access patterns

    Args:
        F: Stack of n transformation matrices (n, 3, 3)
        base_grid: Base grid (d², 3)
        d: Grid dimension

    Returns:
        All transformed coordinates (n, 2, d, d)

    Usage Example:
        >>> F = jnp.stack([f1, f2, f3], axis=0)  # 3 transforms
        >>> all_coords = compute_all_transformed_coords(F, base_grid, d)
        >>> # all_coords[i] contains coordinates for transform F[i]
    """
    compute_fn = lambda f: compute_transformed_coords(f, base_grid, d)
    return jax.vmap(compute_fn)(F)


# ============================================================================
# Coordinate System Conversions
# ============================================================================

def pixel_to_normalized(pixel_coords: jnp.ndarray, d: int) -> jnp.ndarray:
    """
    Convert pixel coordinates [0, d-1] to normalized coordinates [0, 1].

    Args:
        pixel_coords: Pixel coordinates (..., d, d)
        d: Grid dimension

    Returns:
        Normalized coordinates (..., d, d) in [0, 1]
    """
    return pixel_coords / (d - 1.0)


def normalized_to_pixel(norm_coords: jnp.ndarray, d: int) -> jnp.ndarray:
    """
    Convert normalized coordinates [0, 1] to pixel coordinates [0, d-1].

    Args:
        norm_coords: Normalized coordinates (..., d, d)
        d: Grid dimension

    Returns:
        Pixel coordinates (..., d, d) in [0, d-1]
    """
    return norm_coords * (d - 1.0)


# ============================================================================
# Transformation Matrix Utilities
# ============================================================================

@jax.jit
def compute_inverse_transforms(F: jnp.ndarray) -> jnp.ndarray:
    """
    Compute inverse transformation matrices for all transforms in IFS.

    Args:
        F: Transformation matrices (n, 3, 3)

    Returns:
        Inverse matrices (n, 3, 3)

    Note: Uses JAX's batched matrix inverse, which is efficient on GPU.
    """
    return jnp.linalg.inv(F)


@jax.jit
def compute_jacobian_determinants(F: jnp.ndarray) -> jnp.ndarray:
    """
    Compute Jacobian determinants for all transformations.

    For affine transformation f(x) = Ax + b, the Jacobian is constant
    and equals det(A).

    Args:
        F: Transformation matrices (n, 3, 3)

    Returns:
        Absolute Jacobian determinants (n,)

    Mathematical Note:
        The Jacobian determinant measures how much the transformation
        expands or contracts volume. It's needed for the push-forward
        measure operator: (f_#μ)(S) = μ(f⁻¹(S)) / |det(Df)|
    """
    # Extract 2×2 linear part (top-left block)
    A = F[:, :2, :2]

    # Compute determinants and take absolute value
    jac_dets = jnp.abs(jnp.linalg.det(A))

    return jac_dets


# ============================================================================
# Validation Functions
# ============================================================================

def validate_affine_structure(F: jnp.ndarray, tol: float = 1e-6) -> bool:
    """
    Verify that transformation matrices have proper affine structure.

    Affine transformations in homogeneous coordinates must have bottom row [0, 0, 1].

    Args:
        F: Transformation matrices (n, 3, 3)
        tol: Tolerance for floating-point comparison

    Returns:
        True if all matrices have correct structure
    """
    expected_bottom_row = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)
    return jnp.allclose(F[:, 2, :], expected_bottom_row, atol=tol)


def validate_invertibility(F: jnp.ndarray, tol: float = 1e-8) -> bool:
    """
    Check that all transformation matrices are invertible.

    A matrix is invertible iff its determinant is non-zero.

    Args:
        F: Transformation matrices (n, 3, 3)
        tol: Minimum acceptable determinant magnitude

    Returns:
        True if all matrices are invertible
    """
    dets = jnp.linalg.det(F)
    return jnp.all(jnp.abs(dets) > tol)
