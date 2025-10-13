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




