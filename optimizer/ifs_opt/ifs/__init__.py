"""
IFS (Iterated Function System) Module
======================================

This module contains core IFS computations:
- Fixed measure computation (stationary measure of IFS)
- Grid and coordinate transformation utilities
"""

from optimizer.ifs_opt.ifs.transformations import (
    create_base_grid_homogeneous,
    create_coord_grid,
    compute_transformed_coords,
    compute_all_transformed_coords,
)

__all__ = [
    # Grid creation
    'create_base_grid_homogeneous',
    'create_coord_grid',

    # Coordinate transformations
    'compute_transformed_coords',
    'compute_all_transformed_coords',
]
