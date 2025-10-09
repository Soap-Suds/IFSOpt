"""
IFS (Iterated Function System) Module
======================================

This module contains core IFS computations:
- Fixed measure computation (stationary measure of IFS)
- Grid and coordinate transformation utilities
"""

from ifs_opt.ifs.transformations import (
    create_base_grid_homogeneous,
    create_coord_grid,
    compute_transformed_coords,
    compute_inverse_transformed_coords,
    compute_all_transformed_coords,
    compute_inverse_transforms,
    compute_jacobian_determinants,
    validate_affine_structure,
    validate_invertibility,
)

__all__ = [
    # Grid creation
    'create_base_grid_homogeneous',
    'create_coord_grid',

    # Coordinate transformations
    'compute_transformed_coords',
    'compute_inverse_transformed_coords',
    'compute_all_transformed_coords',

    # Matrix utilities
    'compute_inverse_transforms',
    'compute_jacobian_determinants',

    # Validation
    'validate_affine_structure',
    'validate_invertibility',
]
