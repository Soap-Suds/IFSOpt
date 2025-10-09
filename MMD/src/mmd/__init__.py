"""
MMD (Maximum Mean Discrepancy) Loss Module
===========================================

This module provides MMD-based loss computation for IFS optimization using
FFT-accelerated kernel convolutions for O(d² log d) complexity.

Main Components:
- kernel.py: Gaussian kernel FFT precomputation
- distance.py: MMD² distance computation via FFT
- potential.py: MMD potential φ computation for gradients

Usage:
    ```python
    from mmd import compute_mmd_loss_and_potential

    loss, phi = compute_mmd_loss_and_potential(
        mu_F, target, kernel_ffts, bandwidths
    )
    ```
"""

from .kernel import create_gaussian_kernel_fft, create_multiscale_kernel_ffts
from .potential import compute_mmd_potential, compute_gradient_field_from_potential
from .distance import compute_mmd_distance, compute_mmd_loss_and_potential

__all__ = [
    'create_gaussian_kernel_fft',
    'create_multiscale_kernel_ffts',
    'compute_mmd_potential',
    'compute_mmd_distance',
    'compute_mmd_loss_and_potential',
    'compute_gradient_field_from_potential',
]
