"""
MMD Kernel Functions
====================

FFT-accelerated Gaussian kernel precomputation for efficient MMD computation.
Kernels are precomputed once and reused across all optimization steps.

Design:
- Gaussian kernels in Fourier domain for fast convolution
- Multi-scale kernels via multiple bandwidths
- Periodic boundary conditions (wrapping for grid convolution)
"""

import jax
import jax.numpy as jnp
from functools import partial
from typing import Tuple


@partial(jax.jit, static_argnames=['size'])
def create_gaussian_kernel_fft(size: int, bandwidth: float) -> jnp.ndarray:
    """
    Create FFT of Gaussian kernel for grid convolution.

    The kernel k(x, y) = exp(-||x - y||² / (2σ²)) is created in spatial
    domain with periodic boundary conditions, then transformed to Fourier
    domain for efficient convolution.

    Args:
        size: Grid dimension (d) - must be static for JIT compilation
        bandwidth: Kernel bandwidth σ

    Returns:
        kernel_fft: FFT of kernel (size, size) complex array

    Notes:
        - Uses periodic distance for grid boundaries
        - Returns FFT (not spatial kernel) for direct use in convolution
        - size is a static argument (triggers recompilation if changed)
    """
    # Create coordinate grids
    rows = jnp.arange(size)
    cols = jnp.arange(size)
    grid_y, grid_x = jnp.meshgrid(rows, cols, indexing='ij')

    # Compute periodic distances (torus topology)
    dist_x = jnp.minimum(grid_x, size - grid_x)
    dist_y = jnp.minimum(grid_y, size - grid_y)
    sq_dist = dist_x**2 + dist_y**2

    # Gaussian kernel
    gamma = 1.0 / (2 * bandwidth**2)
    kernel = jnp.exp(-gamma * sq_dist)

    # Transform to Fourier domain
    kernel_fft = jnp.fft.fft2(kernel)

    return kernel_fft


def create_multiscale_kernel_ffts(
    size: int,
    bandwidths: Tuple[float, ...]
) -> Tuple[jnp.ndarray, ...]:
    """
    Create multiple kernel FFTs for multi-scale MMD.

    Multi-scale kernels help detect discrepancies at different spatial scales:
    - Small bandwidth: Captures fine details
    - Large bandwidth: Captures coarse structure

    Args:
        size: Grid dimension (d)
        bandwidths: Tuple of kernel bandwidths (σ₁, σ₂, ..., σₖ)

    Returns:
        kernel_ffts: Tuple of FFT kernels, one per bandwidth

    Example:
        ```python
        bandwidths = (1.0, 5.0, 10.0, 50.0)
        kernel_ffts = create_multiscale_kernel_ffts(1024, bandwidths)
        ```

    Notes:
        - This function is NOT JIT-compiled (executed once at setup)
        - Each kernel FFT is JIT-compiled individually
        - Bandwidths should be provided as a tuple (immutable, hashable)
    """
    kernel_ffts = tuple(
        create_gaussian_kernel_fft(size, bw) for bw in bandwidths
    )
    return kernel_ffts


@partial(jax.jit, static_argnames=['num_kernels'])
def sum_multiscale_convolutions(
    img: jnp.ndarray,
    kernel_ffts: Tuple[jnp.ndarray, ...],
    num_kernels: int
) -> jnp.ndarray:
    """
    Convolve image with multiple kernels and sum results.

    This efficiently computes: Σᵢ kᵢ ⊛ img for multiple kernels kᵢ.

    Args:
        img: Input image (size, size)
        kernel_ffts: Tuple of kernel FFTs (each size, size)
        num_kernels: Number of kernels (static for JIT)

    Returns:
        Summed convolution result (size, size)

    Implementation:
        Uses FFT convolution theorem: f ⊛ g = F⁻¹(F(f) · F(g))
    """
    img_fft = jnp.fft.fft2(img)

    # Sum convolutions across all scales
    result = jnp.zeros_like(img, dtype=jnp.float32)
    for i in range(num_kernels):
        conv_fft = img_fft * kernel_ffts[i]
        conv = jnp.fft.ifft2(conv_fft).real
        result = result + conv

    return result
