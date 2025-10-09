"""
MMD Potential Computation
==========================

Computes the MMD potential φ(x) for gradient computation using FFT-based
kernel convolutions. This potential replaces the Brenier potential in the
surrogate gradient pipeline.

Theory:
    φ(x) = 2 * (E_{x'~μ}[k(x, x')] - E_{y~ν}[k(x, y)])

where k is the kernel, μ is the source measure, and ν is the target measure.
"""

import jax
import jax.numpy as jnp
from functools import partial
from typing import Tuple


@partial(jax.jit, static_argnames=['num_kernels'])
def compute_mmd_potential(
    mu: jnp.ndarray,
    nu: jnp.ndarray,
    kernel_ffts: Tuple[jnp.ndarray, ...],
    num_kernels: int
) -> jnp.ndarray:
    """
    Compute MMD potential φ using FFT-accelerated convolutions.

    The potential is computed as:
        φ(x) = 2 * (Σᵢ kᵢ ⊛ μ - Σᵢ kᵢ ⊛ ν)

    where kᵢ are the multi-scale kernels and ⊛ denotes convolution.

    Args:
        mu: Source measure (d, d) - typically the IFS measure μ_F
        nu: Target measure (d, d) - the target image measure
        kernel_ffts: Tuple of precomputed kernel FFTs
        num_kernels: Number of kernels (static for JIT compilation)

    Returns:
        phi: MMD potential (d, d) - used for surrogate gradients

    Performance:
        - Complexity: O(k · d² log d) where k is number of kernels
        - Memory: O(d²) - no large kernel matrices
        - GPU-accelerated via JAX FFT operations

    Notes:
        - kernel_ffts should be precomputed once and reused
        - num_kernels must be static to avoid recompilation
        - Returns 2D array (not flattened) for direct use
    """
    # Compute FFTs of input measures
    mu_fft = jnp.fft.fft2(mu)
    nu_fft = jnp.fft.fft2(nu)

    # Accumulate convolutions across all kernel scales
    conv_mu = jnp.zeros_like(mu, dtype=jnp.float32)
    conv_nu = jnp.zeros_like(nu, dtype=jnp.float32)

    for i in range(num_kernels):
        # Convolution via FFT: k ⊛ μ = F⁻¹(F(k) · F(μ))
        conv_mu_i = jnp.fft.ifft2(mu_fft * kernel_ffts[i]).real
        conv_nu_i = jnp.fft.ifft2(nu_fft * kernel_ffts[i]).real

        conv_mu = conv_mu + conv_mu_i
        conv_nu = conv_nu + conv_nu_i

    # Compute potential: φ(x) = 2 * (conv_μ(x) - conv_ν(x))
    phi = 2.0 * (conv_mu - conv_nu)

    return phi


@partial(jax.jit, static_argnames=['num_kernels'])
def compute_mmd_potential_flat(
    mu: jnp.ndarray,
    nu: jnp.ndarray,
    kernel_ffts: Tuple[jnp.ndarray, ...],
    num_kernels: int
) -> jnp.ndarray:
    """
    Compute MMD potential φ and return as flattened array.

    This is a convenience wrapper around compute_mmd_potential that returns
    a flat array (d²,) for direct compatibility with surrogate gradient code.

    Args:
        mu: Source measure (d, d)
        nu: Target measure (d, d)
        kernel_ffts: Tuple of precomputed kernel FFTs
        num_kernels: Number of kernels (static)

    Returns:
        phi_flat: MMD potential (d²,) flattened array

    See Also:
        compute_mmd_potential: 2D version
    """
    phi = compute_mmd_potential(mu, nu, kernel_ffts, num_kernels)
    return phi.ravel()


@jax.jit
def compute_gradient_field_from_potential(phi: jnp.ndarray) -> jnp.ndarray:
    """
    Compute gradient vector field T from scalar potential φ.

    This is a JIT-compiled version that prevents memory accumulation
    in optimization loops.

    Args:
        phi: Scalar potential field (d, d)

    Returns:
        T: Gradient vector field (2, d, d) where:
            T[0] = ∂φ/∂y (y-component)
            T[1] = ∂φ/∂x (x-component)

    Performance:
        - JIT-compiled to prevent graph accumulation
        - Memory-efficient gradient computation
        - O(d²) complexity

    Usage in optimization loop:
        >>> T = compute_gradient_field_from_potential(phi)
        >>> T.block_until_ready()  # Ensure materialization
    """
    # Compute gradients using JAX's gradient function
    grad_y, grad_x = jnp.gradient(phi)

    # Stack into vector field (2, d, d)
    T = jnp.stack([grad_y, grad_x], axis=0)

    return T
