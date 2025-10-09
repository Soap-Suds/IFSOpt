"""
MMD Distance Computation
=========================

Computes the MMD² (squared Maximum Mean Discrepancy) distance between two
measures on a grid using FFT-accelerated convolutions.

Theory:
    MMD²(μ, ν) = E[k(X,X')] + E[k(Y,Y')] - 2E[k(X,Y)]
    where X~μ, Y~ν, and k is the kernel.

For grid measures with weights a, b:
    MMD² = Σᵢⱼ aᵢaⱼk(xᵢ,xⱼ) + Σᵢⱼ bᵢbⱼk(yᵢ,yⱼ) - 2Σᵢⱼ aᵢbⱼk(xᵢ,yⱼ)

Using convolution notation:
    MMD² = ⟨a, k⊛a⟩ + ⟨b, k⊛b⟩ - 2⟨a, k⊛b⟩
"""

import jax
import jax.numpy as jnp
from functools import partial
from typing import Tuple

from .potential import compute_mmd_potential


@partial(jax.jit, static_argnames=['num_kernels'])
def compute_mmd_distance(
    mu: jnp.ndarray,
    nu: jnp.ndarray,
    kernel_ffts: Tuple[jnp.ndarray, ...],
    num_kernels: int
) -> float:
    """
    Compute squared MMD distance between two measures.

    Uses FFT-based convolutions to efficiently compute:
        MMD²(μ, ν) = ⟨μ, K⊛μ⟩ + ⟨ν, K⊛ν⟩ - 2⟨μ, K⊛ν⟩

    Args:
        mu: Source measure (d, d) - normalized to sum to 1
        nu: Target measure (d, d) - normalized to sum to 1
        kernel_ffts: Tuple of precomputed kernel FFTs
        num_kernels: Number of kernels (static)

    Returns:
        mmd_squared: Scalar MMD² distance

    Performance:
        - Complexity: O(k · d² log d)
        - Memory: O(d²)
        - GPU-accelerated

    Notes:
        - Measures should be normalized (sum to 1)
        - Result is always non-negative (squared distance)
        - Uses multi-scale kernels for better discrimination
    """
    # Compute FFTs of measures
    mu_fft = jnp.fft.fft2(mu)
    nu_fft = jnp.fft.fft2(nu)

    # Accumulate terms across all kernel scales
    term1 = 0.0  # E[k(X, X')]
    term2 = 0.0  # E[k(Y, Y')]
    term3 = 0.0  # E[k(X, Y)]

    for i in range(num_kernels):
        kernel_fft_i = kernel_ffts[i]

        # Convolution: k ⊛ μ
        conv_mu_i = jnp.fft.ifft2(mu_fft * kernel_fft_i).real

        # Convolution: k ⊛ ν
        conv_nu_i = jnp.fft.ifft2(nu_fft * kernel_fft_i).real

        # Inner products (expectation values)
        term1 += jnp.sum(mu * conv_mu_i)
        term2 += jnp.sum(nu * conv_nu_i)
        term3 += jnp.sum(mu * conv_nu_i)

    # MMD² = E[k(X,X')] + E[k(Y,Y')] - 2E[k(X,Y)]
    mmd_squared = term1 + term2 - 2.0 * term3

    # Ensure non-negative (numerical stability)
    mmd_squared = jnp.maximum(mmd_squared, 0.0)

    return mmd_squared


@partial(jax.jit, static_argnames=['num_kernels'])
def compute_mmd_loss_and_potential(
    mu: jnp.ndarray,
    nu: jnp.ndarray,
    kernel_ffts: Tuple[jnp.ndarray, ...],
    num_kernels: int
) -> Tuple[float, jnp.ndarray]:
    """
    Compute both MMD² loss and potential φ in one call.

    This is the main function used in the training loop. It efficiently
    computes both the loss (for monitoring) and the potential (for gradients)
    by sharing FFT computations.

    Args:
        mu: Source measure (d, d) - IFS measure μ_F
        nu: Target measure (d, d) - target image
        kernel_ffts: Tuple of precomputed kernel FFTs
        num_kernels: Number of kernels (static)

    Returns:
        mmd_squared: Scalar loss value
        phi: Potential field (d, d) for gradient computation

    Usage in Training Loop:
        ```python
        # Precompute kernels once
        kernel_ffts = create_multiscale_kernel_ffts(d, bandwidths)

        # In training loop
        for step in range(num_steps):
            mu_F = compute_fixed_measure(F, p)
            loss, phi = compute_mmd_loss_and_potential(
                mu_F, target, kernel_ffts, len(bandwidths)
            )
            # Use phi for gradient computation...
        ```

    Performance:
        - Shares FFT computation between loss and potential
        - Slightly more efficient than calling separately
        - Still O(k · d² log d) complexity
    """
    # Compute FFTs once
    mu_fft = jnp.fft.fft2(mu)
    nu_fft = jnp.fft.fft2(nu)

    # Accumulate convolutions and inner products
    conv_mu_sum = jnp.zeros_like(mu, dtype=jnp.float32)
    conv_nu_sum = jnp.zeros_like(nu, dtype=jnp.float32)
    term1 = 0.0
    term2 = 0.0
    term3 = 0.0

    for i in range(num_kernels):
        kernel_fft_i = kernel_ffts[i]

        # Convolutions
        conv_mu_i = jnp.fft.ifft2(mu_fft * kernel_fft_i).real
        conv_nu_i = jnp.fft.ifft2(nu_fft * kernel_fft_i).real

        # Accumulate for potential
        conv_mu_sum = conv_mu_sum + conv_mu_i
        conv_nu_sum = conv_nu_sum + conv_nu_i

        # Accumulate for loss
        term1 += jnp.sum(mu * conv_mu_i)
        term2 += jnp.sum(nu * conv_nu_i)
        term3 += jnp.sum(mu * conv_nu_i)

    # Compute loss
    mmd_squared = jnp.maximum(term1 + term2 - 2.0 * term3, 0.0)

    # Compute potential
    phi = 2.0 * (conv_mu_sum - conv_nu_sum)

    return mmd_squared, phi
