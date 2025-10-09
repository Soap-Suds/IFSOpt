# MMD (Maximum Mean Discrepancy)

A JAX-based package for computing Maximum Mean Discrepancy (MMD) distances and potentials using FFT-accelerated Gaussian kernels.

## Features

- **FFT-Accelerated Computation**: O(d² log d) complexity for kernel convolutions
- **Multiscale Kernels**: Support for multiple bandwidth scales
- **MMD Distance**: Efficient computation of MMD² distance between distributions
- **MMD Potential**: Gradient computation via φ potential for optimization

## Components

- `kernel.py`: Gaussian kernel FFT precomputation
- `distance.py`: MMD² distance computation via FFT
- `potential.py`: MMD potential φ computation for gradients

## Usage

```python
from mmd import compute_mmd_loss_and_potential

# Compute MMD loss and potential
loss, phi = compute_mmd_loss_and_potential(
    mu_F, target, kernel_ffts, bandwidths
)
```

## Installation

```bash
cd MMD
pip install -e .
```
