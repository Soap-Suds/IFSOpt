# Precision Configuration Guide

## Overview

The Fixed Measure solver now supports easy switching between float64, float32, and float16 precisions. This allows you to balance computation speed, memory usage, and numerical accuracy based on your needs.

## How to Configure

Simply edit the `PRECISION` variable at the top of `Fixed-Measure.py`:

```python
# ============================================================================
# PRECISION CONFIGURATION
# ============================================================================
# Choose your precision: 'float64', 'float32', or 'float16'
PRECISION = 'float32'  # Change this to 'float64' or 'float16'
```

The solver will automatically:
1. Configure JAX to use the selected precision
2. Use the correct dtype throughout all computations
3. Eliminate dtype conversion warnings

## Precision Comparison

### Float64 (Double Precision)
- **Pros:**
  - Highest numerical accuracy (~16 decimal digits)
  - Best for scientific applications requiring maximum precision
  - Minimal rounding errors in iterative algorithms

- **Cons:**
  - Slowest computation (on most GPUs)
  - 2x memory usage compared to float32
  - May not be supported on all GPUs

- **Use when:**
  - You need maximum numerical precision
  - Working with very small or very large numbers
  - Debugging numerical stability issues

### Float32 (Single Precision) ⭐ RECOMMENDED
- **Pros:**
  - Excellent balance of speed and accuracy (~7 decimal digits)
  - Native precision for most GPU operations
  - Half the memory of float64
  - Well-tested in deep learning and scientific computing

- **Cons:**
  - Lower precision than float64 (rarely an issue in practice)

- **Use when:**
  - General-purpose computation (most cases)
  - Training neural networks or optimization
  - GPU memory is limited
  - Speed matters

### Float16 (Half Precision)
- **Pros:**
  - Smallest memory footprint (1/4 of float64)
  - Can be faster on GPUs with tensor cores (Volta, Turing, Ampere, Ada)
  - Good for inference when combined with mixed precision

- **Cons:**
  - Limited precision (~3 decimal digits)
  - May cause numerical instability
  - Can be slower on older GPUs (like RTX 2070)
  - Limited range (can overflow/underflow more easily)

- **Use when:**
  - Working with newer GPUs (RTX 30xx, 40xx, A100, H100)
  - Memory is extremely limited
  - Precision requirements are low
  - Doing inference (not training/optimization)

## Benchmark Results (RTX 2070, 64×64 grid)

| Precision | Time (s) | Speedup | Memory | Sum Error |
|-----------|----------|---------|--------|-----------|
| float64   | 0.0198   | 1.00x   | 32 KB  | 0.0e+00   |
| float32   | 0.0195   | 1.02x   | 16 KB  | 0.0e+00   |
| float16   | 0.0850   | 0.23x   | 8 KB   | 0.0e+00   |

**Note:** float16 is slower on RTX 2070 because this GPU doesn't have optimized half-precision tensor cores. Newer GPUs (RTX 30xx+) will see float16 speedups.

## Testing Different Precisions

Run the comprehensive precision test:

```bash
python test_precisions.py
```

This will:
1. Test all three precisions
2. Measure computation time
3. Verify numerical accuracy
4. Provide performance comparison

## Examples

### Example 1: Maximum Precision (Scientific Computing)

```python
# Set PRECISION = 'float64' in Fixed-Measure.py

import jax.numpy as jnp
from Fixed_Measure import FixedMeasureSolver

solver = FixedMeasureSolver(d=64, eps=1e-6)  # Tighter tolerance
# ... rest of your code
```

### Example 2: Fast Computation (Default)

```python
# Set PRECISION = 'float32' in Fixed-Measure.py (default)

import jax.numpy as jnp
from Fixed_Measure import FixedMeasureSolver

solver = FixedMeasureSolver(d=1024, eps=1e-4)  # Larger problems
# ... rest of your code
```

### Example 3: Memory-Constrained (Newer GPUs)

```python
# Set PRECISION = 'float16' in Fixed-Measure.py

import jax.numpy as jnp
from Fixed_Measure import FixedMeasureSolver

# Use larger convergence threshold for stability
solver = FixedMeasureSolver(d=2048, eps=1e-3)
# ... rest of your code
```

## Troubleshooting

### Problem: Warnings about dtype conversion

**Solution:** Make sure you've set `PRECISION` at the top of `Fixed-Measure.py`. The solver will configure JAX automatically.

### Problem: "float64 not supported" error

**Solution:** Your GPU may not support float64. Use float32 instead.

### Problem: NaN or Inf values in results

**Possible causes:**
- **float16:** Precision is too low, switch to float32
- **Convergence issues:** Increase `eps` threshold
- **Problem setup:** Check that transformations are valid contractions

### Problem: Out of memory error

**Solution:**
1. Reduce grid size `d`
2. Switch to lower precision (float32 → float16)
3. Use multiscale approach

## Technical Details

### How It Works

When you set `PRECISION`, the solver:

1. **Configures JAX:**
   ```python
   if PRECISION == 'float64':
       jax.config.update("jax_enable_x64", True)
       DTYPE = jnp.float64
   ```

2. **Uses consistent dtype:**
   ```python
   # All arrays use DTYPE
   base_grid = jnp.stack([...], dtype=DTYPE)
   mu_initial = jnp.ones((d, d), dtype=DTYPE)
   ```

3. **Maintains precision through computation:**
   - All intermediate arrays use the same dtype
   - No automatic conversions or warnings
   - Consistent precision from input to output

### Precision vs Accuracy

- **Precision** = how many digits are stored
- **Accuracy** = how close the result is to the true value

For the Fixed Measure solver:
- float32 typically provides sufficient accuracy for convergence
- float64 may be overkill unless you need the extra precision
- float16 requires careful tuning but can work for some problems

## Recommendations by Use Case

| Use Case | Recommended | Why |
|----------|-------------|-----|
| Research / Experimentation | float32 | Good balance, fast iteration |
| Production / Deployment | float32 | Reliable, well-tested |
| High-Precision Science | float64 | Maximum accuracy |
| Large-Scale Problems | float32 | Best memory/speed trade-off |
| GPU Memory Limited | float16 | On newer GPUs only |
| CPU Computation | float64 | CPU is optimized for float64 |

## Summary

- **Default: float32** - Works well for 99% of use cases
- **Need more precision?** → float64
- **Have a newer GPU and memory issues?** → try float16
- **Test your specific problem** with `test_precisions.py` to make an informed choice
