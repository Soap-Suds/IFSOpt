# IFS Collage - Sinkhorn Package

This directory contains a JAX-based implementation of Sinkhorn optimal transport algorithms and a Fixed Measure solver for Iterated Function Systems.

## ✅ Verification Status

All components have been tested and verified working with GPU acceleration.

## Quick Start

### Activate the virtual environment

```bash
source .venv/bin/activate
```

### Run the quick test

```bash
python quick_test.py
```

This will verify that:
- All imports work correctly
- JAX can access the GPU
- Sinkhorn solver works
- Fixed Measure solver works

### Run the full example

```bash
python Sinkhorn/examples/compute_distance.py
```

This demonstrates computing Sinkhorn distance between two 1024×1024 images with:
- Standard Sinkhorn solver
- Warm-start capability
- Multiscale (coarse-to-fine) solver

## Package Contents

### 1. Sinkhorn Package (`Sinkhorn/src/ifst/`)

Optimal transport solver with the following features:

- **Grid geometry** for efficient computation on structured grids
- **Log-sum-exp mode** for numerical stability
- **Multiscale solver** (coarse-to-fine approach)
- **Warm-start** initialization
- **GPU acceleration** via JAX

**Key modules:**
- `sinkhorn.py` - Main solver
- `geometry.py` - Geometry definitions (Grid, base Geometry)
- `problem.py` - LinearProblem definition
- `costs.py` - Cost functions
- `math_utils.py` - Custom math utilities
- `fixed_point_loop.py` - Iteration loop
- `initializers.py` - Initialization strategies
- `epsilon_scheduler.py` - Regularization parameter scheduling

### 2. Fixed Measure Solver (`Fixed-Measure.py`)

High-performance solver for computing fixed measures of Iterated Function Systems.

**Features:**
- Forward splatting (no inverse transformations needed)
- Optimized for optimization loops (minimal recompilation)
- JIT compilation with static parameters
- Bilinear interpolation for pushforward computation

## Usage Examples

### Sinkhorn Optimal Transport

```python
import sys
sys.path.insert(0, 'Sinkhorn/src')

import jax.numpy as jnp
from ifst import Grid, LinearProblem, Sinkhorn

# Create grid geometry
size = 64
geom = Grid(grid_size=(size, size), epsilon=0.01)

# Create two probability distributions
a = jnp.ones(size * size) / (size * size)
b = jnp.ones(size * size) / (size * size)

# Define OT problem
problem = LinearProblem(geom=geom, a=a, b=b)

# Solve
solver = Sinkhorn(threshold=1e-3, max_iterations=1000)
output = solver(problem)

print(f"OT cost: {output.reg_ot_cost}")
print(f"Converged: {output.converged}")
```

### Fixed Measure for IFS

```python
import jax.numpy as jnp
import importlib.util

# Load the module
spec = importlib.util.spec_from_file_location(
    "fixed_measure", "Fixed-Measure.py"
)
fixed_measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed_measure)

FixedMeasureSolver = fixed_measure.FixedMeasureSolver

# Initialize solver
solver = FixedMeasureSolver(d=64, eps=1e-4)

# Define IFS (2 transformations)
F1 = jnp.array([
    [0.5, 0.0, 0.0],
    [0.0, 0.5, 0.0],
    [0.0, 0.0, 1.0]
])

F2 = jnp.array([
    [0.5, 0.0, 0.5],
    [0.0, 0.5, 0.5],
    [0.0, 0.0, 1.0]
])

F = [F1, F2]
p = jnp.array([0.5, 0.5])

# Warm up (optional but recommended)
solver.warmup(n_transforms=2)

# Compute fixed measure
mu = solver.solve(F, p)
print(f"Fixed measure shape: {mu.shape}")
print(f"Sum (should be ≈1): {mu.sum():.6f}")
```

## Environment

- **Python:** 3.12.3
- **JAX:** 0.9.0.1 with CUDA 12 support
- **GPU:** NVIDIA GeForce RTX 2070 (CUDA 13.0)
- **Backend:** GPU (automatically detected)

## Test Files

- `quick_test.py` - Quick verification that everything works
- `test_fixed_measure.py` - Detailed test of Fixed Measure solver
- `Sinkhorn/examples/compute_distance.py` - Full Sinkhorn example
- `PACKAGE_VERIFICATION.md` - Detailed verification report

## Notes

### Precision Configuration (Float64 vs Float32 vs Float16)

You can easily configure the precision for the Fixed Measure solver by editing the `PRECISION` setting at the top of `Fixed-Measure.py`:

```python
# At the top of Fixed-Measure.py
PRECISION = 'float32'  # Options: 'float64', 'float32', 'float16'
```

**Precision Options:**
- **`float64`** - Highest precision, slowest, requires more memory
- **`float32`** - Best balance of speed and accuracy (recommended, default)
- **`float16`** - Lowest precision, may be faster on GPUs with tensor cores

The solver automatically configures JAX to match your chosen precision, eliminating warnings.

**Test different precisions:**
```bash
python test_precisions.py
```

**Performance on RTX 2070:**
- float64: ~0.020s (highest precision)
- float32: ~0.020s (recommended, same speed with good precision)
- float16: ~0.085s (slower on this GPU, newer GPUs may benefit)

### Performance Tips

1. **Warm-up:** Use `solver.warmup()` before optimization loops to trigger JIT compilation
2. **Grid size:** Use powers of 2 for best GPU performance (64, 128, 256, 512, 1024, etc.)
3. **Multiscale:** May be faster or slower depending on problem size and geometry

## Documentation

See `PACKAGE_VERIFICATION.md` for detailed test results and verification information.

## License

Based on OTT-JAX, licensed under Apache License 2.0.
