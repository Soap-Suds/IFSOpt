# IFS Optimizer

Complete optimization framework for Iterated Function Systems (IFS) using JAX.

## Overview

This package provides a full-featured optimizer for IFS that combines multiple mathematical components to optimize the parameters of iterated function systems to match target distributions.

## Components

### Core Modules

1. **fixed_measure**: Fixed measure computations for IFS
   - Efficient computation of IFS-generated distributions
   - JAX-optimized for performance

2. **parameter_update**: Parameter gradient computation and updates
   - Computes gradients with respect to IFS parameters
   - Handles parameter updates during optimization

3. **surrogate_gradients**: Surrogate gradient methods
   - Enables gradient-based optimization for discrete/non-differentiable operations
   - Critical for end-to-end differentiability

4. **ifs_opt**: Main orchestrator
   - Combines all components into a unified optimization loop
   - Handles the overall optimization workflow

## Usage

```python
from optimizer.ifs_opt import optimize_ifs

# Configure and run optimization
config = {
    'n_iterations': 1000,
    'learning_rate': 0.01,
    # ... other parameters
}

result = optimize_ifs(config)
```

## Installation

This package is part of the IFSOpt project. Install dependencies from the main repository:

```bash
cd IFSOpt
pip install -r requirements.txt
```
