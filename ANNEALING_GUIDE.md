# Annealing Schedules for IFS Optimization

This guide explains the automatic annealing functionality added to the IFS optimizer in version 2.1.0.

## Overview

Annealing schedules automatically adjust learning rates and momentum during optimization to improve convergence. The system:

1. **Decays learning rates** from initial values to 1% of initial (for fine-grained convergence)
2. **Increases momentum** from initial value (default 0.0) to 0.95 (for stability)
3. **Requires no manual tuning** - just set initial values and the schedule does the rest

## Key Benefits

- **Improved convergence**: Test results show up to 20% improvement in final loss
- **Faster early progress**: Higher initial learning rates allow rapid exploration
- **Stable final convergence**: Decaying learning rates enable fine-grained optimization
- **Automatic scheduling**: No need to manually tune schedules

## Basic Usage

```python
from optimizer import IFSOptimizer
import jax.numpy as jnp

# Create target
target = jnp.array(...)  # (d, d)

# Initialize optimizer
optimizer = IFSOptimizer(target, n_transforms=3)

# Solve with automatic annealing (default: enabled)
result = optimizer.solve(
    num_steps=1000,
    lr_F=0.001,        # Initial learning rate for transformations
    lr_p=0.01,         # Initial learning rate for probabilities
    momentum=0.0,      # Initial momentum (will increase to 0.95)
    use_annealing=True,  # Enable annealing (default)
    annealing_schedule='cosine'  # Schedule type (default)
)
```

## Annealing Schedule Types

### 1. Cosine Annealing (Default, Recommended)

**Formula**: `v(t) = v_final + 0.5 * (v_initial - v_final) * (1 + cos(π * t / T))`

**Characteristics**:
- Smooth decay that starts fast and slows down
- Good balance between exploration and exploitation
- Best general-purpose choice

**When to use**: Most cases - this is the default for good reason!

```python
result = optimizer.solve(
    num_steps=1000,
    annealing_schedule='cosine'
)
```

### 2. Exponential Annealing

**Formula**: `v(t) = v_final + (v_initial - v_final) * decay_rate^t`

**Characteristics**:
- Aggressive initial decay
- Rapid early reduction in learning rate
- Quick stabilization

**When to use**: Problems that need rapid stabilization or have sensitive initializations

```python
result = optimizer.solve(
    num_steps=1000,
    annealing_schedule='exponential'
)
```

### 3. Linear Annealing

**Formula**: `v(t) = v_initial + (v_final - v_initial) * (t / T)`

**Characteristics**:
- Uniform, predictable decay
- Simple and interpretable
- Steady reduction throughout training

**When to use**: When you want predictable, uniform decay

```python
result = optimizer.solve(
    num_steps=1000,
    annealing_schedule='linear'
)
```

### 4. Warmup-Cosine Annealing

**Characteristics**:
- First 10% of steps: linear warmup from 0 to initial value
- Remaining 90%: cosine decay to final value
- Prevents early instability

**When to use**: Very sensitive problems or when using high initial learning rates

```python
result = optimizer.solve(
    num_steps=1000,
    annealing_schedule='warmup_cosine'
)
```

## Advanced Usage

### Disabling Annealing

To use constant learning rates and momentum:

```python
result = optimizer.solve(
    num_steps=1000,
    lr_F=0.0001,
    lr_p=0.01,
    momentum=0.9,
    use_annealing=False  # Disable annealing
)
```

### Using the AnnealingSchedule Class Directly

For custom applications or visualization:

```python
from optimizer import AnnealingSchedule

# Create schedule
schedule = AnnealingSchedule(
    num_steps=1000,
    lr_A_initial=0.001,
    lr_b_initial=0.001,
    lr_p_initial=0.01,
    momentum_initial=0.0,
    schedule_type='cosine'
)

# Get values at specific step
step = 500
lr_A = schedule.get_lr_A(step)
lr_b = schedule.get_lr_b(step)
lr_p = schedule.get_lr_p(step)
momentum = schedule.get_momentum(step)

# Or get all at once
values = schedule.get_all(step)
print(values)  # {'lr_A': ..., 'lr_b': ..., 'lr_p': ..., 'momentum': ...}
```

## Implementation Details

### Annealing Parameters

The following parameters are automatically annealed:

1. **`lr_A`**: Learning rate for the linear part (A matrix) of transformations
   - Decays from initial to `initial * 0.01`

2. **`lr_b`**: Learning rate for the translation part (b vector) of transformations
   - Decays from initial to `initial * 0.01`

3. **`lr_p`**: Learning rate for probability vector p
   - Decays from initial to `initial * 0.01`

4. **`momentum`**: Momentum coefficient for gradient updates
   - **Increases** from initial (typically 0.0) to 0.95
   - Note: Momentum increases while learning rates decrease!

### Default Final Values

- Learning rates: Decay to 1% of initial (factor of 0.01)
- Momentum: Increases to 0.95 (high momentum for stability)

These defaults are based on optimization best practices and typically work well.

### Momentum Update Equations

With momentum, parameter updates follow:

**For transformations F**:
```
v_F = momentum * v_F + lr * grad_F
F_new = F - v_F
```

**For probabilities p (mirror descent)**:
```
v_p = momentum * v_p + lr * grad_p
p_new = p * exp(-v_p)
p_new = p_new / sum(p_new)  # Normalize
```

## Performance Comparison

Test results on a circular target (128×128 grid, 4 transforms, 30 steps):

| Configuration | Final Loss | Improvement |
|--------------|------------|-------------|
| Without annealing (lr=0.0001, momentum=0.9) | 3.29e-01 | Baseline |
| With cosine annealing (lr=0.001→0.00001, momentum=0→0.95) | 2.62e-01 | **20.3%** |

## Recommended Settings

### For Most Problems (Default)
```python
result = optimizer.solve(
    num_steps=1000,
    lr_F=0.001,
    lr_p=0.01,
    momentum=0.0,
    use_annealing=True,
    annealing_schedule='cosine'
)
```

### For Quick Experiments (Short Runs)
```python
result = optimizer.solve(
    num_steps=100,
    lr_F=0.005,  # Higher initial LR for faster progress
    lr_p=0.05,
    momentum=0.0,
    use_annealing=True,
    annealing_schedule='cosine'
)
```

### For Very Long Runs (Fine-Grained Optimization)
```python
result = optimizer.solve(
    num_steps=5000,
    lr_F=0.0005,  # Lower initial LR for stability
    lr_p=0.01,
    momentum=0.0,
    use_annealing=True,
    annealing_schedule='warmup_cosine'  # Warmup for stability
)
```

### For Sensitive/Unstable Problems
```python
result = optimizer.solve(
    num_steps=1000,
    lr_F=0.0001,  # Very low initial LR
    lr_p=0.005,
    momentum=0.5,  # Start with some momentum
    use_annealing=True,
    annealing_schedule='warmup_cosine'
)
```

## Troubleshooting

### Loss is increasing instead of decreasing

1. Reduce initial learning rates:
   ```python
   lr_F=0.0001  # Instead of 0.001
   lr_p=0.005   # Instead of 0.01
   ```

2. Try warmup schedule:
   ```python
   annealing_schedule='warmup_cosine'
   ```

3. Start with higher momentum:
   ```python
   momentum=0.5  # Instead of 0.0
   ```

### Convergence is too slow

1. Increase initial learning rates:
   ```python
   lr_F=0.005   # Instead of 0.001
   lr_p=0.05    # Instead of 0.01
   ```

2. Use exponential schedule for faster early decay:
   ```python
   annealing_schedule='exponential'
   ```

### Loss plateaus early

1. Increase number of steps to allow full annealing:
   ```python
   num_steps=2000  # Instead of 500
   ```

2. Adjust final learning rates (advanced - requires modifying AnnealingSchedule class)

## Visualization

To visualize the annealing schedules:

```bash
python tests/test_annealing.py
```

This generates `results/trials/annealing_schedules.png` showing:
- Learning rate decay over time
- Momentum increase over time
- Effective step size
- Comparison of different schedule types

## Technical Notes

### JIT Compilation

The annealing logic is integrated into the JIT-compiled training step, so there is **no performance overhead**. The schedule selection happens inside the compiled function using conditional logic.

### State Management

Momentum velocities are tracked in the `TrainingState`:
- `v_F`: Momentum velocity for transformations (n, 3, 3)
- `v_p`: Momentum velocity for probabilities (n,)

These are initialized to zero and updated each step.

### Backward Compatibility

All existing code continues to work. Default behavior:
- `use_annealing=True` (enabled by default)
- `annealing_schedule='cosine'` (cosine schedule by default)
- Initial learning rates and momentum are user-specified

## Version History

- **v2.1.0**: Added automatic annealing schedules for learning rates and momentum
- **v2.0.0**: Original optimizer with constant learning rates

## References

- Cosine annealing: "SGDR: Stochastic Gradient Descent with Warm Restarts" (Loshchilov & Hutter, 2017)
- Momentum: "On the importance of initialization and momentum in deep learning" (Sutskever et al., 2013)
