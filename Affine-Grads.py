import jax
import jax.numpy as jnp
from jax import jit, vmap
from functools import partial

# -----------------------------------------------------------------------------
# 1. CONFIGURATION & PRECISION
# -----------------------------------------------------------------------------
# CRITICAL: Enable Float64 (Double Precision) immediately.
# Without this, JAX defaults to float32 on GPU, which will lead to 
# significant accumulation errors for large 'd' grids.
jax.config.update("jax_enable_x64", True)

# FIX: Use jax.devices() to check platform instead of deprecated xla_bridge
try:
    backend = jax.devices()[0].platform
    print(f"JAX Backend: {backend.upper()}")
except Exception:
    print("JAX Backend: CPU (Default fallback)")

print("Precision: Float64 enabled.")

# -----------------------------------------------------------------------------
# 2. NUMERICAL INTEGRATION KERNELS
# -----------------------------------------------------------------------------

@partial(jit, static_argnames=['d', 'method'])
def calculate_integration_weights(d: int, method: str = 'simpson'):
    """
    Generates integration weights for a grid of size d on [0, 1].
    
    Args:
        d: Number of grid points.
        method: 'simpson' (higher precision, O(h^4)) or 'trapezoid' (O(h^2)).
        
    Returns:
        weights: Array of shape (d,) containing integration weights.
    """
    # Grid step size assuming linear spacing on [0, 1]
    dx = 1.0 / (d - 1)
    
    if method == 'simpson':
        # Simpson's rule requires an odd number of points for the standard 1/3 rule.
        # If d is even, we handle the last interval with Trapezoidal rule (hybrid approach).
        
        # Base pattern for Simpson's 1/3: [1, 4, 2, 4, 2, ..., 4, 1] * (dx/3)
        weights = jnp.ones(d)
        
        # Set indices for pattern
        weights = weights.at[1:-1:2].set(4.0) # Odd indices (1, 3, 5...) -> 4
        weights = weights.at[2:-1:2].set(2.0) # Even indices (2, 4, 6...) -> 2
        
        scale = dx / 3.0
        
        # Boundary correction for Even 'd' (numerical nuance)
        # If d is even, the standard pattern doesn't terminate cleanly.
        # We treat the last interval separately using trapezoid rule.
        is_even = (d % 2 == 0)
        
        weights = jax.lax.cond(
            is_even,
            lambda w: w.at[-1].set(0.0)  # Reset last point for Simpson calc
                       .at[-2].set(1.0)  # End Simpson block early
                       * scale
                       # Add trapezoid term for the final interval [d-2, d-1]
                       + jnp.zeros(d).at[-2].add(0.5 * dx).at[-1].add(0.5 * dx),
            lambda w: w * scale,  # Standard case for odd d
            weights  # Operand passed to both branches
        )
        
        return weights

    else: # Default to Trapezoidal
        # Pattern: [0.5, 1, 1, ..., 1, 0.5] * dx
        weights = jnp.ones(d)
        weights = weights.at[0].set(0.5)
        weights = weights.at[-1].set(0.5)
        return weights * dx

# -----------------------------------------------------------------------------
# 3. CORE CALCULATION LOGIC
# -----------------------------------------------------------------------------

@partial(jit, static_argnames=['method'])
def compute_moments(grad_f, method='simpson'):
    r"""
    Computes the zeroth and first moments of the gradient potential.
    
    Args:
        grad_f: Shape (d, 2). The gradient potential values on the grid.
        method: Integration method ('simpson' or 'trapezoid').
        
    Returns:
        result: Dictionary containing:
            - 'moment_0': \int \nabla f(x) dx  (Shape: (2,))
            - 'moment_1': \int x \nabla f(x) dx (Shape: (2,))
            - 'raw_sum_0': Simple sum \sum \nabla f(x) (for reference)
            - 'raw_sum_1': Simple sum \sum x \nabla f(x) (for reference)
    """
    d, components = grad_f.shape
    
    # 1. Generate the Spatial Grid
    # We use linspace for maximum precision of endpoint placement.
    grid_x = jnp.linspace(0.0, 1.0, d)
    
    # 2. Get Integration Weights
    # This is where we inject "accurate interpolation" logic.
    weights = calculate_integration_weights(d, method) # Shape (d,)
    
    # 3. Compute Moments
    
    # Moment 0: Integral of Gradient
    # Math: \sum_i w_i * grad_f[i]
    # We use jnp.einsum for explicit contraction control (fast on GPU)
    moment_0 = jnp.einsum('i,ij->j', weights, grad_f)
    
    # Moment 1: Integral of x * Gradient
    # Math: \sum_i w_i * (x_i * grad_f[i])
    # Note on Instability: If grad_f is very large and x is small (near 0),
    # floating point absorption can occur, but float64 mitigates this.
    weighted_x_grad = jnp.einsum('i,i,ij->ij', weights, grid_x, grad_f)
    moment_1 = jnp.sum(weighted_x_grad, axis=0)
        
    return {
        "moment_0_integral": moment_0,
        "moment_1_integral": moment_1,
    }

# -----------------------------------------------------------------------------
# 4. INSTABILITY CHECKER
# -----------------------------------------------------------------------------

def check_stability(grad_f):
    """
    Heuristic check for potential numerical instability.
    """
    max_val = jnp.max(jnp.abs(grad_f))
    mean_val = jnp.abs(jnp.mean(grad_f))
    
    # If the max is huge but the mean is tiny, we have massive cancellation.
    # This suggests high-frequency oscillation where integration error dominates.
    ratio = max_val / (mean_val + 1e-9)
    
    if ratio > 1e6:
        print("WARNING: High Oscillation Detected.")
        print(f"Max magnitude: {max_val:.2e}, Mean magnitude: {mean_val:.2e}")
        print("Significant catastrophic cancellation may occur in summation.")
        print("Recommendation: Increase grid resolution 'd' significantly.")

# -----------------------------------------------------------------------------
# 5. EXECUTION BLOCK
# -----------------------------------------------------------------------------

def run_demo():
    # Grid size
    d = 10000 
    
    print(f"Initializing grid d={d}...")
    
    # Create a synthetic gradient potential \nabla f
    # Let's make it a vector field (d, 2)
    # Component 0: Smooth sine wave
    # Component 1: High frequency noise (stress test)
    grid = jnp.linspace(0, 1, d)
    
    # Use JAX keys for randomness if needed, but we'll stick to deterministic math functions
    comp_0 = jnp.sin(2 * jnp.pi * grid)
    comp_1 = jnp.cos(10 * jnp.pi * grid) * grid # Grows as x increases
    
    grad_f = jnp.stack([comp_0, comp_1], axis=1) # Shape (d, 2)
    
    print("Grid created. Compiling JIT kernels...")
    
    # Dry run to compile
    _ = compute_moments(grad_f)
    
    print("Running calculation...")
    results = compute_moments(grad_f, method='simpson')
    
    # Output
    print("-" * 40)
    print("Results (Integration Method: Simpson's Rule)")
    print("-" * 40)
    print(f"Moment 0 (Integral grad_f): \n{results['moment_0_integral']}")
    print(f"Moment 1 (Integral x * grad_f): \n{results['moment_1_integral']}")
    print("-" * 40)
    # Run Stability Check
    check_stability(grad_f)

if __name__ == "__main__":
    run_demo()