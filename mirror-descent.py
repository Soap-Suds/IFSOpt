import jax
import jax.numpy as jnp
from jax import jit
from functools import partial

# -----------------------------------------------------------------------------
# 1. CONFIGURATION & PRECISION
# -----------------------------------------------------------------------------
jax.config.update("jax_enable_x64", True)

try:
    backend = jax.devices()[0].platform
    print(f"JAX Backend: {backend.upper()}")
except Exception:
    print("JAX Backend: CPU (Default fallback)")

print("Precision: Float64 enabled.")

# -----------------------------------------------------------------------------
# 2. EXPONENTIATED GRADIENT DESCENT (MIRROR DESCENT)
# -----------------------------------------------------------------------------

@jit
def egd_update(prob_vector, gradient, learning_rate):
    """
    Performs one step of Exponentiated Gradient Descent (Mirror Descent on simplex).

    This implements the multiplicative weight update:
        x_i^(t+1) = (x_i^(t) * exp(-η * g_i^(t))) / Z_t

    Where Z_t is the normalization constant to maintain the simplex constraint.

    Args:
        prob_vector: Current probability distribution (sums to 1), shape (d,).
        gradient: Gradient vector from Affine-Grads.py output, shape (d,).
        learning_rate: Step size η.

    Returns:
        Updated probability vector (normalized to sum to 1).
    """
    # Multiplicative update: x_i * exp(-η * g_i)
    unnormalized = prob_vector * jnp.exp(-learning_rate * gradient)

    # Normalization constant Z_t
    Z = jnp.sum(unnormalized)

    # Normalize to maintain probability simplex constraint
    return unnormalized / Z

# -----------------------------------------------------------------------------
# 3. MAIN FUNCTION: APPLY MIRROR DESCENT UPDATE
# -----------------------------------------------------------------------------

def apply_mirror_descent(prob_vector, gradient_vector, learning_rate):
    """
    Apply one step of Mirror Descent using gradient from Affine-Grads.py.

    Args:
        prob_vector: Current probability distribution, shape (d,). Must sum to 1.
        gradient_vector: Gradient values from Affine-Grads.py, shape (d,).
                        This should be the grad_f array or one component of it.
        learning_rate: Step size η for the update.

    Returns:
        updated_prob: New probability vector after EGD update, shape (d,).
    """
    # Validate input
    d = prob_vector.shape[0]
    assert gradient_vector.shape[0] == d, \
        f"Gradient length {gradient_vector.shape[0]} must match prob vector length {d}"

    prob_sum = jnp.sum(prob_vector)
    assert jnp.abs(prob_sum - 1.0) < 1e-6, \
        f"prob_vector must sum to 1, got {prob_sum}"

    # Apply EGD update
    updated_prob = egd_update(prob_vector, gradient_vector, learning_rate)

    return updated_prob

# -----------------------------------------------------------------------------
# 4. DEMONSTRATION
# -----------------------------------------------------------------------------

def run_demo():
    """
    Demonstrates how to use Mirror Descent with gradient input.
    This simulates receiving gradient output from Affine-Grads.py.
    """
    print("\n" + "=" * 60)
    print("MIRROR DESCENT (Exponentiated Gradient Descent)")
    print("Using Gradient Input from Affine-Grads.py")
    print("=" * 60)

    # Grid size (must match the 'd' used in Affine-Grads.py)
    d = 10000

    print(f"\nGrid size: {d}")
    print("-" * 60)

    # Initialize probability vector (uniform distribution)
    prob_vector = jnp.ones(d) / d
    print(f"Initial probability vector: uniform over {d} points")
    print(f"Initial sum check: {jnp.sum(prob_vector):.10f}")

    # Simulate gradient input from Affine-Grads.py
    # In practice, you would load this from the output of Affine-Grads.py
    # For demo: create a synthetic gradient field
    grid = jnp.linspace(0, 1, d)

    # Example gradient: pushes probability toward x=0.7
    gradient_vector = 2.0 * (grid - 0.7)  # Linear gradient

    print(f"\nGradient vector shape: {gradient_vector.shape}")
    print(f"Gradient range: [{jnp.min(gradient_vector):.4f}, {jnp.max(gradient_vector):.4f}]")

    # Apply single Mirror Descent update
    learning_rate = 0.1
    print(f"\nApplying EGD update with learning rate η = {learning_rate}")
    print("-" * 60)

    updated_prob = apply_mirror_descent(prob_vector, gradient_vector, learning_rate)

    # Show results
    print("\nResults after 1 step:")
    print("-" * 60)
    print(f"Updated prob sum: {jnp.sum(updated_prob):.10f} (should be 1.0)")

    # Find mode (highest probability region)
    mode_idx = jnp.argmax(updated_prob)
    mode_position = grid[mode_idx]
    max_prob = updated_prob[mode_idx]
    print(f"Mode location: x = {mode_position:.6f}")
    print(f"Mode probability: {max_prob:.6f}")

    # Expected value
    expected_value = jnp.dot(updated_prob, grid)
    print(f"Expected value: {expected_value:.6f}")

    # Show how probability shifted
    initial_expected = jnp.dot(prob_vector, grid)
    print(f"\nShift: {initial_expected:.6f} → {expected_value:.6f}")
    print(f"Direction: {'toward x=0' if expected_value < initial_expected else 'toward x=1'}")

    print("\n" + "=" * 60)
    print("USAGE NOTE:")
    print("=" * 60)
    print("To use with Affine-Grads.py output:")
    print("1. Run Affine-Grads.py to compute grad_f (shape (d, 2))")
    print("2. Extract one component: gradient_vector = grad_f[:, 0]")
    print("3. Call: apply_mirror_descent(prob_vector, gradient_vector, η)")
    print("=" * 60)

if __name__ == "__main__":
    run_demo()
