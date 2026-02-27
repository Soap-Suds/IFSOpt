import jax
import jax.numpy as jnp
from jax import jit, grad

# Enable float64
jax.config.update("jax_enable_x64", True)


def _smoothed_quantile(weights, grid):
    """
    Compute the quantile function Q(u) for u in [0,1] using a 
    piecewise-linear approximation of the CDF.

    Parameters
    ----------
    weights : float64 array, shape (d,)
        Weights of the discrete distribution (sum to 1).
    grid : float64 array, shape (d,)
        Grid points x_i in [0,1].

    Returns
    -------
    Q : float64 array, shape (d,)
        Quantile function sampled at u = i/(d-1)
    """
    d = weights.shape[0]
    u = jnp.linspace(0.0, 1.0, d)
    
    # 1. Compute the discrete CDF
    cdf = jnp.cumsum(weights)
    
    # 2. Augment for interpolation (Boundary conditions)
    # The CDF starts at 0 at the start of the grid and ends at 1.
    # The grid points for the CDF are the *centers* of the weights' bins, 
    # but for simplicity and stability, we define F(x_i) = cdf_i.
    
    # Grid of CDF values: 0, F_1, F_2, ..., F_{d-1} (=1)
    F_points = jnp.concatenate([jnp.array([0.0]), cdf])
    # Grid of x-values: x_0, x_1, ..., x_{d-1} 
    X_points = jnp.concatenate([jnp.array([grid[0]]), grid])

    # The quantile function Q(u) is the inverse of the piecewise linear CDF.
    # We want to find x such that F(x) = u.
    # This involves linear interpolation in reverse: interp(F_points, X_points, u)
    
    # JAX's numpy supports interpolation which is differentiable.
    # We use 'linear' for the piecewise-linear inverse.
    # 'u' is the value (y-axis of CDF) we are looking up.
    # 'F_points' is the x-axis of the interpolation table (CDF values).
    # 'X_points' is the y-axis of the interpolation table (Grid positions).
    Q = jnp.interp(u, F_points, X_points)
    
    return Q


@jit
def wasserstein2_and_grad(mu, nu):
    """
    Compute W2(μ,ν) and the gradient wrt μ using a smoothed CDF.
    
    Parameters
    ----------
    mu, nu : arrays of shape (d,2)
        First column: positions (ignored because we assume [0,1] grid)
        Second column: weights that sum to 1
    
    Returns
    -------
    W2 : float
        Wasserstein-2 distance
    grad_mu : array shape (d,)
        Gradient of W2 wrt mu[:,1]
    """

    w_mu = mu[:, 1]
    w_nu = nu[:, 1]

    # Grid
    d = mu.shape[0]
    x = jnp.linspace(0.0, 1.0, d)

    # Quantile function for nu (fixed in the gradient calculation)
    Q_nu = _smoothed_quantile(w_nu, x)

    # W2^2 and gradient wrt μ weights:
    def W2_sq_wrapped(w_mu_in):
        # Quantile function for mu (differentiable with respect to w_mu_in)
        Q_mu = _smoothed_quantile(w_mu_in, x)
        return jnp.mean((Q_mu - Q_nu) ** 2)

    # W2^2
    W2_sq = W2_sq_wrapped(w_mu)
    W2 = jnp.sqrt(W2_sq)

    # Gradient wrt mu weights
    grad_mu_sq = grad(W2_sq_wrapped)(w_mu)
    
    # Chain rule: d/dw W2 = (d/dw W2^2) * (1 / (2 * W2))
    # Handle the case where W2 is close to zero to avoid large gradients.
    # This is often done by adding a small epsilon to the denominator.
    epsilon = 1e-10 
    grad_mu = grad_mu_sq / (2.0 * W2 + epsilon)
    
    return W2, grad_mu