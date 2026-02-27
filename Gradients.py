# jax_gpu_gradients.py
import jax
import jax.numpy as jnp
from jax import vmap, jit
from typing import Callable, Optional, Sequence, Union

# Enable 64-bit floats in JAX
jax.config.update("jax_enable_x64", True)

# -------------------------
# Utilities: grid and helpers
# -------------------------
def make_grid(d: int):
    """Return grid x_j in [0,1] of length d (float64)."""
    return jnp.linspace(0.0, 1.0, num=d, dtype=jnp.float64)

# -------------------------
# Finite-difference derivative (∇ψ on grid)
# 4th-order central differences in interior, 1st-order near boundaries.
# Works per-channel: psi: (d, C) -> psi_grad: (d, C)
# -------------------------
def gradient_1d_on_grid(psi: jnp.ndarray, x: Optional[jnp.ndarray] = None) -> jnp.ndarray:
    """
    Compute derivative d/dx of psi on grid nodes.
    psi: (d, C)
    returns psi_grad: (d, C)
    Uses 4th-order central differences where possible, fallback to lower-order at edges.
    """
    d = psi.shape[0]
    C = psi.shape[1]
    if x is None:
        x = make_grid(d)
    h = x[1:] - x[:-1]  # non-uniform support (we assume uniform, but support generic)
    # For now assume uniform grid spacing:
    uniform_h = jnp.mean(h)
    # pad for simple handling
    # We'll compute using coefficients for uniform spacing
    # 4th-order central: f'(x) ≈ ( -f_{i+2} + 8 f_{i+1} - 8 f_{i-1} + f_{i-2} ) / (12 h)
    psi_grad = jnp.zeros_like(psi)

    # interior (i=2..d-3)
    def interior_grad(i, _):
        val = (-psi[i+2] + 8.0*psi[i+1] - 8.0*psi[i-1] + psi[i-2]) / (12.0*uniform_h)
        return val

    # Use vmap-like loop (jax-friendly)
    idxs = jnp.arange(d)
    def body(i):
        # boundaries:
        # i == 0: forward difference (1st order)
        # i == 1: central 2nd-order using points 0,1,2
        # i in [2, d-3]: 4th-order central
        # i == d-2: central 2nd-order
        # i == d-1: backward 1st order
        def case_0():
            return (psi[1] - psi[0]) / uniform_h
        def case_1():
            return (psi[2] - psi[0]) / (2.0*uniform_h)
        def case_interior():
            return interior_grad(i, None)
        def case_d2():
            return (psi[-1] - psi[-3]) / (2.0*uniform_h)
        def case_d1():
            return (psi[-1] - psi[-2]) / uniform_h

        return jax.lax.switch(jnp.select([i==0, i==1, (i>=2)&(i<=d-3), i==d-2, i==d-1],
                                         [0,1,2,3,4], default=2),
                              [case_0, case_1, case_interior, case_d2, case_d1],)

    psi_grad = jax.vmap(body)(idxs)
    # psi_grad shape (d, C)
    return psi_grad

# -------------------------
# Interpolators
# - linear_interp_components: uses jnp.interp (fast, differentiable)
# - cubic_hermite_interp_components: Hermite cubic with finite-difference slopes
# Both take: grid x (d,), values y (d, C), query points q (m,) and return (m, C)
# -------------------------
def linear_interp_components(x: jnp.ndarray, y: jnp.ndarray, q: jnp.ndarray) -> jnp.ndarray:
    """
    Linear interpolation per component using jnp.interp.
    x: (d,)
    y: (d, C)
    q: (m,)
    returns: (m, C)
    """
    # jnp.interp only handles 1D y, so vmap over components
    C = y.shape[1]
    def interp_one_comp(c):
        return jnp.interp(q, x, y[:, c])
    return jax.vmap(interp_one_comp, in_axes=0, out_axes=1)(jnp.arange(C))

def cubic_hermite_interp_components(x: jnp.ndarray, y: jnp.ndarray, q: jnp.ndarray) -> jnp.ndarray:
    """
    Cubic Hermite interpolation (per-component) with slopes estimated by central differences.
    x: (d,)
    y: (d, C)
    q: (m,)
    returns: (m, C)
    """
    d, C = y.shape
    # compute slopes s_k at each grid node using central differences (vector per component)
    # interior central differences:
    # s_k = (y_{k+1} - y_{k-1}) / (x_{k+1} - x_{k-1})
    # endpoints: forward/backward first order
    x = x.astype(jnp.float64)
    dx_plus = jnp.concatenate([x[1:] - x[:-1], jnp.array([x[-1]-x[-2]])])
    dx_minus = jnp.concatenate([jnp.array([x[1]-x[0]]), x[1:] - x[:-1]])
    # compute central slopes
    def slope_k(k):
        def body_center():
            return (y[k+1] - y[k-1]) / (x[k+1] - x[k-1])
        def body_left():
            return (y[1] - y[0]) / (x[1] - x[0])
        def body_right():
            return (y[-1] - y[-2]) / (x[-1] - x[-2])
        return jax.lax.switch(jnp.select([k==0, k==d-1], [0,1], default=2),
                              [body_left, body_right, body_center])
    idxs = jnp.arange(d)
    s = jax.vmap(slope_k)(idxs)  # (d, C)

    # For each query q_j, find interval index k s.t. x_k <= q_j < x_{k+1}
    # clamp q to [x0, x_{-1}] (we warn in docs; clamping for safety)
    q_clamped = jnp.clip(q, x[0], x[-1])
    # searchsorted gives indices in [0,d]; we subtract 1 to get left index; clamp to [0,d-2]
    k = jnp.clip(jnp.searchsorted(x, q_clamped) - 1, 0, d-2)

    # compute Hermite interpolation per-query
    def interp_single(qj, kj):
        xk = x[kj]
        xk1 = x[kj+1]
        yk = y[kj]      # (C,)
        yk1 = y[kj+1]   # (C,)
        sk = s[kj]      # (C,)
        sk1 = s[kj+1]   # (C,)
        h = xk1 - xk
        # normalized u
        u = (qj - xk) / h
        u2 = u*u
        u3 = u2*u
        h00 = 2*u3 - 3*u2 + 1
        h10 = u3 - 2*u2 + u
        h01 = -2*u3 + 3*u2
        h11 = u3 - u2
        return h00*yk + h10*(h*sk) + h01*yk1 + h11*(h*sk1)  # (C,)

    # vectorize over queries
    interp_vmapped = jax.vmap(interp_single, in_axes=(0,0))
    return interp_vmapped(q_clamped, k)  # (m, C)


# -------------------------
# Main function: compute gradients
# -------------------------
@jax.jit(static_argnames=("interp_method",))
def compute_gradients(
    psi: jnp.ndarray,
    mu: jnp.ndarray,
    p: jnp.ndarray,
    f_vals=None,
    f_funcs=None,
    grid=None,
    interp_method="cubic",
    ):
    """
    Compute:
      grad_f[i, j, c] = p[i] * ( mu[j,c] * (d/dx psi_c evaluated at f_i(x_j)) )
      grad_p[i, c]     = sum_j ( mu[j,c] * (d/dx psi_c evaluated at f_i(x_j)) )

    Returns dict with:
      - grad_f: (n, d, C)
      - grad_p: (n, C)
      - psi_grad_grid: (d, C)  # derivative on original grid
      - f_evaluated: (n, d)    # the sampled f_i(x_j)
    Notes:
      - For full JIT and GPU, prefer passing f_vals array instead of python callables.
    """
    d = psi.shape[0]
    C = psi.shape[1]
    n = p.shape[0]

    if grid is None:
        x = make_grid(d)
    else:
        x = grid

    # Evaluate f_i on grid if necessary
    if f_vals is None:
        if f_funcs is None:
            raise ValueError("Either f_vals (n,d) or f_funcs (list of callables) must be provided.")
        # sample each function on the grid; stack -> (n, d)
        # For JIT, these callables must be jax-jittable. This branch is slower; prefer precomputing f_vals.
        f_vals = jnp.stack([fj(x) for fj in f_funcs], axis=0)

    # Ensure shapes and dtypes
    f_vals = f_vals.astype(jnp.float64)
    p = p.astype(jnp.float64)
    psi = psi.astype(jnp.float64)
    mu = mu.astype(jnp.float64)

    # 1) compute gradient of psi on grid
    psi_grad_grid = gradient_1d_on_grid(psi, x)  # (d, C)

    # 2) for each i, we need psi_grad evaluated at points f_i(x_j)
    # We'll do interpolation along x from psi_grad_grid.
    # For a given i, queries q = f_vals[i, :] (length d), return (d, C)
    if interp_method == "linear":
        interp_fn = linear_interp_components
    elif interp_method == "cubic":
        interp_fn = cubic_hermite_interp_components
    else:
        raise ValueError("interp_method must be 'linear' or 'cubic'")

    def per_i(f_i):
        # f_i: (d,)
        # returns product mu * (psi_grad ◦ f_i): (d, C)
        # interp_fn expects q shape (m,)
        grad_at_fi = interp_fn(x, psi_grad_grid, f_i)   # (d, C)
        return mu * grad_at_fi                          # (d, C)

    # vectorize over i
    per_i_vmapped = vmap(per_i, in_axes=0, out_axes=0)
    MuGrad = per_i_vmapped(f_vals)  # (n, d, C)

    # grad_f = p_i * MuGrad (multiplying p along axis 0)
    grad_f = (p[:, None, None]) * MuGrad  # (n, d, C)

    # grad_p = sum_x mu(x) ⊙ ∇ψ◦f_i(x) -> sum over j (axis 1)
    grad_p = jnp.sum(MuGrad, axis=1)      # (n, C)

    return dict(
        grad_f=grad_f,
        grad_p=grad_p,
        psi_grad_grid=psi_grad_grid,
        f_evaluated=f_vals,
    )

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    # Example sizes
    d = 1024
    C = 2
    n = 5

    key = jax.random.PRNGKey(0)
    # toy psi and mu (smooth-ish)
    xs = make_grid(d)
    # psi: (d, C) -> for example two sinusoidal channels
    psi = jnp.stack([jnp.sin(2*jnp.pi*xs), jnp.cos(4*jnp.pi*xs)], axis=1)
    mu = jnp.stack([0.5 + 0.5*jnp.cos(2*jnp.pi*xs), 0.2 + 0.8*jnp.sin(2*jnp.pi*xs)], axis=1)

    # contraction affine maps f_i(x) = a_i * x + b_i with 0 <= a_i <= 1
    a = jnp.linspace(0.2, 0.8, n)
    b = jnp.linspace(0.0, 0.1, n)
    f_vals = jnp.stack([a_i*xs + b_i for a_i,b_i in zip(a,b)], axis=0)  # (n, d)

    p = jnp.asarray(jnp.ones(n) / n, dtype=jnp.float64)

    out = compute_gradients(psi, mu, p, f_vals=f_vals, interp_method="cubic")
    print("grad_f.shape:", out["grad_f"].shape)   # (n, d, C)
    print("grad_p.shape:", out["grad_p"].shape)   # (n, C)
