r"""
Fixed JAX script: natural cubic spline + transfer-operator series

This file fixes the broadcasting / vmap bug and the modern jax.config usage.
Copy-paste this file over your Auxiliary-Potential.py

Notes:
 - Enables float64 via jax.config.update
 - Corrects vmap usage in second_derivatives_natural
 - Uses raw docstrings to avoid \s, \i SyntaxWarnings
"""

import jax
import jax.numpy as jnp
from jax import lax

# enable float64
jax.config.update("jax_enable_x64", True)

# ----------------------------------------
# Utilities for uniform-grid cubic spline
# ----------------------------------------

def _grid(d: int):
    """Uniform grid on [0,1] with d points."""
    return jnp.linspace(0.0, 1.0, d, dtype=jnp.float64)

@jax.jit
def second_derivatives_natural(y: jnp.ndarray) -> jnp.ndarray:
    r"""
    Compute natural cubic spline second derivatives for a uniform grid.

    y: (d, c) array (d grid points, c channels)
    returns m: (d, c) array of second derivatives
    """
    d = y.shape[0]
    h = 1.0 / (d - 1)

    # special-case small d
    if d <= 2:
        return jnp.zeros_like(y)

    y_prev = y[:-2]
    y_curr = y[1:-1]
    y_next = y[2:]
    r = 6.0 * (y_next - 2.0 * y_curr + y_prev) / (h * h)  # shape (n, c)

    n = d - 2
    a = jnp.ones(n - 1, dtype=jnp.float64)
    b = jnp.full(n, 4.0, dtype=jnp.float64)
    c_ = jnp.ones(n - 1, dtype=jnp.float64)

    if r.ndim == 1:
        r = r[:, None]

    def solve_tridiag(r_chan):
        # r_chan shape (n,)
        a_local = a
        b_local = b
        c_local = c_
        r_local = r_chan.copy()

        def fwd(i, vals):
            a_l, b_l, c_l, r_l = vals
            factor = a_l[i - 1] / b_l[i - 1]
            b_l = b_l.at[i].set(b_l[i] - factor * c_l[i - 1])
            r_l = r_l.at[i].set(r_l[i] - factor * r_l[i - 1])
            return (a_l, b_l, c_l, r_l)

        init = (a_local, b_local, c_local, r_local)
        a_fin, b_fin, c_fin, r_fin = lax.fori_loop(1, n, fwd, init)

        x = jnp.zeros_like(r_fin)
        x = x.at[-1].set(r_fin[-1] / b_fin[-1])

        def back_body(i, x_local):
            idx = n - 1 - i
            val = (r_fin[idx] - c_fin[idx] * x_local[idx + 1]) / b_fin[idx]
            x_local = x_local.at[idx].set(val)
            return x_local

        x = lax.fori_loop(0, n - 1, back_body, x)
        return x

    # Correct vmap usage: r has shape (n, c). Map over axis=1 to solve per-channel.
    m_inner = jax.vmap(solve_tridiag, in_axes=1, out_axes=1)(r)

    m0 = jnp.zeros((1, m_inner.shape[1]), dtype=jnp.float64)
    m_last = jnp.zeros((1, m_inner.shape[1]), dtype=jnp.float64)
    m_full = jnp.concatenate([m0, m_inner, m_last], axis=0)
    return m_full.squeeze()


@jax.jit
def spline_eval(y: jnp.ndarray, m: jnp.ndarray, xq: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluate natural cubic spline at query points xq in [0,1].

    y: (d, c)
    m: (d, c) second derivatives
    xq: (q,) query points

    returns: (q, c)
    """
    d = y.shape[0]
    h = 1.0 / (d - 1)

    s = xq * (d - 1)
    k = jnp.floor(s).astype(jnp.int32)
    k = jnp.clip(k, 0, d - 2)

    x_k = k * h
    x_k1 = x_k + h

    t = xq - x_k
    t1 = x_k1 - xq

    y_k = y[k]
    y_k1 = y[k + 1]
    m_k = m[k]
    m_k1 = m[k + 1]

    t_col = t[:, None]
    t1_col = t1[:, None]

    term1 = (t1_col**3) * m_k + (t_col**3) * m_k1
    term1 = term1 / (6.0 * h)

    term2_left = (y_k - (m_k * (h**2) / 6.0)) * t1_col
    term2_right = (y_k1 - (m_k1 * (h**2) / 6.0)) * t_col
    term2 = (term2_left + term2_right) / h

    S = term1 + term2
    return S

# ----------------------------------------
# Transfer operator and series
# ----------------------------------------

@jax.jit
def apply_affine_maps(x: jnp.ndarray, f_params: jnp.ndarray) -> jnp.ndarray:
    s = f_params[:, 0][:, None]
    t = f_params[:, 1][:, None]
    return s * x[None, :] + t


def T_star_from_spline(phi: jnp.ndarray, f_params: jnp.ndarray, p: jnp.ndarray):
    d = phi.shape[0]
    x = _grid(d)

    @jax.jit
    def T(phi_current: jnp.ndarray):
        m_cur = second_derivatives_natural(phi_current)
        X_maps = apply_affine_maps(x, f_params)  # (n, d)

        def eval_map(row):
            return spline_eval(phi_current, m_cur, row)

        mapped_vals = jax.vmap(eval_map, in_axes=0, out_axes=0)(X_maps)
        weighted = (p[:, None, None] * mapped_vals).sum(axis=0)
        return weighted

    return T


def compute_series(phi: jnp.ndarray, f_params: jnp.ndarray, p: jnp.ndarray, *, tol=1e-7, max_iter=10000):
    phi = phi.astype(jnp.float64)
    p = p.astype(jnp.float64)
    f_params = f_params.astype(jnp.float64)

    T = T_star_from_spline(phi, f_params, p)

    psi0 = jnp.array(phi)
    current = jnp.array(phi)
    iter0 = jnp.array(0)

    def cond_fn(carry):
        psi_c, cur_c, i_c = carry
        max_abs = jnp.max(jnp.abs(cur_c))
        return jnp.logical_and(i_c < max_iter, max_abs > tol)

    def body_fn(carry):
        psi_c, cur_c, i_c = carry
        next_term = T(cur_c)
        psi_new = psi_c + next_term
        return (psi_new, next_term, i_c + 1)

    psi_final, last_term, iterations = lax.while_loop(cond_fn, body_fn, (psi0, current, iter0))

    info = {
        'iterations': int(iterations),
        'last_term_max_abs': float(jnp.max(jnp.abs(last_term))),
    }
    return psi_final, info


if __name__ == '__main__':
    import numpy as onp

    d = 256
    x = onp.linspace(0, 1, d)
    phi_ex = onp.stack([onp.sin(2 * onp.pi * x), onp.cos(2 * onp.pi * x)], axis=1)

    f_params_ex = onp.array([[0.5, 0.0], [0.5, 0.5]])
    p_ex = onp.array([0.5, 0.5])

    psi, info = compute_series(jnp.array(phi_ex), jnp.array(f_params_ex), jnp.array(p_ex), tol=1e-8, max_iter=200)
    print('done', info)
