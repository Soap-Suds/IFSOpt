# pushforward_splat_jax_device.py
import jax
import jax.numpy as jnp
from functools import partial
from typing import Sequence, Callable, Optional, Tuple

# --- Ensure 64-bit floats ---
jax.config.update("jax_enable_x64", True)

# ----------------------------
# Kernels & basic utilities
# ----------------------------
def ensure_probabilities(p: jnp.ndarray, eps=1e-16) -> jnp.ndarray:
    p = jnp.asarray(p, dtype=jnp.float64)
    p = jnp.clip(p, 0.0, None)
    s = jnp.sum(p)
    s = jnp.maximum(s, eps)
    return p / s

def normalize_mu(mu: jnp.ndarray, eps=1e-16) -> Tuple[jnp.ndarray, jnp.ndarray]:
    mu = jnp.asarray(mu, dtype=jnp.float64)
    pos = mu[:, 0]
    mass = jnp.clip(mu[:, 1], 0.0, None)
    s = jnp.sum(mass)
    s = jnp.maximum(s, eps)
    mass = mass / s
    return pos, mass

def target_grid(d: int) -> jnp.ndarray:
    return jnp.linspace(0.0, 1.0, d, dtype=jnp.float64)

def kernel_linear(dist: jnp.ndarray) -> jnp.ndarray:
    ad = jnp.abs(dist)
    return jnp.where(ad < 1.0, 1.0 - ad, 0.0)

_kernel_map = {"linear": kernel_linear}

# ----------------------------
# Splatting of a single function (JIT compiled)
# ----------------------------
@partial(jax.jit, static_argnames=("d", "kernel_name", "clamp_to_unit"))
def pushforward_splat_single(y_vals: jnp.ndarray,
                             src_mass: jnp.ndarray,
                             d: int,
                             kernel_name: str = "linear",
                             clamp_to_unit: bool = True) -> jnp.ndarray:
    """
    Device JIT-ed splatting for one function's pushforward.
    y_vals: (d_src,)
    src_mass: (d_src,)
    returns: (d,) target mass
    """
    kernel = _kernel_map[kernel_name]
    target_mass = jnp.zeros((d,), dtype=jnp.float64)

    p_coords = y_vals * jnp.float64(d - 1)
    if clamp_to_unit:
        p_coords = jnp.clip(p_coords, 0.0, jnp.float64(d - 1))

    support_radius = 1  # linear kernel -> radius 1 pixel
    offsets = jnp.arange(-support_radius, support_radius + 1, dtype=jnp.int32)  # [-1,0,1]

    def body_single(idx, tm):
        p = p_coords[idx]
        m = src_mass[idx]
        base = jnp.floor(p).astype(jnp.int32)
        neigh = base + offsets  # shape (3,)
        neigh_clamped = jnp.clip(neigh, 0, d - 1)
        dist = neigh_clamped.astype(jnp.float64) - p
        w = kernel(dist)
        w_sum = jnp.sum(w)
        w_sum = jnp.where(w_sum <= 0.0, 1.0, w_sum)
        w = w / w_sum
        contrib = m * w
        tm = tm.at[neigh_clamped].add(contrib)
        return tm

    target_mass = jax.lax.fori_loop(0, y_vals.shape[0], body_single, target_mass)
    return target_mass

# ----------------------------
# Average pushforward (device loops to combine)
# ----------------------------
@partial(jax.jit, static_argnames=("d", "kernel_name", "clamp_to_unit"))
def _accumulate_push_stack(y_vals_stack: jnp.ndarray,
                           src_mass: jnp.ndarray,
                           d: int,
                           kernel_name: str,
                           clamp_to_unit: bool) -> jnp.ndarray:
    """
    y_vals_stack: (n, d_src) — already computed / vmap'd
    Accumulate pushforward for each function into a (n, d) array on-device using lax.fori_loop.
    Returns stacked pushes shape (n, d).
    """
    n = y_vals_stack.shape[0]
    # initialize (n, d) zero array
    stack = jnp.zeros((n, d), dtype=jnp.float64)

    def body_fn(i, st):
        y_vals = y_vals_stack[i]
        pushed = pushforward_splat_single(y_vals, src_mass, d, kernel_name, clamp_to_unit)
        st = st.at[i].set(pushed)
        return st

    stack = jax.lax.fori_loop(0, n, body_fn, stack)
    return stack

def average_pushforward(functions: Sequence[Callable] | Callable,
                        p: jnp.ndarray,
                        mu: jnp.ndarray,
                        d: int = 1024,
                        kernel_name: str = "linear",
                        clamp_to_unit: bool = True,
                        normalize_input_mu: bool = True,
                        params: Optional[jnp.ndarray] = None) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Compute sum_i p_i * (f_i)_# mu.

    Two modes:
    - If `functions` is a single callable f(x, params) and `params` provided (shape (n, ...)),
      then we vmap f over params to produce y_vals_stack (n, d_src) on-device.
    - Else if `functions` is a Python sequence of callables [f1, f2, ...], we compute
      y_vals_stack in Python by calling each f on x_pos (this is cheap compared to splatting),
      then use device-side accumulation for the heavy work.
    """
    p = ensure_probabilities(p)
    if normalize_input_mu:
        x_pos, x_mass = normalize_mu(mu)
    else:
        x_pos = jnp.asarray(mu[:, 0], dtype=jnp.float64)
        x_mass = jnp.asarray(mu[:, 1], dtype=jnp.float64)

    d_target = int(d)
    t_grid = target_grid(d_target)

    # produce y_vals_stack shape (n, d_src)
    if callable(functions) and params is not None:
        # functions is f(x, params) -> vmap over params
        # vmap returns shape (n, d_src)
        y_vmapped = jax.vmap(lambda prm: functions(x_pos, prm), in_axes=0, out_axes=0)
        y_vals_stack = y_vmapped(params)
        # ensure dtype
        y_vals_stack = jnp.asarray(y_vals_stack, dtype=jnp.float64)
    else:
        # assume functions is a sequence of callables; compute y_vals_stack in Python (cheap)
        y_list = [jnp.asarray(f(x_pos), dtype=jnp.float64) for f in functions]
        y_vals_stack = jnp.stack(y_list, axis=0)  # shape (n, d_src)

    # Now device-side accumulation to compute (n, d)
    push_stack = _accumulate_push_stack(y_vals_stack, x_mass, d_target, kernel_name, clamp_to_unit)  # (n, d)
    avg_push = jnp.tensordot(p, push_stack, axes=(0, 0))  # (d,)

    # final renormalize to sum = 1 (numerical)
    s = jnp.sum(avg_push)
    avg_push = avg_push / jnp.maximum(s, 1e-18)
    return t_grid, avg_push

# ----------------------------
# Device-side iterative fixed point using lax.while_loop
# ----------------------------
def iterate_pushforward_until_converged_device(functions: Sequence[Callable] | Callable,
                                               p: jnp.ndarray,
                                               mu: jnp.ndarray,
                                               d: int = 2048,
                                               kernel_name: str = "linear",
                                               clamp_to_unit: bool = True,
                                               normalize_input_mu: bool = True,
                                               tol: float = 10e-8,
                                               max_iters: int = 1000,
                                               params: Optional[jnp.ndarray] = None) -> Tuple[jnp.ndarray, jnp.ndarray, int, bool, jnp.ndarray]:
    """
    Device-side iteration. Returns:
      t_grid (d,), final_mass (d,), iters (int), converged (bool), diffs (iters-length array)
    Notes:
      - functions: either a single callable f(x, prm) with params provided, or a sequence of callables.
      - Use device-side while loop for efficient GPU iteration.
    """
    p = ensure_probabilities(p)
    if normalize_input_mu:
        x_pos, x_mass = normalize_mu(mu)
    else:
        x_pos = jnp.asarray(mu[:, 0], dtype=jnp.float64)
        x_mass = jnp.asarray(mu[:, 1], dtype=jnp.float64)

    d_target = int(d)
    t_grid = target_grid(d_target)

    # initial projection of mu to target grid to start iteration
    _, curr_mass = average_pushforward(functions, p, mu, d=d_target, kernel_name=kernel_name,
                                       clamp_to_unit=clamp_to_unit, normalize_input_mu=normalize_input_mu,
                                       params=params)

    # pre-allocate diffs array
    diffs = jnp.zeros((max_iters,), dtype=jnp.float64)

    # loop carry: (curr_mass, it, prev_diff, diffs_array)
    carry0 = (curr_mass, jnp.array(0, dtype=jnp.int32), jnp.array(jnp.inf, dtype=jnp.float64), diffs)

    def cond_fun(carry):
        _, it, prev_diff, _ = carry
        return jnp.logical_and(it < max_iters, prev_diff >= tol)

    def body_fun(carry):
        curr_mass, it, _, diffs_arr = carry
        # make mu_next from current discrete measure
        mu_next = jnp.stack([t_grid, curr_mass], axis=1)  # (d,2)
        # compute next mass (device)
        _, next_mass = average_pushforward(functions, p, mu_next, d=d_target, kernel_name=kernel_name,
                                           clamp_to_unit=clamp_to_unit, normalize_input_mu=False,
                                           params=params)
        l1_diff = jnp.sum(jnp.abs(next_mass - curr_mass))
        diffs_arr = diffs_arr.at[it].set(l1_diff)
        return (next_mass, it + 1, l1_diff, diffs_arr)

    final_mass, final_it, final_diff, final_diffs = jax.lax.while_loop(cond_fun, body_fun, carry0)

    converged = final_diff < tol
    # slice diffs to actual iterations
    final_diffs = final_diffs[:final_it]
    return t_grid, final_mass, int(final_it), bool(converged), final_diffs

# ----------------------------
# Cantor set example (replaces earlier test)
# ----------------------------
if __name__ == "__main__":
    # Cantor IFS:
    # f1(x) = x/3
    # f2(x) = x/3 + 2/3
    # weights p = [0.5, 0.5]
    d_src = 1024
    x = jnp.linspace(0.0, 1.0, d_src, dtype=jnp.float64)
    masses = jnp.ones((d_src,), dtype=jnp.float64) / d_src
    mu = jnp.stack([x, masses], axis=1)

    def f1(x): return x / 3.0
    def f2(x): return x / 3.0 + 2.0 / 3.0

    functions = [f1, f2]
    p = jnp.array([0.5, 0.5], dtype=jnp.float64)

    # iterate until convergence on 4096 target pixels
    d_target = 4096
    tol = 1e-7  # user asked 10e-8 (==1e-7); change if desired
    max_iters = 1000

    t, final_mass, iters, converged, diffs = iterate_pushforward_until_converged_device(
        functions, p, mu, d=d_target, kernel_name="linear", clamp_to_unit=True,
        normalize_input_mu=True, tol=tol, max_iters=max_iters, params=None
    )

    # Diagnostics (these prints are run on host after device execution)
    print("Cantor IFS iteration finished.")
    print(f"Converged: {converged}, iterations: {iters}")
    print(f"Final mass sum (should be 1): {float(jnp.sum(final_mass)):.12f}")
    if diffs.size > 0:
        print(f"Last L1 diff: {float(diffs[-1]):.3e}")
    # Optionally: inspect a few mass entries around leftmost and rightmost thirds
    left_slice = final_mass[:12]
    right_slice = final_mass[-12:]
    print("Left (first 12 bins):", left_slice)
    print("Right (last 12 bins):", right_slice)
