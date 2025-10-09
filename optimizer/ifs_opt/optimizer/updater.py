"""
Parameter Update Module
=======================

This module provides a clean interface to the parameter updater for
gradient descent (F) and mirror descent (p) updates.
"""

import jax.numpy as jnp
from typing import Tuple
from parameter_update import ParameterUpdater


def update_parameters(
    updater: ParameterUpdater,
    F: jnp.ndarray,
    p: jnp.ndarray,
    Fgrads: jnp.ndarray,
    pgrad: jnp.ndarray,
    lr_A: float,
    lr_b: float,
    lr_p: float,
    min_prob: float
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Update IFS parameters using computed gradients.

    This function applies:
    - Gradient descent for F (transformation matrices)
    - Mirror descent for p (probability vector)

    Args:
        updater: ParameterUpdater instance
        F: Current transformations (n, 3, 3)
        p: Current probabilities (n,)
        Fgrads: F gradients (n, 2, d, d)
        pgrad: p gradients (n,)
        lr_A: Learning rate for linear part of F
        lr_b: Learning rate for translation part of F
        lr_p: Learning rate for p
        min_prob: Minimum probability threshold

    Returns:
        F_new: Updated transformations (n, 3, 3)
        p_new: Updated probabilities (n,)

    Mathematical Details:
        F update (gradient descent):
            F_{k+1} = F_k - η_F * grad_F

        p update (mirror descent):
            p_{k+1} = normalize(p_k * exp(η_p * grad_p))

        Mirror descent maintains the probability simplex constraint
        (p ≥ 0, sum(p) = 1) automatically.
    """
    # Update F (gradient descent, so negate gradients for minimization)
    F_new = updater.update_F(
        F=F,
        Fgrads=-Fgrads,  # Negative for descent
        eta_A=lr_A,
        eta_b=lr_b,
        verbose=False
    )

    # Update p (mirror descent, negate gradients for minimization)
    p_new = updater.update_p(
        p=p,
        grad_p=-pgrad,  # Negative for descent
        eta_p=lr_p,
        verbose=False
    )

    return F_new, p_new


def update_F_only(
    updater: ParameterUpdater,
    F: jnp.ndarray,
    Fgrads: jnp.ndarray,
    lr_A: float,
    lr_b: float
) -> jnp.ndarray:
    """
    Update only F (useful for fixed-p optimization).

    Args:
        updater: ParameterUpdater instance
        F: Current transformations (n, 3, 3)
        Fgrads: F gradients (n, 2, d, d)
        lr_A: Learning rate for A
        lr_b: Learning rate for b

    Returns:
        F_new: Updated transformations (n, 3, 3)
    """
    return updater.update_F(F, -Fgrads, eta_A=lr_A, eta_b=lr_b, verbose=False)


def update_p_only(
    updater: ParameterUpdater,
    p: jnp.ndarray,
    pgrad: jnp.ndarray,
    lr_p: float,
    min_prob: float
) -> jnp.ndarray:
    """
    Update only p (useful for fixed-F optimization).

    Args:
        updater: ParameterUpdater instance
        p: Current probabilities (n,)
        pgrad: p gradients (n,)
        lr_p: Learning rate for p
        min_prob: Minimum probability threshold

    Returns:
        p_new: Updated probabilities (n,)
    """
    return updater.update_p(p, -pgrad, eta_p=lr_p, verbose=False)
