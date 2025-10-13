"""
Annealing Schedules for Learning Rates and Momentum
====================================================

This module provides automatic annealing schedules for learning rates and momentum
in IFS optimization. The schedules are designed to:

1. Start with high learning rates for fast initial progress
2. Gradually reduce learning rates for fine-grained convergence
3. Increase momentum over time for stability

The schedules are relative - users only specify initial values, and the package
automatically handles the annealing.
"""

import jax.numpy as jnp
from typing import Literal


def cosine_annealing(step: int, num_steps: int, initial_value: float,
                     final_value: float) -> float:
    """
    Cosine annealing schedule: smooth decay from initial to final value.

    Formula: v(t) = v_final + 0.5 * (v_initial - v_final) * (1 + cos(π * t / T))

    This provides a smooth transition that starts fast and slows down,
    which is ideal for optimization convergence.

    Args:
        step: Current step (0 to num_steps-1)
        num_steps: Total number of steps
        initial_value: Starting value
        final_value: Ending value

    Returns:
        Annealed value at current step
    """
    progress = step / max(num_steps - 1, 1)  # Normalize to [0, 1]
    cosine_decay = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
    return final_value + (initial_value - final_value) * cosine_decay


def exponential_annealing(step: int, num_steps: int, initial_value: float,
                          final_value: float, decay_rate: float = 0.95) -> float:
    """
    Exponential annealing schedule: exponential decay from initial to final value.

    Formula: v(t) = v_final + (v_initial - v_final) * decay_rate^t

    This provides aggressive initial decay that stabilizes quickly.

    Args:
        step: Current step (0 to num_steps-1)
        num_steps: Total number of steps
        initial_value: Starting value
        final_value: Ending value
        decay_rate: Decay rate per step (default 0.95)

    Returns:
        Annealed value at current step
    """
    # Scale decay rate to total number of steps
    effective_decay = decay_rate ** (1.0 / max(num_steps / 100, 1))
    return final_value + (initial_value - final_value) * (effective_decay ** step)


def linear_annealing(step: int, num_steps: int, initial_value: float,
                     final_value: float) -> float:
    """
    Linear annealing schedule: linear interpolation from initial to final value.

    Formula: v(t) = v_initial + (v_final - v_initial) * (t / T)

    Simple and predictable decay.

    Args:
        step: Current step (0 to num_steps-1)
        num_steps: Total number of steps
        initial_value: Starting value
        final_value: Ending value

    Returns:
        Annealed value at current step
    """
    progress = step / max(num_steps - 1, 1)
    return initial_value + (final_value - initial_value) * progress


def warmup_cosine_annealing(step: int, num_steps: int, initial_value: float,
                             final_value: float, warmup_steps: int = None) -> float:
    """
    Cosine annealing with linear warmup phase.

    First warmup_steps: linear increase from 0 to initial_value
    Remaining steps: cosine decay from initial_value to final_value

    This is particularly useful for learning rates to avoid instability
    at the very beginning of optimization.

    Args:
        step: Current step (0 to num_steps-1)
        num_steps: Total number of steps
        initial_value: Peak value (reached after warmup)
        final_value: Final value
        warmup_steps: Number of warmup steps (default: 10% of total)

    Returns:
        Annealed value at current step
    """
    if warmup_steps is None:
        warmup_steps = max(1, num_steps // 10)

    if step < warmup_steps:
        # Linear warmup
        return initial_value * (step / max(warmup_steps, 1))
    else:
        # Cosine annealing
        adjusted_step = step - warmup_steps
        adjusted_total = num_steps - warmup_steps
        return cosine_annealing(adjusted_step, adjusted_total,
                               initial_value, final_value)


# =============================================================================
# Annealing Schedule Class
# =============================================================================

class AnnealingSchedule:
    """
    Manages annealing schedules for all optimization parameters.

    This class provides a unified interface for computing learning rates
    and momentum at each training step, automatically handling the annealing
    based on the specified schedule type.

    Usage:
        # Create schedule with initial values only
        schedule = AnnealingSchedule(
            num_steps=1000,
            lr_A_initial=0.001,
            lr_b_initial=0.01,
            lr_p_initial=0.01,
            momentum_initial=0.0,
            schedule_type='cosine'
        )

        # Get values at specific step
        lr_A = schedule.get_lr_A(step=50)
        momentum = schedule.get_momentum(step=50)
    """

    def __init__(
        self,
        num_steps: int,
        lr_A_initial: float = 0.001,
        lr_b_initial: float = 0.001,
        lr_p_initial: float = 0.01,
        momentum_initial: float = 0.0,
        schedule_type: Literal['cosine', 'exponential', 'linear', 'warmup_cosine'] = 'cosine'
    ):
        """
        Initialize annealing schedule.

        Args:
            num_steps: Total number of optimization steps
            lr_A_initial: Initial learning rate for A matrix (default: 0.001)
            lr_b_initial: Initial learning rate for b vector (default: 0.001)
            lr_p_initial: Initial learning rate for p vector (default: 0.01)
            momentum_initial: Initial momentum (default: 0.0, increases to 0.95)
            schedule_type: Type of annealing ('cosine', 'exponential', 'linear', 'warmup_cosine')
        """
        self.num_steps = num_steps
        self.schedule_type = schedule_type

        # Store initial values
        self.lr_A_initial = lr_A_initial
        self.lr_b_initial = lr_b_initial
        self.lr_p_initial = lr_p_initial
        self.momentum_initial = momentum_initial

        # Compute final values (defaults based on optimization best practices)
        # Learning rates decay to 1% of initial values
        self.lr_A_final = lr_A_initial * 0.01
        self.lr_b_final = lr_b_initial * 0.01
        self.lr_p_final = lr_p_initial * 0.01

        # Momentum increases from initial to 0.95 (standard high momentum)
        self.momentum_final = 0.95

        # Select schedule function
        if schedule_type == 'cosine':
            self._schedule_fn = cosine_annealing
        elif schedule_type == 'exponential':
            self._schedule_fn = exponential_annealing
        elif schedule_type == 'linear':
            self._schedule_fn = linear_annealing
        elif schedule_type == 'warmup_cosine':
            self._schedule_fn = warmup_cosine_annealing
        else:
            raise ValueError(f"Unknown schedule_type: {schedule_type}")

    def get_lr_A(self, step: int) -> float:
        """Get learning rate for A matrix at given step."""
        return float(self._schedule_fn(
            step, self.num_steps,
            self.lr_A_initial, self.lr_A_final
        ))

    def get_lr_b(self, step: int) -> float:
        """Get learning rate for b vector at given step."""
        return float(self._schedule_fn(
            step, self.num_steps,
            self.lr_b_initial, self.lr_b_final
        ))

    def get_lr_p(self, step: int) -> float:
        """Get learning rate for p vector at given step."""
        return float(self._schedule_fn(
            step, self.num_steps,
            self.lr_p_initial, self.lr_p_final
        ))

    def get_momentum(self, step: int) -> float:
        """
        Get momentum at given step.

        Note: Momentum INCREASES over time (opposite of learning rate).
        """
        return float(self._schedule_fn(
            step, self.num_steps,
            self.momentum_initial, self.momentum_final
        ))

    def get_all(self, step: int) -> dict:
        """
        Get all annealing values at given step.

        Returns:
            Dictionary with keys: 'lr_A', 'lr_b', 'lr_p', 'momentum'
        """
        return {
            'lr_A': self.get_lr_A(step),
            'lr_b': self.get_lr_b(step),
            'lr_p': self.get_lr_p(step),
            'momentum': self.get_momentum(step)
        }

    def __repr__(self) -> str:
        return (
            f"AnnealingSchedule(\n"
            f"  schedule_type='{self.schedule_type}',\n"
            f"  num_steps={self.num_steps},\n"
            f"  lr_A: {self.lr_A_initial:.6f} → {self.lr_A_final:.6f},\n"
            f"  lr_b: {self.lr_b_initial:.6f} → {self.lr_b_final:.6f},\n"
            f"  lr_p: {self.lr_p_initial:.6f} → {self.lr_p_final:.6f},\n"
            f"  momentum: {self.momentum_initial:.3f} → {self.momentum_final:.3f}\n"
            f")"
        )
