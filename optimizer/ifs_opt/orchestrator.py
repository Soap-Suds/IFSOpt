"""
IFS Optimization Orchestrator
==============================

This module provides the central training loop orchestrator for IFS optimization.
It manages the complete optimization pipeline with maximal JAX performance through:

1. Pure functional state management (TrainingState dataclass)
2. Single JIT-compiled train_step function
3. Minimal data movement between CPU and GPU
4. Warm-starting for faster convergence

Design Philosophy:
------------------
- **Functional Purity**: All state is explicit in TrainingState, no hidden mutations
- **Static vs Dynamic**: Grid size and configs are static (JIT args), parameters are dynamic
- **Compilation Efficiency**: Single compilation per (d, config), reused across all steps
- **Memory Efficiency**: Pass compact matrices (F, p), recompute coords inside JIT boundary
"""

import jax
import jax.numpy as jnp
from functools import partial
from typing import NamedTuple, Optional, Tuple, Callable
from dataclasses import dataclass
import time


# ============================================================================
# State Definitions
# ============================================================================

class TrainingState(NamedTuple):
    """
    Complete optimization state for IFS parameter learning.

    This state is purely functional - all mutations create new instances.
    Designed for use with jax.jit and jax.lax.scan for optimal performance.

    Fields:
        F: Transformation matrices (n, 3, 3) - the IFS maps
        p: Probability vector (n,) - mixing weights, must sum to 1
        mu_prev: Previous fixed measure (d, d) - for warm-starting
        f_potential: Previous Sinkhorn f potential (d²,) - for warm-starting
        g_potential: Previous Sinkhorn g potential (d²,) - for warm-starting
        v_F: Momentum velocity for F (n, 3, 3)
        v_p: Momentum velocity for p (n,)
        step: Current optimization step (scalar)
        loss: Current loss value (scalar)
    """
    F: jnp.ndarray          # (n, 3, 3)
    p: jnp.ndarray          # (n,)
    mu_prev: jnp.ndarray    # (d, d)
    f_potential: jnp.ndarray # (d²,)
    g_potential: jnp.ndarray # (d²,)
    v_F: jnp.ndarray        # (n, 3, 3) - momentum velocity for F
    v_p: jnp.ndarray        # (n,) - momentum velocity for p
    step: int
    loss: float

    def update(self, **kwargs) -> 'TrainingState':
        """Create new state with updated fields."""
        return self._replace(**kwargs)


class StaticGrids(NamedTuple):
    """
    Pre-computed static grids that don't change during optimization.

    These are computed once at initialization and reused across all
    training steps. Kept separate from TrainingState to minimize
    data movement and clarify what's truly dynamic vs static.

    Fields:
        base_grid_homogeneous: Grid in homogeneous coords (d², 3) for transformations
        coord_grid: Grid in normalized coords (2, d, d) for gradient computation
        mmd_kernel_ffts: Tuple of precomputed MMD kernel FFTs (optional, used when loss_type='mmd')
    """
    base_grid_homogeneous: jnp.ndarray  # (d², 3)
    coord_grid: jnp.ndarray              # (2, d, d)
    mmd_kernel_ffts: Optional[Tuple[jnp.ndarray, ...]] = None  # Tuple of FFT kernels for MMD


@dataclass(frozen=True)
class TrainingConfig:
    """
    Static training configuration (used as static arguments to JIT).

    All fields must be hashable for use in JIT static_argnames.
    Changes to any field will trigger recompilation.
    """
    # Grid settings
    d: int = 256

    # Loss function selection
    loss_type: str = 'sinkhorn'  # 'sinkhorn' or 'mmd'

    # Fixed measure solver
    fixed_measure_eps: float = 1e-6
    fixed_measure_max_iter: int = 1000
    fixed_measure_min_iter: int = 100

    # Sinkhorn solver (used when loss_type='sinkhorn')
    sinkhorn_eps: float = 0.01
    sinkhorn_threshold: float = 1e-3
    sinkhorn_max_iter: int = 2000
    sinkhorn_inner_iter: int = 10
    sinkhorn_num_levels: int = 1  # Multiscale: 1=single scale, 2+=multiscale

    # MMD solver (used when loss_type='mmd')
    mmd_bandwidths: Tuple[float, ...] = (1.0, 5.0, 10.0, 50.0)  # Multi-scale kernel bandwidths
    mmd_num_kernels: int = 4  # Number of kernels (must match len(mmd_bandwidths))

    # Surrogate gradient
    num_power_series_terms: int = 20

    # Optimizer learning rates (INITIAL values - will be annealed)
    lr_p: float = 0.01
    lr_A: float = 0.0001
    lr_b: float = 0.001
    min_prob: float = 1e-6

    # Momentum (INITIAL value - will be annealed)
    momentum: float = 0.0

    # Annealing schedule
    use_annealing: bool = True  # Whether to use annealing schedules
    annealing_schedule: str = 'cosine'  # 'cosine', 'exponential', 'linear', 'warmup_cosine'

    # Parameter update flags
    update_A: bool = True  # Whether to update A matrix
    update_b: bool = True  # Whether to update b vector
    update_p: bool = True  # Whether to update p vector

    # Optimization
    num_steps: int = 100
    verbose_freq: int = 10

    def __hash__(self):
        """Make config hashable for JIT static args."""
        return hash((
            self.d, self.loss_type, self.fixed_measure_eps, self.fixed_measure_max_iter,
            self.sinkhorn_eps, self.sinkhorn_threshold, self.sinkhorn_max_iter,
            self.mmd_bandwidths, self.mmd_num_kernels,
            self.num_power_series_terms, self.lr_p, self.lr_A, self.lr_b, self.momentum,
            self.use_annealing, self.annealing_schedule,
            self.update_A, self.update_b, self.update_p
        ))


# ============================================================================
# Core Training Step (JIT-compiled, this is the hot path)
# ============================================================================

def create_train_step(
    fixed_measure_solver,
    sinkhorn_solver,
    gradient_solver,
    parameter_updater
):
    """
    Factory to create the JIT-compiled training step function.

    This function closes over the solver instances and returns a pure
    function suitable for JIT compilation. The solvers themselves must
    expose their core kernels as static methods or pure functions.

    Args:
        fixed_measure_solver: FixedMeasureSolver instance
        sinkhorn_solver: Sinkhorn instance
        gradient_solver: SurrogateGradientSolver instance
        parameter_updater: ParameterUpdater instance

    Returns:
        train_step: JIT-compiled function (state, target, config) -> new_state
    """

    @partial(jax.jit, static_argnames=('config',))
    def train_step(
        state: TrainingState,
        target: jnp.ndarray,
        static_grids: StaticGrids,
        config: TrainingConfig
    ) -> TrainingState:
        """
        Execute one complete optimization step.

        This is the main computational kernel. It must be a pure function
        (no side effects) for JIT compilation to work correctly.

        Flow:
            1. Compute fixed measure μ_F (warm-started from previous step)
            2. Solve Sinkhorn OT between μ_F and target (warm-started)
            3. Compute surrogate gradients for F and p
            4. Update parameters using gradient descent / mirror descent
            5. Return new state

        Args:
            state: Current training state
            target: Target measure (d, d) to approximate
            static_grids: Pre-computed grids (base_grid, coord_grid)
            config: Training configuration (static JIT arg)

        Returns:
            new_state: Updated training state with new F, p, and warm-start data
        """
        d = config.d

        # ====================================================================
        # STEP 1: Compute Fixed Measure (using splatting - NO INVERSES!)
        # ====================================================================
        from optimizer.fixed_measure.core import _solve_fixed_measure

        # Solve for fixed measure using forward transforms (splatting method)
        mu_F, _, _ = _solve_fixed_measure(
            state.F, state.p, state.mu_prev,
            static_grids.base_grid_homogeneous,
            d, config.fixed_measure_eps,
            config.fixed_measure_max_iter,
            config.fixed_measure_min_iter
        )

        # ====================================================================
        # STEP 2: Compute Loss and Potential (dispatch based on loss_type)
        # ====================================================================
        if config.loss_type == 'sinkhorn':
            # -----------------------------------------------------------------
            # Sinkhorn OT Path
            # -----------------------------------------------------------------
            # Import Sinkhorn components
            import sys
            sys.path.insert(0, '/home/spud/IFSOpt/Sinkhorn/src')
            from ifst import LinearProblem, Grid
            from ifst.sinkhorn import run, compute_kl_reg_cost

            # Flatten measures for Sinkhorn (expects 1D arrays)
            mu_F_flat = mu_F.ravel()
            target_flat = target.ravel()

            # Normalize measures
            mu_F_normalized = mu_F_flat / mu_F_flat.sum()
            target_normalized = target_flat / target_flat.sum()

            # Create grid geometry
            geom = Grid(grid_size=(d, d), epsilon=config.sinkhorn_eps)

            # Create OT problem with warm-starting
            ot_prob = LinearProblem(
                geom=geom,
                a=mu_F_normalized,
                b=target_normalized,
                init_f=state.f_potential,
                init_g=state.g_potential
            )

            # Solve (this is JIT-compiled inside run())
            init_potentials = (state.f_potential, state.g_potential)
            sinkhorn_output = run(ot_prob, sinkhorn_solver, init_potentials)

            # Extract potentials and transport cost
            f_potential = sinkhorn_output.f
            g_potential = sinkhorn_output.g
            loss = sinkhorn_output.reg_ot_cost

            # Compute Brenier potential from dual potential
            phi_F = f_potential / config.sinkhorn_eps

        elif config.loss_type == 'mmd':
            # -----------------------------------------------------------------
            # MMD Path
            # -----------------------------------------------------------------
            import sys
            sys.path.insert(0, '/home/spud/IFSOpt/MMD/src')
            from mmd import compute_mmd_potential, compute_mmd_distance

            # Normalize measures
            mu_F_normalized = mu_F / mu_F.sum()
            target_normalized = target / target.sum()

            # Compute MMD potential
            phi_2d = compute_mmd_potential(
                mu_F_normalized,
                target_normalized,
                static_grids.mmd_kernel_ffts,
                config.mmd_num_kernels
            )

            # Compute MMD loss
            loss = compute_mmd_distance(
                mu_F_normalized,
                target_normalized,
                static_grids.mmd_kernel_ffts,
                config.mmd_num_kernels
            )

            # Flatten potential for compatibility with surrogate gradient code
            phi_F = phi_2d.ravel()

            # No dual potentials for MMD (set to zeros for state compatibility)
            f_potential = jnp.zeros(d ** 2, dtype=jnp.float32)
            g_potential = jnp.zeros(d ** 2, dtype=jnp.float32)

        else:
            raise ValueError(f"Unknown loss_type: {config.loss_type}. Must be 'sinkhorn' or 'mmd'.")

        # ====================================================================
        # STEP 3: Compute Surrogate Gradients
        # ====================================================================
        from optimizer.surrogate_gradients import compute_auxiliary_potential, compute_gradient_field
        from optimizer.surrogate_gradients.core import _compute_F_gradients_kernel, _compute_p_gradient_kernel

        # Compute auxiliary potential from phi_F (works for both Brenier and MMD potentials)
        psi_flat = compute_auxiliary_potential(
            phi_F, num_iterations=config.num_power_series_terms, side_length=d
        )
        psi = psi_flat.reshape(d, d)

        # Compute gradient field
        T = compute_gradient_field(psi_flat, side_length=d)

        # Compute gradients using internal kernels
        Fgrads = _compute_F_gradients_kernel(
            state.F, state.p, T, mu_F, static_grids.base_grid_homogeneous, d
        )
        pgrad = _compute_p_gradient_kernel(
            state.F, mu_F, psi, static_grids.base_grid_homogeneous, d
        )

        # ====================================================================
        # STEP 4: Compute Annealed Learning Rates and Momentum
        # ====================================================================
        from optimizer.annealing import (
            cosine_annealing, exponential_annealing, linear_annealing, warmup_cosine_annealing
        )

        # Select annealing function
        if config.use_annealing:
            if config.annealing_schedule == 'cosine':
                annealing_fn = cosine_annealing
            elif config.annealing_schedule == 'exponential':
                annealing_fn = exponential_annealing
            elif config.annealing_schedule == 'linear':
                annealing_fn = linear_annealing
            elif config.annealing_schedule == 'warmup_cosine':
                annealing_fn = warmup_cosine_annealing
            else:
                annealing_fn = cosine_annealing  # Default fallback

            # Compute annealed values
            num_steps = config.num_steps
            lr_A_current = annealing_fn(state.step, num_steps, config.lr_A, config.lr_A * 0.01)
            lr_b_current = annealing_fn(state.step, num_steps, config.lr_b, config.lr_b * 0.01)
            lr_p_current = annealing_fn(state.step, num_steps, config.lr_p, config.lr_p * 0.01)
            momentum_current = annealing_fn(state.step, num_steps, config.momentum, 0.95)
        else:
            # No annealing - use constant values
            lr_A_current = config.lr_A
            lr_b_current = config.lr_b
            lr_p_current = config.lr_p
            momentum_current = config.momentum

        # ====================================================================
        # STEP 5: Update Parameters with Momentum
        # ====================================================================
        from optimizer.parameter_update.adaptive import _process_all_F_gradients

        # Process F gradients (vector fields -> matrix gradients)
        grad_F = _process_all_F_gradients(Fgrads, static_grids.coord_grid)

        # Apply conditional learning rates based on update flags
        lr_A_effective = lr_A_current if config.update_A else 0.0
        lr_b_effective = lr_b_current if config.update_b else 0.0

        # Create learning rate matrix
        lr_matrix = jnp.ones((3, 3), dtype=jnp.float32)
        lr_matrix = lr_matrix.at[:2, :2].set(lr_A_effective)  # A part
        lr_matrix = lr_matrix.at[:2, 2].set(lr_b_effective)    # b part
        lr_matrix = lr_matrix.at[2, :].set(0.0)  # Bottom row (no update)

        # Momentum update for F: v = momentum * v + lr * grad
        v_F_new = momentum_current * state.v_F + lr_matrix[None, :, :] * grad_F
        F_new = state.F + v_F_new

        # Enforce affine structure
        F_new = F_new.at[:, 2, :].set(jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32))

        # Momentum update for p (mirror descent) - conditionally based on flag
        if config.update_p:
            v_p_new = momentum_current * state.v_p + lr_p_current * pgrad
            p_updated = state.p * jnp.exp(-v_p_new)
            p_updated = jnp.maximum(p_updated, config.min_prob)
            p_new = p_updated / jnp.sum(p_updated)
        else:
            v_p_new = state.v_p  # Keep velocity unchanged
            p_new = state.p  # Keep p unchanged

        # ====================================================================
        # STEP 6: Create New State
        # ====================================================================
        new_state = state.update(
            F=F_new,
            p=p_new,
            mu_prev=mu_F,            # Warm start for next iteration
            f_potential=f_potential,  # Warm start for next Sinkhorn
            g_potential=g_potential,
            v_F=v_F_new,             # Update momentum velocity for F
            v_p=v_p_new,             # Update momentum velocity for p
            step=state.step + 1,
            loss=loss
        )

        return new_state

    return train_step


# ============================================================================
# Trainer Class (High-level API)
# ============================================================================

class IFSOptimizer:
    """
    High-level trainer for IFS optimization.

    This class manages the complete optimization pipeline, including:
    - Initialization of all solvers
    - JIT compilation warmup
    - Training loop with logging
    - State management

    Usage:
        ```python
        # Initialize
        config = TrainingConfig(d=256, num_steps=100)
        trainer = IFSOptimizer(config, n_transforms=3)

        # Define target and initial IFS
        target = load_target_image()
        F_init, p_init = initialize_ifs()

        # Run optimization
        final_state, history = trainer.train(F_init, p_init, target)
        ```
    """

    def __init__(self, config: TrainingConfig, n_transforms: int):
        """
        Initialize the IFS optimizer.

        Args:
            config: Training configuration
            n_transforms: Number of transformations in the IFS
        """
        self.config = config
        self.n_transforms = n_transforms

        # Import solver classes
        from optimizer.fixed_measure import FixedMeasureSolver
        from optimizer.surrogate_gradients import SurrogateGradientSolver
        from optimizer.parameter_update import MomentumParameterUpdater as ParameterUpdater

        # Initialize solvers with configuration
        self.fixed_measure_solver = FixedMeasureSolver(
            d=config.d,
            eps=config.fixed_measure_eps,
            max_iterations=config.fixed_measure_max_iter,
            min_iterations=config.fixed_measure_min_iter
        )

        self.gradient_solver = SurrogateGradientSolver(d=config.d)

        # Note: ParameterUpdater not used in orchestrator - uses internal JIT functions
        self.parameter_updater = None

        # Create Sinkhorn solver (imported lazily)
        from Sinkhorn.src.ifst import Sinkhorn
        self.sinkhorn_solver = Sinkhorn(
            lse_mode=True,
            threshold=config.sinkhorn_threshold,
            max_iterations=config.sinkhorn_max_iter,
            inner_iterations=config.sinkhorn_inner_iter,
            num_levels=config.sinkhorn_num_levels
        )

        # Pre-compute static grids
        from optimizer.ifs_opt.ifs.transformations import create_base_grid_homogeneous, create_coord_grid

        # Pre-compute MMD kernel FFTs if using MMD loss
        import sys
        sys.path.insert(0, '/home/spud/IFSOpt/MMD/src')
        from mmd import create_gaussian_kernel_fft

        mmd_kernel_ffts = None
        if config.loss_type == 'mmd':
            mmd_kernel_ffts = tuple(
                create_gaussian_kernel_fft(config.d, bandwidth)
                for bandwidth in config.mmd_bandwidths
            )

        self.static_grids = StaticGrids(
            base_grid_homogeneous=create_base_grid_homogeneous(config.d),
            coord_grid=create_coord_grid(config.d),
            mmd_kernel_ffts=mmd_kernel_ffts
        )

        # Create JIT-compiled training step
        self.train_step = create_train_step(
            self.fixed_measure_solver,
            self.sinkhorn_solver,
            self.gradient_solver,
            self.parameter_updater
        )

        self._warmed_up = False

    def warmup(self, verbose: bool = True):
        """
        Warm up all solvers by triggering JIT compilation.

        This should be called once before training to avoid compilation
        overhead on the first training step.
        """
        if verbose:
            print("=" * 70)
            print("WARMING UP IFS OPTIMIZER")
            print("=" * 70)

        # Warmup individual solvers
        if verbose:
            print(f"[1/4] Fixed measure solver (d={self.config.d}, n={self.n_transforms})...")
        self.fixed_measure_solver.warmup(n_transforms=self.n_transforms, verbose=False)

        if verbose:
            print(f"[2/4] Gradient solver (d={self.config.d})...")
        self.gradient_solver.warmup(n_transforms=self.n_transforms, verbose=False)

        # Note: Parameter updater warmup not needed - uses JIT functions directly

        # Warmup full training step (this is the expensive one)
        if verbose:
            print(f"[4/4] Full training step...")

        # Create dummy state and target
        dummy_F = jnp.stack([jnp.eye(3, dtype=jnp.float32)] * self.n_transforms)
        dummy_p = jnp.ones(self.n_transforms, dtype=jnp.float32) / self.n_transforms
        dummy_target = jnp.ones((self.config.d, self.config.d), dtype=jnp.float32)
        dummy_target = dummy_target / dummy_target.sum()

        dummy_state = TrainingState(
            F=dummy_F,
            p=dummy_p,
            mu_prev=dummy_target.copy(),
            f_potential=jnp.zeros(self.config.d ** 2, dtype=jnp.float32),
            g_potential=jnp.zeros(self.config.d ** 2, dtype=jnp.float32),
            v_F=jnp.zeros((self.n_transforms, 3, 3), dtype=jnp.float32),
            v_p=jnp.zeros(self.n_transforms, dtype=jnp.float32),
            step=0,
            loss=jnp.inf
        )

        # Trigger compilation
        _ = self.train_step(dummy_state, dummy_target, self.static_grids, self.config)

        self._warmed_up = True
        if verbose:
            print("✓ Warmup complete! Training will be fast.\n")

    def initialize_state(
        self,
        F: jnp.ndarray,
        p: jnp.ndarray,
        target: Optional[jnp.ndarray] = None
    ) -> TrainingState:
        """
        Initialize training state from IFS parameters.

        Args:
            F: Initial transformation matrices (n, 3, 3)
            p: Initial probability vector (n,)
            target: Target measure (d, d), used for mu_prev initialization

        Returns:
            Initial training state
        """
        d = self.config.d
        n = F.shape[0]

        # Initialize warm-start data
        if target is not None:
            mu_prev = target.copy()  # Start from target
        else:
            mu_prev = jnp.ones((d, d), dtype=jnp.float32)
            mu_prev = mu_prev / mu_prev.sum()

        # Initialize potentials to zero (Sinkhorn will warm-start from these)
        f_potential = jnp.zeros(d ** 2, dtype=jnp.float32)
        g_potential = jnp.zeros(d ** 2, dtype=jnp.float32)

        # Initialize momentum velocities to zero
        v_F = jnp.zeros((n, 3, 3), dtype=jnp.float32)
        v_p = jnp.zeros(n, dtype=jnp.float32)

        return TrainingState(
            F=F,
            p=p,
            mu_prev=mu_prev,
            f_potential=f_potential,
            g_potential=g_potential,
            v_F=v_F,
            v_p=v_p,
            step=0,
            loss=jnp.inf
        )

    def train(
        self,
        F_init: jnp.ndarray,
        p_init: jnp.ndarray,
        target: jnp.ndarray,
        num_steps: Optional[int] = None,
        verbose: bool = True,
        return_history: bool = True,
        track_best: bool = True
    ) -> Tuple[TrainingState, Optional[dict]]:
        """
        Run the complete training loop.

        Args:
            F_init: Initial transformation matrices (n, 3, 3)
            p_init: Initial probability vector (n,)
            target: Target measure (d, d) to approximate
            num_steps: Number of training steps (uses config default if None)
            verbose: Print progress information
            return_history: Return training history (loss per step)
            track_best: Track best solution found during training (minimal overhead)

        Returns:
            final_state: Final training state
            history: Dictionary with 'losses', 'times', and optionally
                    'F_best', 'p_best', 'best_loss', 'best_step' (if track_best=True)
        """
        if not self._warmed_up:
            self.warmup(verbose=verbose)

        if num_steps is None:
            num_steps = self.config.num_steps

        # Initialize state
        state = self.initialize_state(F_init, p_init, target)

        # Normalize target
        target = target / target.sum()

        # Training loop
        if verbose:
            print("=" * 70)
            print("STARTING TRAINING")
            print("=" * 70)
            print(f"Configuration:")
            print(f"  Grid size: {self.config.d}×{self.config.d}")
            print(f"  Number of transforms: {self.n_transforms}")
            print(f"  Number of steps: {num_steps}")
            print(f"  Learning rates: lr_A={self.config.lr_A}, lr_b={self.config.lr_b}, lr_p={self.config.lr_p}")

            # Show which parameters are being updated
            update_params = []
            if self.config.update_A:
                update_params.append("A")
            if self.config.update_b:
                update_params.append("b")
            if self.config.update_p:
                update_params.append("p")
            print(f"  Updating parameters: {', '.join(update_params) if update_params else 'None (all frozen)'}")

            print()
            print(f"{'Step':>6} | {'Loss':>12} | {'Step Time':>10} | {'Total Time':>10}")
            print("-" * 70)

        losses = []
        times = []
        total_time_start = time.perf_counter()

        # Initialize best solution tracking
        if track_best:
            best_F = state.F.copy()
            best_p = state.p.copy()
            best_loss = float('inf')
            best_step = 0

        for step in range(num_steps):
            step_start = time.perf_counter()

            # Execute one training step (this is JIT-compiled!)
            state = self.train_step(state, target, self.static_grids, self.config)

            # Wait for GPU to finish
            state.loss.block_until_ready()

            step_time = time.perf_counter() - step_start
            total_time = time.perf_counter() - total_time_start

            current_loss = float(state.loss)

            if return_history:
                losses.append(current_loss)
                times.append(step_time)

            # Track best solution
            if track_best and current_loss < best_loss:
                best_F = state.F.copy()
                best_p = state.p.copy()
                best_loss = current_loss
                best_step = step

            # Logging
            if verbose and (step % self.config.verbose_freq == 0 or step == num_steps - 1):
                print(f"{step:6d} | {current_loss:12.6e} | {step_time*1000:9.2f}ms | {total_time:9.2f}s")

        if verbose:
            print("-" * 70)
            print(f"\nTraining complete!")
            print(f"  Final loss: {float(state.loss):.6e}")
            if track_best:
                print(f"  Best loss: {best_loss:.6e} (at step {best_step})")
            print(f"  Total time: {total_time:.2f}s")
            print(f"  Average step time: {(total_time/num_steps)*1000:.2f}ms")
            print()

        if return_history:
            history = {
                'losses': losses,
                'times': times,
                'total_time': total_time
            }
            # Add best solution if tracked
            if track_best:
                history['F_best'] = best_F
                history['p_best'] = best_p
                history['best_loss'] = best_loss
                history['best_step'] = best_step
            return state, history
        else:
            return state, None
