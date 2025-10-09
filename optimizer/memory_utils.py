"""
Memory Management Utilities for JAX Optimization Loops
========================================================

Utilities to prevent memory accumulation during long optimization runs.
JAX can accumulate computational graphs and intermediate results that
aren't immediately garbage collected, especially in loops with gradient
computations.

Usage in optimization loop:
    from optimizer.memory_utils import clear_jax_caches, force_device_sync

    for step in range(num_steps):
        # ... optimization code ...

        # Periodically clear memory
        if step % 100 == 0:
            clear_jax_caches(aggressive=False)
            force_device_sync()
"""

import jax
import gc
from typing import Optional


def force_device_sync() -> None:
    """
    Force synchronization with JAX devices to ensure all computations complete.

    This ensures that all pending device computations are finished and their
    results are materialized, allowing intermediate buffers to be freed.

    Should be called periodically in long-running loops.
    """
    # Get all devices
    devices = jax.devices()

    # Create a small dummy computation on each device to force sync
    for device in devices:
        dummy = jax.device_put(jax.numpy.zeros(1), device)
        dummy.block_until_ready()


def clear_jax_caches(aggressive: bool = False) -> None:
    """
    Clear JAX's internal caches to free memory.

    Args:
        aggressive: If True, clears compilation cache (will require recompilation).
                   If False, only clears less critical caches.

    Notes:
        - Calling with aggressive=True will cause recompilation on next use
        - Should be used sparingly, typically only every N iterations
        - Non-aggressive clearing is safe to call more frequently
    """
    # Clear Python's garbage collector
    gc.collect()

    if aggressive:
        # Clear JAX's compilation cache
        # WARNING: This will cause recompilation
        jax.clear_caches()

    # Force device synchronization
    force_device_sync()


def get_memory_info() -> dict:
    """
    Get current memory usage information (if available).

    Returns:
        Dictionary with memory stats, or empty dict if not available

    Note:
        Memory tracking depends on JAX backend and device type.
        May not be available on all platforms.
    """
    try:
        # Try to get memory stats from default backend
        backend = jax.default_backend()

        if backend == 'gpu':
            # Try to get GPU memory info
            try:
                import jax.lib.xla_bridge as xb
                # This is backend-specific and may not always work
                devices = jax.devices()
                return {
                    'backend': backend,
                    'num_devices': len(devices),
                    'note': 'Detailed memory stats require backend-specific tools'
                }
            except:
                pass

        return {
            'backend': backend,
            'note': 'Memory tracking not available for this backend'
        }
    except:
        return {'error': 'Could not retrieve memory info'}


def optimize_memory_for_loop(
    step: int,
    sync_freq: int = 10,
    gc_freq: int = 100,
    aggressive_gc_freq: Optional[int] = None
) -> None:
    """
    Consolidated memory management for optimization loops.

    Call this at the end of each iteration with the step number.

    Args:
        step: Current iteration number
        sync_freq: Frequency of device synchronization (default: every 10 steps)
        gc_freq: Frequency of garbage collection (default: every 100 steps)
        aggressive_gc_freq: Frequency of aggressive cache clearing (default: None/disabled)

    Example:
        >>> for step in range(10000):
        >>>     # ... your optimization code ...
        >>>     optimize_memory_for_loop(step, sync_freq=10, gc_freq=100)
    """
    # Frequent device sync to ensure arrays are materialized
    if step % sync_freq == 0 and step > 0:
        force_device_sync()

    # Regular garbage collection
    if step % gc_freq == 0 and step > 0:
        clear_jax_caches(aggressive=False)

    # Aggressive cache clearing (use sparingly)
    if aggressive_gc_freq is not None and step % aggressive_gc_freq == 0 and step > 0:
        clear_jax_caches(aggressive=True)
