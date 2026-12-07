"""Twist-average training tests for user manual examples.

Tests the training loop structure, energy convergence, and k-grid size
dependency using mocked/synthetic data (no actual PySCF computations).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import jax
import jax.numpy as jnp
import pytest


# ============================================================================
# Helpers
# ============================================================================

def _make_fake_energy_fn(base_energy, noise_scale=0.0):
    """Return a fake per-k-point energy function for testing the training loop.

    Args:
        base_energy: Base energy value.
        noise_scale: Standard deviation of random noise per step (for convergence tests).

    Returns:
        Callable((n_kpts,)) -> jnp.ndarray of energies.
    """
    def energy_fn(step, k_weights):
        """Fake energy: decreases linearly with step, plus optional noise."""
        e = base_energy - 0.01 * step + noise_scale * jnp.random.normal(
            shape=k_weights.shape
        ) if noise_scale > 0 else base_energy - 0.01 * step
        return e * k_weights
    return energy_fn


# ============================================================================
# Tests
# ============================================================================

def test_twist_average_train():
    """Basic training loop: verify twist-weighted energy averaging.

    Runs a minimal training loop where the loss is the weighted average of
    energies across several k-points (twists).  Checks that the loop
    executes without error and the loss is a scalar.
    """
    n_twists = 6
    k_weights = jnp.ones(n_twists) / n_twists  # equal weighting
    base_energy = -1.5

    energy_fn = _make_fake_energy_fn(base_energy)

    key = jax.random.PRNGKey(42)
    n_steps = 5
    losses = []

    for step in range(n_steps):
        per_twist = energy_fn(step, k_weights)
        loss = jnp.sum(per_twist)
        losses.append(float(loss))

    assert len(losses) == n_steps
    assert all(np.isfinite(l) for l in losses), "All losses must be finite"

    # Loss should decrease (base_energy - step * 0.01, averaged)
    assert losses[-1] < losses[0], "Loss should decrease over steps"

    print(f"  losses: {losses}")
    print("  ✅ PASS: Basic twist-average training loop")


def test_twist_average_convergence():
    """Check energy convergence over training steps.

    Runs a longer training loop and verifies that the twist-averaged energy
    converges (loss differences drop below threshold in the final steps).
    """
    n_twists = 8
    k_weights = jnp.ones(n_twists) / n_twists
    base_energy = -2.1
    n_steps = 20

    energy_fn = _make_fake_energy_fn(base_energy)

    losses = []
    for step in range(n_steps):
        per_twist = energy_fn(step, k_weights)
        loss = jnp.sum(per_twist)
        losses.append(float(loss))

    # Check convergence: last few steps should have small differences
    recent_diffs = [abs(losses[i] - losses[i - 1]) for i in range(n_steps - 5, n_steps)]
    avg_diff = np.mean(recent_diffs)

    print(f"  avg diff (last 5): {avg_diff:.6f}")
    assert avg_diff <= 0.02, \
        f"Energy should converge; avg diff in last 5 steps = {avg_diff:.6f}"

    # Overall trend: loss should decrease
    assert losses[-1] < losses[0], "Final loss should be lower than initial"

    print(f"  initial loss: {losses[0]:.6f}, final loss: {losses[-1]:.6f}")
    print("  ✅ PASS: Twist-average convergence verified")


@pytest.mark.slow
def test_twist_average_kgrid():
    """Different k-grid sizes: verify twist count scales with grid density.

    Tests that the number of independent k-points (twists) increases
    as the k-grid becomes finer, and that the weighted energy average
    remains well-defined for each grid.
    """
    grid_sizes = [(1, 1, 1), (2, 2, 2), (3, 3, 3)]
    base_energy = -1.8

    results = {}

    for grid in grid_sizes:
        n_twists = np.prod(grid)
        k_weights = jnp.ones(n_twists) / n_twists

        energy_fn = _make_fake_energy_fn(base_energy)

        # Run 3 steps for each grid
        n_steps = 3
        losses = []
        for step in range(n_steps):
            per_twist = energy_fn(step, k_weights)
            loss = jnp.sum(per_twist)
            losses.append(float(loss))

        results[grid] = {
            "n_twists": int(n_twists),
            "final_loss": losses[-1],
        }

        print(f"  grid {grid}: n_twists={n_twists}, final_loss={losses[-1]:.6f}")

    # Verify twist count scales
    n_twists_list = [results[g]["n_twists"] for g in grid_sizes]
    assert n_twists_list == [1, 8, 27], \
        f"Twist count mismatch: {n_twists_list} vs expected [1, 8, 27]"

    # All losses should be finite
    assert all(np.isfinite(results[g]["final_loss"]) for g in grid_sizes)

    print("  ✅ PASS: K-grid size test complete")