import numpy as np
import jax
import jax.numpy as jnp
import pytest

from pyqmc.train.folx_vmc import metropolis_sweep


def test_metropolis_rejects_nonfinite_current_walkers():
    def log_psi(params, coords):
        return jnp.where(coords[0, 0] == 0.0, jnp.nan, 0.0)

    batched = jax.vmap(log_psi, in_axes=(None, 0))
    coords = jnp.zeros((2, 1, 3))
    with pytest.raises(FloatingPointError, match="current walkers"):
        metropolis_sweep(batched, {}, coords, jax.random.PRNGKey(0), 0.1, 1)


def test_metropolis_rejects_nonfinite_proposals_without_poisoning_walkers():
    def log_psi(params, coords):
        return jnp.where(jnp.abs(coords[0, 0]) > 0.0, jnp.nan, 0.0)

    batched = jax.vmap(log_psi, in_axes=(None, 0))
    coords = jnp.zeros((3, 1, 3))
    updated, _, acceptance = metropolis_sweep(
        batched, {}, coords, jax.random.PRNGKey(1), 0.1, 2)
    np.testing.assert_array_equal(np.asarray(updated), np.asarray(coords))
    assert acceptance == 0.0
