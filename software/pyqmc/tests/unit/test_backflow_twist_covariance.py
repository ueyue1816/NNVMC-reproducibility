import jax.numpy as jnp
import numpy as np
import pytest

from pyqmc.wf.jax.backflow import _apply_bloch_phase


@pytest.mark.parametrize(
    ("kvec", "lattice", "expected"),
    [
        (jnp.zeros(3), jnp.asarray([2.0, 0.0, 0.0]), 1.0 + 0.0j),
        (jnp.asarray([np.pi / 2, 0.0, 0.0]),
         jnp.asarray([2.0, 0.0, 0.0]), -1.0 + 0.0j),
    ],
)
def test_backflow_bloch_factor_transforms_under_lattice_translation(
        kvec, lattice, expected):
    coordinate = jnp.asarray([[0.37, -0.22, 0.11]])
    values = jnp.asarray([[0.8, -0.3]])
    phased = _apply_bloch_phase(values, coordinate, kvec)
    shifted = _apply_bloch_phase(values, coordinate + lattice, kvec)
    np.testing.assert_allclose(shifted / phased, expected, atol=1e-7)
