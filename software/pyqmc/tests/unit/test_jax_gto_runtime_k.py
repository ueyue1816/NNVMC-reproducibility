"""Contracts for runtime-k Bloch phases in the JAX GTO evaluator."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from pyqmc.wf.jax import gto


def _gto_inputs():
    return (
        jnp.asarray([[0.0, 0.0, 0.0]]),
        jnp.asarray([[0, 0, 0]]),
        jnp.asarray([[0.8]]),
        jnp.asarray([[1.0]]),
        jnp.asarray([[0.0, 0.0, 0.0], [1.3, -0.7, 0.4]]),
        jnp.asarray([0.31, -0.27, 0.43]),
    )


@pytest.mark.parametrize("evaluator", [
    gto._cartesian_gto,
    gto._cartesian_gto_grad,
    gto._cartesian_gto_vgl,
])
def test_runtime_gamma_matches_real_gto_with_complex_static_dtype(evaluator):
    """A traced runtime k-point keeps complex dtype but k=0 has zero phase."""
    centers, ijk, expts, coeffs, images, xyz = _gto_inputs()
    real_value = evaluator(centers, ijk, expts, coeffs, images, xyz)
    runtime_value = jax.jit(
        lambda kpt: evaluator(centers, ijk, expts, coeffs, images, xyz, kpts=kpt)
    )(jnp.zeros(3))

    assert jnp.iscomplexobj(runtime_value)
    np.testing.assert_allclose(np.asarray(runtime_value.real), np.asarray(real_value))
    np.testing.assert_allclose(np.asarray(runtime_value.imag), 0.0)
