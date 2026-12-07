import numpy as np
import jax
import jax.numpy as jnp

from pyqmc.wf.jax.gto import (
    _cartesian_gto,
    _cartesian_gto_grad,
    _cartesian_gto_vgl,
)


def _evaluate(ijk):
    kwargs = {
        "centers": jnp.zeros((1, 3)),
        "ijk": jnp.asarray([ijk], dtype=jnp.int32),
        "expts": jnp.asarray([[0.5]]),
        "coeffs": jnp.asarray([[2.0]]),
        "images": jnp.zeros((1, 3)),
        "xyz": jnp.zeros(3),
    }
    return np.asarray(_cartesian_gto_grad(**kwargs)), np.asarray(
        _cartesian_gto_vgl(**kwargs))


def test_s_orbital_derivatives_are_finite_at_center():
    grad, vgl = _evaluate((0, 0, 0))
    np.testing.assert_allclose(grad, [[2.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(vgl, [[2.0, 0.0, 0.0, 0.0, -6.0]])
    assert np.isfinite(vgl).all()


def test_p_orbital_derivatives_are_finite_at_center():
    grad, vgl = _evaluate((1, 0, 0))
    np.testing.assert_allclose(grad, [[0.0, 2.0, 0.0, 0.0]])
    np.testing.assert_allclose(vgl, [[0.0, 2.0, 0.0, 0.0, 0.0]])
    assert np.isfinite(vgl).all()


def test_d_orbital_derivatives_are_finite_at_center():
    grad, vgl = _evaluate((2, 0, 0))
    np.testing.assert_allclose(grad, [[0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(vgl, [[0.0, 0.0, 0.0, 0.0, 4.0]])
    assert np.isfinite(vgl).all()


def test_division_free_derivatives_match_autodiff_away_from_center():
    kwargs = {
        "centers": jnp.asarray([[0.1, -0.2, 0.3]]),
        "ijk": jnp.asarray([[2, 1, 0]], dtype=jnp.int32),
        "expts": jnp.asarray([[0.4, 0.9]]),
        "coeffs": jnp.asarray([[1.2, -0.3]]),
        "images": jnp.asarray([[0.0, 0.0, 0.0], [1.0, -0.5, 0.2]]),
    }
    xyz = jnp.asarray([0.7, 0.4, -0.1])
    for kpts in (None, jnp.asarray([0.2, -0.1, 0.3])):
        value_fn = lambda position: _cartesian_gto(
            xyz=position, kpts=kpts, **kwargs)[0]
        gradient = jax.jacfwd(value_fn)(xyz)
        hessian = jax.jacfwd(jax.jacfwd(value_fn))(xyz)
        expected = np.concatenate((
            np.asarray([value_fn(xyz)]),
            np.asarray(gradient),
            np.asarray([jnp.trace(hessian)]),
        ))

        actual = np.asarray(
            _cartesian_gto_vgl(xyz=xyz, kpts=kpts, **kwargs)[0])
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
