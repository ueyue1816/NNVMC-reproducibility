import numpy as np
import jax.numpy as jnp

from pyqmc.wf.jax.unified import make_local_kinetic


_LINEAR = jnp.asarray([[0.17 + 0.23j, -0.11 + 0.07j, 0.05 - 0.19j]])
_QUADRATIC = jnp.asarray([[0.03 - 0.04j, -0.02 + 0.01j, 0.06 + 0.02j]])
_K_PHASE = jnp.asarray([[0.13, -0.09, 0.04]])
_COORDS = jnp.asarray([
    [[0.2, -0.3, 0.4]],
    [[-0.5, 0.1, 0.7]],
])


def _analytic_kinetic(coords, linear):
    gradient = linear + _QUADRATIC * coords
    laplacian = jnp.sum(_QUADRATIC)
    return jnp.real(-0.5 * (laplacian + jnp.sum(gradient ** 2, axis=(1, 2))))


def test_complex_quadratic_log_wavefunction_matches_direct_psi_oracle():
    def log_psi(params, coords):
        return jnp.sum(_LINEAR * coords + 0.5 * _QUADRATIC * coords ** 2)

    kinetic = make_local_kinetic(log_psi)
    actual = kinetic({}, _COORDS)
    expected = _analytic_kinetic(_COORDS, _LINEAR)

    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


def test_complex_quadratic_runtime_k_argument_retains_phase_gradient():
    def log_psi(params, coords, k_idx):
        linear = _LINEAR + 1j * k_idx * _K_PHASE
        return jnp.sum(linear * coords + 0.5 * _QUADRATIC * coords ** 2)

    k_idx = jnp.asarray(3, dtype=jnp.int32)
    kinetic = make_local_kinetic(log_psi, has_extra_arg=True)
    actual = kinetic({}, _COORDS, k_idx)
    expected = _analytic_kinetic(
        _COORDS, _LINEAR + 1j * k_idx * _K_PHASE)

    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
