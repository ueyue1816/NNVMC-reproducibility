"""Focused contracts for strict Slater-only JAX reference controls."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from pyqmc.wf.jax.jastrowspin import create_jastrow_logj
from pyqmc.wf.jax.slater import create_slater_logdet
from pyqmc.wf.jax import unified


def test_strict_slater_only_matches_determinant_without_default_jastrow(LiH_sto3g_rhf):
    """The strict Gamma control is exactly the Slater closure, not frozen Jastrow."""
    mol, mf = LiH_sto3g_rhf
    coords = jnp.array([
        [0.15, 0.20, -0.10],
        [-0.35, 0.10, 0.25],
        [0.40, -0.30, 0.10],
        [0.05, 0.45, -0.20],
    ])

    strict_log_psi, strict_params = unified.build_log_psi_slater_only(mol, mf)
    logdet, det_params = create_slater_logdet(mol, mf)
    logj, jastrow_params, _ = create_jastrow_logj(mol)

    assert tuple(strict_params) == ("det",)
    np.testing.assert_array_equal(
        np.asarray(strict_log_psi(strict_params, coords)),
        np.asarray(logdet(det_params, coords)),
    )
    np.testing.assert_array_equal(
        np.asarray(strict_params["det"].ci_coeff), np.asarray(det_params.ci_coeff)
    )

    assert np.any(np.asarray(jastrow_params.bcoeff) != 0)
    default_logj = logj(jastrow_params, coords)
    assert not np.isclose(float(default_logj), 0.0)


def test_strict_slater_only_exposes_signed_phase_for_ecp_adapter(LiH_sto3g_rhf):
    """The strict control retains the signed-batched interface FolxECP consumes."""
    mol, mf = LiH_sto3g_rhf
    coords = jnp.array([[
        [0.15, 0.20, -0.10],
        [-0.35, 0.10, 0.25],
        [0.40, -0.30, 0.10],
        [0.05, 0.45, -0.20],
    ]])
    log_psi, params = unified.build_log_psi_slater_only(mol, mf)

    signs, logabs = log_psi.signed_batched(params, coords)
    np.testing.assert_allclose(
        np.real(np.asarray(log_psi(params, coords[0]))), np.asarray(logabs[0])
    )
    np.testing.assert_allclose(np.abs(np.asarray(signs)), np.ones(1))


def test_strict_slater_only_multi_k_has_runtime_signature_and_phase(monkeypatch):
    """Multi-k control keeps k_idx outside params and preserves complex phase."""
    class FakeMol:
        cart = True
        nelec = (1, 1)
        ecp = None
        pseudo = None

    class FakeMF:
        mo_coeff = np.ones((1, 1))

    def fake_gto_evaluator(xyz, kpt):
        phase = jnp.exp(1j * jnp.dot(kpt, xyz))
        return jnp.array([phase])

    monkeypatch.setattr(
        unified.gto_mod,
        "create_gto_evaluator_multi_k",
        lambda mol, nimages: (fake_gto_evaluator, None, None),
    )
    monkeypatch.setattr(
        unified,
        "_select_mo_for_request",
        lambda mf, mo, kpt, nup, ndn: (jnp.ones((1, 1)), jnp.ones((1, 1))),
    )
    kpts = np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]])
    coords = jnp.array([[0.25, 0.0, 0.0], [0.50, 0.0, 0.0]])

    log_psi, params = unified.build_log_psi_slater_only_multi_k(
        FakeMol(), FakeMF(), kpts)
    evaluate = jax.jit(log_psi)
    value = evaluate(params, coords, jnp.int32(1))
    expected_phase = jnp.exp(1j * 0.4 * (coords[0, 0] + coords[1, 0]))

    assert params == {"det": {}}
    assert log_psi.has_extra_arg is True
    np.testing.assert_allclose(np.exp(np.asarray(value)), np.asarray(expected_phase))
    sign, logabs = log_psi.signed(params, coords, jnp.int32(1))
    np.testing.assert_allclose(np.asarray(sign), np.asarray(expected_phase))
    np.testing.assert_allclose(np.asarray(logabs), 0.0, atol=1e-6)
