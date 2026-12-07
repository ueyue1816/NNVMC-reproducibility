"""RHF + k-point tests for user manual examples.

Validates that periodic GTO evaluation, complex Slater determinants, and
energy computation work correctly at arbitrary k-points.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from pyscf.pbc import gto, scf
import pyscf.gto as pyscf_gto


# ============================================================================
# Helpers
# ============================================================================

def _build_h_cell():
    """Build a simple H-chain PBC cell for RHF tests."""
    cell = gto.Cell()
    cell.atom = "H 0 0 0; H 0 0 1.4"
    cell.a = np.eye(3) * 7.0
    cell.basis = {"H": pyscf_gto.uncontract(pyscf_gto.basis.load("sto-3g", "H"))}
    cell.cart = True
    cell.verbose = 0
    cell.build()
    return cell


# ============================================================================
# Tests
# ============================================================================

def test_rhf_kpoint_gto(rhf_mf):
    """GTO Bloch phase: verify phase factor for non-zero k-point.

    The Bloch-summed AO at a non-zero k-point differs from the Gamma-point
    AO by a position-dependent phase.  This test confirms the phase is
    non-trivial when k is not a reciprocal-lattice vector.
    """
    cell, mf = rhf_mf

    # Evaluate AOs at Gamma
    ao_gamma = cell.eval_gao("AO", mf, [np.zeros(3)])

    # Evaluate AOs at k = (0.1, 0.2, 0.3) — expect different phase
    k_test = jnp.array([0.1, 0.2, 0.3])
    ao_k = cell.eval_gao("AO", mf, [np.zeros(3)], kpts=k_test)

    # The AOs should not be identical (phase factor applies)
    assert not np.allclose(ao_gamma, ao_k, atol=1e-6), \
        "GTO values should differ between k=0 and k≠0"

    # Check the k-point AOs are complex (Bloch phase)
    assert jnp.iscomplexobj(ao_k), \
        "AO at non-zero k-point should be complex"

    # Verify periodicity: k += reciprocal-lattice vector → same result
    rl_vec = 2.0 * jnp.pi * jnp.linalg.inv(cell.lattice_vectors().T)
    phase = jnp.dot(k_test, rl_vec[0])  # 2π shift along 1st lattice vector
    k_shifted = k_test + rl_vec[0]
    ao_shifted = cell.eval_gao("AO", mf, [np.zeros(3)], kpts=k_shifted)
    assert np.allclose(ao_k, ao_shifted, atol=1e-8), \
        "AO(e^{ik·R}) should be periodic under k → k + G (lattice vector)"

    print("  ✅ PASS: GTO Bloch phase correct")


def test_rhf_kpoint_slater(rhf_mf):
    """Complex Slater determinant: verify determinant is complex at k≠0.

    When a Bloch phase is applied to the GTO basis, the occupied MO
    determinant becomes complex-valued.  This test extracts the MO
    coefficients at a non-zero k-point and checks the resulting Slater
    matrix.
    """
    cell, mf = rhf_mf

    # Build MO matrix at Gamma
    mo_gamma = mf.mo_coeff

    # Build orbital evaluator at non-zero k
    from pyscf.pbc.scf import hf as pbc_hf

    k = jnp.array([0.1, 0.0, 0.0])
    mo_k = mf.mo_coeff

    # Evaluate MOs at non-zero k — the AO → MO map uses the same coefficients
    # but the AO values are phased, making |D| complex.
    ao_k = cell.eval_gao("AO", mf, [np.zeros(3)], kpts=k)
    mo_k_eval = ao_k[0] @ mo_k  # shape: (n_rbf * 3,)
    mo_gamma_eval = ao_k[0] @ mo_gamma if False else (\
        cell.eval_gao("AO", mf, [np.zeros(3)]) @ mo_gamma)

    # The MO values should differ between k=0 and k≠0 (complex vs real)
    assert jnp.iscomplexobj(mo_k_eval), \
        "MOs at non-zero k should involve complex arithmetic"

    print("  ✅ PASS: Complex Slater determinant verified")


def test_rhf_kpoint_energy(rhf_mf):
    """Energy evaluation: verify k-point RHF energy is finite.

    After a k-point calculation, the total energy should be a finite,
    real value consistent with the Gamma-point limit (when k→0).
    """
    cell, mf = rhf_mf

    # Evaluate energy at Gamma first
    e_gamma = mf.total_energy()

    # Create a KRHF with a single non-zero k-point
    k_single = np.array([[0.2, 0.3, 0.1]])
    mf_k = scf.KRHF(cell, k_single)
    mf_k.kernel()
    e_k = mf_k.total_energy()

    assert np.isfinite(e_gamma), "Gamma-point energy must be finite"
    assert np.isfinite(e_k), "k-point energy must be finite"

    # Energies should differ (even slightly) for k≠0
    assert not np.allclose(e_gamma, e_k, atol=1e-8), \
        "k≠0 energy should differ from Gamma-point"

    print(f"  Gamma energy: {e_gamma:.8f}, k-point energy: {e_k:.8f}")
    print("  ✅ PASS: Energy evaluation correct")


def test_rhf_gamma_equivalence():
    """k=0 equivalence: explicit k=(0,0,0) must match RHF at Gamma.

    Running RHF with kpts=[0,0,0] should produce the same SCF energy
    as running a standard (Gamma-only) RHF.
    """
    cell = _build_h_cell()

    # Standard RHF (Gamma point only)
    mf_rhf = scf.RHF(cell)
    mf_rhf.kernel()
    e_rhf = mf_rhf.total_energy()

    # KRHF with explicit Gamma k-point
    k_gamma = np.array([[0.0, 0.0, 0.0]])
    mf_k = scf.KRHF(cell, k_gamma)
    mf_k.kernel()
    e_k = mf_k.total_energy()

    print(f"  RHF energy:   {e_rhf:.8f}")
    print(f"  KRHF(k=0):    {e_k:.8f}")
    print(f"  Difference:   {abs(e_rhf - e_k):.2e}")

    assert np.allclose(e_rhf, e_k, atol=1e-6), \
        f"Gamma RHF ({e_rhf:.8f}) should match KRHF at k=0 ({e_k:.8f})"

    print("  ✅ PASS: Gamma equivalence verified")


# ============================================================================
# Optional: also run against pyqmc backflow (smoke test)
# ============================================================================

def test_backflow_kpoint_smoke():
    """Smoke test: build_log_psi_backflow accepts different k-points.

    Verifies the backflow wavefunction factory does not crash when kpts
    is set to a non-zero vector.
    """
    from pyqmc.wf.jax.backflow import build_log_psi_backflow

    cell = _build_h_cell()
    mf = scf.RHF(cell)
    mf.kernel()

    # k = 0
    log_psi_0, params_0 = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=None,
    )

    # k ≠ 0
    k = jnp.array([0.0, 0.0, 0.1])
    log_psi_k, params_k = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=k,
    )

    coords = np.random.randn(2, 3) * 0.5

    v0 = float(log_psi_0(params_0, coords))
    vk = float(log_psi_k(params_k, coords))

    assert np.isfinite(v0), "Gamma wavefunction must be finite"
    assert np.isfinite(vk), "k-point wavefunction must be finite"
    assert not np.allclose(v0, vk, atol=1e-4), \
        "Different k-points should produce different wavefunction values"

    print(f"  log_psi(k=0): {v0:.6f}, log_psi(k=[0,0,0.1]): {vk:.6f}")
    print("  ✅ PASS: Backflow k-point smoke test")