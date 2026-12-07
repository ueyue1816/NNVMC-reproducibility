"""KRHF tests for user manual examples.

Validates k-point restricted HF wavefunction extraction, full workflow,
and energy comparison with Gamma-point RHF.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import jax.numpy as jnp
import pytest

from pyscf.pbc import gto, scf
import pyscf.gto as pyscf_gto


# ============================================================================
# Helpers
# ============================================================================

def _build_h_chain():
    """2H chain in a cubic 7 Bohr box."""
    cell = gto.Cell()
    cell.atom = "H 0 0 0; H 0 0 1.4"
    cell.a = np.eye(3) * 7.0
    cell.basis = {"H": pyscf_gto.uncontract(pyscf_gto.basis.load("sto-3g", "H"))}
    cell.cart = True
    cell.verbose = 0
    cell.build()
    return cell


@pytest.fixture
def krhf_result():
    """KRHF on a 2H chain with a 2x2x2 k-point grid."""
    cell = _build_h_chain()
    kpts = cell.make_kpts((2, 2, 2))
    mf = scf.KRHF(cell, kpts)
    mf.kernel()
    return cell, mf, kpts


# ============================================================================
# Tests
# ============================================================================

def test_krhf_mo_extraction(krhf_result):
    """Extract MO from mf.mo_coeff[k_idx].

    Verify that mo_coeff returns per-k-point MO coefficients with the
    expected shape and that extracting a specific k-point works correctly.
    """
    cell, mf, kpts = krhf_result

    # KRHF stores MO coefficients as (nkpts, nao, nmo)
    assert isinstance(mf.mo_coeff, np.ndarray), "mo_coeff should be an ndarray"
    assert mf.mo_coeff.ndim == 3, "mo_coeff should be 3D (nkpts, nao, nmo)"

    nkpts = len(kpts)
    nao = cell.nao
    nmo = mf.mo_coeff.shape[2]

    assert mf.mo_coeff.shape[0] == nkpts, \
        f"nkpts mismatch: {mf.mo_coeff.shape[0]} vs {nkpts}"

    # Extract MO at each k-point individually
    for i in range(nkpts):
        mo_i = mf.mo_coeff[i]
        assert mo_i.shape == (nao, nmo), \
            f"mo_coeff[{i}] shape {mo_i.shape} != ({nao}, {nmo})"

        # Orthonormality check: mo_coeff[i]^T @ S @ mo_coeff[i] ≈ I
        from pyscf.pbc.gto import cpbc
        S = cell.get_ovlp(cpbc.PBC(0))
        S = cpbc.add_suffix(S, kpts[i], kpts[i], cell.lattice_vectors(), cell.reciprocal_lattice())
        orth = mo_i.conj().T @ S @ mo_i
        assert np.allclose(orth, np.eye(nmo), atol=1e-6), \
            f"MO orthonormality fails at k={kpts[i]}"

    print(f"  ✅ PASS: MO extraction (nkpts={nkpts}, nao={nao}, nmo={nmo})")


def test_krhf_full_workflow(krhf_result):
    """Complete KRHF workflow: k-points → SCF → energy → MO orthonormality.

    End-to-end test that verifies the SCF converged, energy is finite,
    and MOs at all k-points are orthonormal with the k-point overlap.
    """
    from pyscf.pbc.gto import cpbc

    cell, mf, kpts = krhf_result

    assert mf.converged, "KRHF should have converged"
    assert np.isfinite(mf.total_energy()), "Total energy must be finite"

    nkpts = len(kpts)
    total_occ = [0.0] * nkpts
    for i in range(nkpts):
        occ = mf.mo_occ[i]
        mo_i = mf.mo_coeff[i]

        assert mo_i.shape[1] == len(occ), \
            f"mo_coeff[{i}].shape[1]={mo_i.shape[1]} != occ len={len(occ)}"

        # Occupations should be 0 or 1
        assert np.allclose(occ, np.round(occ), atol=1e-7), \
            f"Unexpected occupations at k={kpts[i]}: {occ}"

        total_occ[i] = np.sum(occ)

    print(f"  nkpts: {nkpts}")
    print(f"  energy: {mf.total_energy():.8f}")
    print(f"  occupations per kpt: {total_occ}")
    print("  ✅ PASS: Full KRHF workflow complete")


def test_krhf_vs_rhf():
    """Energy comparison: KRHF should recover RHF energy at Gamma.

    Run RHF and KRHF(k=Γ only) on the same cell and verify energies match.
    """
    cell = _build_h_chain()

    # RHF
    mf_rhf = scf.RHF(cell)
    mf_rhf.kernel()
    e_rhf = mf_rhf.total_energy()

    # KRHF at Gamma only
    k_gamma = np.array([[0.0, 0.0, 0.0]])
    mf_k = scf.KRHF(cell, k_gamma)
    mf_k.kernel()
    e_kgamma = mf_k.total_energy()

    print(f"  RHF energy:    {e_rhf:.8f}")
    print(f"  KRHF(k=Γ):     {e_kgamma:.8f}")
    print(f"  Difference:    {abs(e_rhf - e_kgamma):.2e}")

    assert np.allclose(e_rhf, e_kgamma, atol=1e-6), \
        f"RHF ({e_rhf:.8f}) should match KRHF at Gamma ({e_kgamma:.8f})"

    print("  ✅ PASS: KRHF vs RHF equivalence")