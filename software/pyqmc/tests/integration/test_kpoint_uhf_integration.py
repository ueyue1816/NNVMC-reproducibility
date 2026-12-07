"""Comprehensive K-point + UHF integration tests

Tests both K-point functionality and UHF support in a single suite.
Each test is independent and focuses on a specific scenario.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import jax.numpy as jnp
import pytest
from pyscf.pbc import gto, scf
import pyscf.gto as pyscf_gto


def build_test_cell(atom_string, L=7.0):
    """Build a test PBC cell with uncontracted basis"""
    cell = gto.Cell()
    cell.atom = atom_string
    cell.a = np.eye(3) * L
    cell.basis = {"H": pyscf_gto.uncontract(pyscf_gto.basis.load("sto-3g", "H"))}
    cell.cart = True
    cell.verbose = 0
    cell.build()
    return cell


# ============================================================================
# K-point Tests (RHF baseline)
# ============================================================================

def test_kpoint_gamma_vs_explicit_zero():
    """Test that kpts=None and kpts=[0,0,0] give same result"""
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    
    cell = build_test_cell("H 0 0 0; H 0 0 1.4")
    mf = scf.RHF(cell)
    mf.kernel()
    
    # kpts=None (Γ-point)
    log_psi_none, params_none = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=None
    )
    
    # kpts=[0,0,0] (explicit Γ)
    log_psi_zero, params_zero = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=jnp.array([0.0, 0.0, 0.0])
    )
    
    coords = np.random.randn(2, 3) * 0.5
    val_none = log_psi_none(params_none, coords)
    val_zero = log_psi_zero(params_zero, coords)
    
    print(f"  kpts=None: {val_none}")
    print(f"  kpts=[0,0,0]: {val_zero}")
    print(f"  Difference: {abs(val_none - val_zero)}")
    
    assert np.allclose(val_none, val_zero, atol=1e-5), \
        "Γ-point should be same for kpts=None and kpts=[0,0,0]"
    
    print("  ✅ PASS")


def test_kpoint_different_k_different_wavefunction():
    """Test that different k-points produce different wavefunctions"""
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    
    cell = build_test_cell("H 0 0 0; H 0 0 1.4; H 0 0 2.8; H 0 0 4.2")
    mf = scf.RHF(cell)
    mf.kernel()
    
    # k1 = Γ-point
    log_psi_k1, params_k1 = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=None
    )
    
    # k2 ≠ 0
    k2 = jnp.array([0.0, 0.0, 0.1])
    log_psi_k2, params_k2 = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=k2
    )
    
    # k3 ≠ k2
    k3 = jnp.array([0.0, 0.0, 0.2])
    log_psi_k3, params_k3 = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=k3
    )
    
    coords = np.random.randn(4, 3) * 0.5
    
    val_k1 = log_psi_k1(params_k1, coords)
    val_k2 = log_psi_k2(params_k2, coords)
    val_k3 = log_psi_k3(params_k3, coords)
    
    print(f"  log_psi(k=0): {val_k1}")
    print(f"  log_psi(k=[0,0,0.1]): {val_k2}")
    print(f"  log_psi(k=[0,0,0.2]): {val_k3}")
    print(f"  |k1-k2|: {abs(val_k1 - val_k2)}")
    print(f"  |k2-k3|: {abs(val_k2 - val_k3)}")
    
    # Different k should give different wavefunction
    assert not np.allclose(val_k1, val_k2, atol=1e-3), \
        "k=0 and k≠0 should produce different wavefunctions"
    assert not np.allclose(val_k2, val_k3, atol=1e-3), \
        "Different k≠0 should produce different wavefunctions"
    
    print("  ✅ PASS")


def test_kpoint_complex_output():
    """Test that k≠0 uses complex Slater determinant internally"""
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    from pyqmc.wf.jax.slater import create_slater_logdet
    
    cell = build_test_cell("H 0 0 0; H 0 0 1.4")
    mf = scf.RHF(cell)
    mf.kernel()
    
    # Test Slater determinant directly
    k = jnp.array([0.1, 0.0, 0.0])
    logdet, det_params = create_slater_logdet(cell, mf, kpts=k)
    
    coords = np.random.randn(2, 3) * 0.5
    det_val = logdet(det_params, coords)
    
    print(f"  Slater log|det| value: {det_val}")
    print(f"  Slater dtype: {det_val.dtype}")
    print(f"  Is complex: {jnp.iscomplexobj(det_val)}")
    
    # For k≠0, Slater determinant should use complex arithmetic
    assert jnp.iscomplexobj(det_val), "k≠0 Slater should be complex type"
    
    # Note: log|ψ| from full wavefunction can be real even if ψ is complex
    # This is expected behavior - we only need log|det(M)| for VMC
    
    print("  ✅ PASS")


# ============================================================================
# UHF Tests
# ============================================================================

def test_uhf_basic_h2_triplet():
    """Test UHF with H2 triplet (nup=2, ndn=0) - extreme spin polarization"""
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    
    cell = gto.Cell()
    cell.atom = "H 0 0 0; H 0 0 1.4"
    cell.a = np.eye(3) * 7.0
    cell.basis = {"H": pyscf_gto.uncontract(pyscf_gto.basis.load("sto-3g", "H"))}
    cell.cart = True
    cell.spin = 2  # Two unpaired electrons
    cell.verbose = 0
    cell.build()
    
    mf = scf.UHF(cell)
    mf.kernel()
    
    print(f"  UHF converged: {mf.converged}")
    print(f"  mo_coeff shape: {mf.mo_coeff.shape}")
    print(f"  (spin, nbasis, norb) = {mf.mo_coeff.shape}")
    
    # Should not crash with ndn=0
    log_psi, params = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=None
    )
    
    coords = np.random.randn(2, 3) * 0.5
    val = log_psi(params, coords)
    
    print(f"  log_psi: {val}")
    print(f"  Is finite: {jnp.isfinite(val)}")
    
    assert jnp.isfinite(val), "UHF triplet should produce finite wavefunction"
    
    print("  ✅ PASS")


def test_uhf_vs_rhf_closed_shell():
    """Test that UHF reduces to RHF for closed-shell system"""
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    
    cell = build_test_cell("H 0 0 0; H 0 0 1.4")
    
    # RHF
    mf_rhf = scf.RHF(cell)
    mf_rhf.kernel()
    
    # UHF (should converge to RHF for closed shell)
    mf_uhf = scf.UHF(cell)
    mf_uhf.kernel()
    
    print(f"  RHF energy: {mf_rhf.e_tot}")
    print(f"  UHF energy: {mf_uhf.e_tot}")
    print(f"  Energy difference: {abs(mf_rhf.e_tot - mf_uhf.e_tot)}")
    
    # Build wavefunctions
    log_psi_rhf, params_rhf = build_log_psi_backflow(
        cell, mf_rhf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=None
    )
    
    log_psi_uhf, params_uhf = build_log_psi_backflow(
        cell, mf_uhf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=None
    )
    
    coords = np.random.randn(2, 3) * 0.5
    val_rhf = log_psi_rhf(params_rhf, coords)
    val_uhf = log_psi_uhf(params_uhf, coords)
    
    print(f"  log_psi(RHF): {val_rhf}")
    print(f"  log_psi(UHF): {val_uhf}")
    print(f"  Difference: {abs(val_rhf - val_uhf)}")
    
    # Should be close (within numerical tolerance)
    assert np.allclose(val_rhf, val_uhf, atol=1e-1), \
        "UHF should match RHF for closed-shell system"
    
    print("  ✅ PASS")


def test_uhf_open_shell_li_doublet():
    """Test UHF with H3 chain (nup=2, ndn=1) - simple open-shell"""
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    
    cell = gto.Cell()
    cell.atom = "H 0 0 0; H 0 0 1.4; H 0 0 2.8"
    cell.a = np.eye(3) * 8.0
    cell.basis = {"H": pyscf_gto.uncontract(pyscf_gto.basis.load("sto-3g", "H"))}
    cell.cart = True
    cell.spin = 1  # One unpaired electron
    cell.verbose = 0
    cell.build()
    
    mf = scf.UHF(cell)
    mf.kernel()
    
    print(f"  UHF converged: {mf.converged}")
    print(f"  (nup, ndn) = {cell.nelec}")
    print(f"  mo_coeff shape: {mf.mo_coeff.shape}")
    
    log_psi, params = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=None
    )
    
    # Test 3 random configs
    for i in range(3):
        coords = np.random.randn(3, 3) * 0.5
        val = log_psi(params, coords)
        
        print(f"  log_psi (config {i}): {val}")
        assert jnp.isfinite(val), f"Config {i} should produce finite wavefunction"
    
    print(f"  ✅ PASS")


# ============================================================================
# K-point + UHF Combined Tests
# ============================================================================

def test_kpoint_uhf_combination():
    """Test K-point with UHF (both features together)"""
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    
    cell = gto.Cell()
    cell.atom = "H 0 0 0; H 0 0 1.4; H 0 0 2.8"
    cell.a = np.eye(3) * 7.0
    cell.basis = {"H": pyscf_gto.uncontract(pyscf_gto.basis.load("sto-3g", "H"))}
    cell.cart = True
    cell.spin = 1  # One unpaired electron
    cell.verbose = 0
    cell.build()
    
    mf = scf.UHF(cell)
    mf.kernel()
    
    print(f"  UHF converged: {mf.converged}")
    print(f"  (nup, ndn) = {cell.nelec}")
    
    # Test multiple k-points with UHF
    kpts = [None, jnp.array([0.0, 0.0, 0.1]), jnp.array([0.0, 0.0, 0.2])]
    vals = []
    
    for i, k in enumerate(kpts):
        log_psi, params = build_log_psi_backflow(
            cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
            jastrow_kwargs={"ion_cusp": None}, kpts=k
        )
        
        coords = np.random.randn(3, 3) * 0.5
        val = log_psi(params, coords)
        vals.append(val)
        
        print(f"  k={k}: log_psi={val}, finite={jnp.isfinite(val)}")
        
        assert jnp.isfinite(val), f"k-point {i} with UHF should be finite"
    
    # Different k should give different values
    assert not np.allclose(vals[0], vals[1], atol=1e-3), \
        "Different k-points should give different values with UHF"
    
    print("  ✅ PASS")


# ============================================================================
# Main Test Runner
# ============================================================================

def run_all_tests():
    """Run all tests with clear output"""
    tests = [
        ("K-point: Γ-point consistency", test_kpoint_gamma_vs_explicit_zero),
        ("K-point: Different k different ψ", test_kpoint_different_k_different_wavefunction),
        ("K-point: Complex Slater for k≠0", test_kpoint_complex_output),
        ("UHF: H2 triplet (ndn=0)", test_uhf_basic_h2_triplet),
        ("UHF: Closed-shell vs RHF", test_uhf_vs_rhf_closed_shell),
        ("UHF: H3 chain (open-shell)", test_uhf_open_shell_li_doublet),
        ("K-point + UHF: Combined", test_kpoint_uhf_combination),
    ]
    
    print("\n" + "="*70)
    print("K-point + UHF Integration Test Suite")
    print("="*70 + "\n")
    
    passed = 0
    failed = 0
    errors = []
    
    for name, test_func in tests:
        print(f"[{passed+failed+1}/{len(tests)}] {name}")
        try:
            test_func()
            passed += 1
            print()
        except Exception as e:
            failed += 1
            errors.append((name, str(e)))
            print(f"  ❌ FAILED: {e}\n")
    
    print("="*70)
    print(f"Results: {passed}/{len(tests)} passed, {failed}/{len(tests)} failed")
    print("="*70)
    
    if failed > 0:
        print("\nFailed tests:")
        for name, error in errors:
            print(f"  - {name}")
            print(f"    {error}")
    else:
        print("\n🎉 All tests passed!")
    
    return failed == 0


if __name__ == "__main__":
    import sys
    success = run_all_tests()
    sys.exit(0 if success else 1)
