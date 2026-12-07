"""Test Phase 3 bug fix: verify different k-points produce different energies"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import jax.numpy as jnp
from pyscf.pbc import gto, scf
from pyqmc.wf.jax.backflow import build_log_psi_backflow


def test_kpts_parameter():
    """Test that build_log_psi_backflow accepts kpts parameter"""
    import pyscf.gto as pyscf_gto
    
    # Simple PBC cell (4H chain) with uncontracted basis
    L = 7.0
    cell = gto.Cell()
    cell.atom = "H 0 0 0; H 0 0 1.4; H 0 0 2.8; H 0 0 4.2"
    cell.a = np.eye(3) * L
    cell.basis = {"H": pyscf_gto.uncontract(pyscf_gto.basis.load("sto-3g", "H"))}
    cell.cart = True
    cell.verbose = 0
    cell.build()
    
    mf = scf.RHF(cell)
    mf.kernel()
    
    # Test 1: kpts=None (Γ-point)
    log_psi_0, params_0 = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1, 
        jastrow_kwargs={"ion_cusp": None}, kpts=None
    )
    
    # Test 2: kpts with specific k-point
    k = jnp.array([0.0, 0.0, 0.1])
    log_psi_k, params_k = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=k
    )
    
    # Test coordinates
    coords = np.random.randn(4, 3) * 0.5
    
    # Evaluate
    val_0 = log_psi_0(params_0, coords)
    val_k = log_psi_k(params_k, coords)
    
    print(f"log_psi(k=0): {val_0}")
    print(f"log_psi(k={k}): {val_k}")
    print(f"Are they different? {not np.allclose(val_0, val_k)}")
    
    # They should be different (k≠0 adds phase)
    assert not np.allclose(val_0, val_k, atol=1e-6), \
        "log_psi should differ for different k-points"
    
    print("✅ PASS: kpts parameter works correctly")


if __name__ == "__main__":
    test_kpts_parameter()
