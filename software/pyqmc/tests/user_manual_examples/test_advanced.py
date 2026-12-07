"""Advanced feature tests for user manual examples.

Covers custom k-point grids, backflow wavefunction with k-points, and
GPU availability detection.  Uses synthetic/mocked data where possible.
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
    """2H chain in a cubic 7 Bohr box."""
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

def test_custom_kgrid():
    """User-defined k-points: non-uniform grid beyond make_kpts().

    Tests that PySCF's k-point machinery accepts a custom k-point array
    (not generated via make_kpts) with arbitrary fractional coordinates.
    """
    cell = _build_h_cell()

    # Define a custom, non-standard k-point grid
    custom_kpts = np.array([
        [0.0, 0.0, 0.0],   # Gamma
        [0.25, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.1, 0.2, 0.3],
    ])

    # Run KRHF with the custom k-points
    mf = scf.KRHF(cell, custom_kpts)
    mf.kernel()

    assert mf.converged, "KRHF should converge with custom k-points"
    assert np.isfinite(mf.total_energy()), "Total energy must be finite"

    n_custom = len(custom_kpts)
    assert mf.mo_coeff.shape[0] == n_custom, \
        f"mo_coeff nkpts ({mf.mo_coeff.shape[0]}) should equal custom nkpts ({n_custom})"

    # Verify each k-point's MO coefficient matrix exists
    for i in range(n_custom):
        assert np.isfinite(np.sum(mf.mo_coeff[i])), \
            f"MO coefficients should be finite at custom k-point {i}: {custom_kpts[i]}"

    print(f"  custom kpts: {custom_kpts.tolist()}")
    print(f"  energy: {mf.total_energy():.8f}")
    print("  ✅ PASS: Custom k-grid works correctly")


def test_backflow_kpoint():
    """Backflow wavefunction + k-point: smoke test.

    Verifies that build_log_psi_backflow accepts kpts and produces
    a finite, finite-differentiable wavefunction at arbitrary k-points.
    """
    from pyqmc.wf.jax.backflow import build_log_psi_backflow

    cell = _build_h_cell()
    mf = scf.RHF(cell)
    mf.kernel()

    # Build backflow wavefunction at k = 0
    log_psi_0, params_0 = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=None,
    )

    # Build backflow wavefunction at k ≠ 0
    k = jnp.array([0.0, 0.0, 0.15])
    log_psi_k, params_k = build_log_psi_backflow(
        cell, mf, n_shells=1, d_one=32, d_two=8, n_layers=1,
        jastrow_kwargs={"ion_cusp": None}, kpts=k,
    )

    coords = np.random.randn(2, 3) * 0.5

    # Evaluate
    v0 = float(log_psi_0(params_0, coords))
    vk = float(log_psi_k(params_k, coords))

    assert np.isfinite(v0), "Backflow at k=0 should be finite"
    assert np.isfinite(vk), "Backflow at k≠0 should be finite"
    assert not np.allclose(v0, vk, atol=1e-3), \
        "Different k-points should produce different backflow energies"

    # Verify differentiability (JAX should be able to compute gradients)
    grad_fn = jax.grad(lambda r: log_psi_k(params_k, r))
    grad = grad_fn(jnp.array(coords, dtype=jnp.float64))
    assert jnp.all(jnp.isfinite(grad)), "Gradients should be finite"

    print(f"  log_psi(k=0): {v0:.6f}")
    print(f"  log_psi(k={[0,0,0.15]}): {vk:.6f}")
    print(f"  grad norm: {jnp.linalg.norm(grad):.6f}")
    print("  ✅ PASS: Backflow + k-point works correctly")


def test_gpu_acceleration():
    """JAX GPU detection: verify device availability.

    Checks whether JAX can detect a GPU backend.  Skips if no GPU is
    available (common on CPU-only HPC nodes).
    """
    devices = jax.devices()
    backends = {d.platform for d in devices}
    has_gpu = "gpu" in backends

    print(f"  JAX devices: {[str(d) for d in devices]}")
    print(f"  Backends: {backends}")
    print(f"  GPU available: {has_gpu}")

    if not has_gpu:
        pytest.skip("No GPU detected; skipping GPU acceleration test")

    # If GPU is available, run a small computation and verify it completes
    x = jnp.ones((16, 16), dtype=jnp.complex128)
    result = jnp.linalg.eigvals(x + 1j * jnp.eye(16))
    assert jnp.all(jnp.isfinite(jnp.real(result))), \
        "GPU eigenvalue computation should produce finite results"

    print(f"  eigenvalues computed on GPU, max |λ| = {jnp.max(jnp.abs(result)):.4f}")
    print("  ✅ PASS: GPU acceleration verified")