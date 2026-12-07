"""Unit test: CASINO cusp correction on frozen GTO orbitals (x64, CPU).

Checks the two correctness properties the whole approach hinges on:
  (1) OUTSIDE r_c: cusp-corrected MO == plain GTO MO (normalization consistent).
  (2) r -> 0:      d log|phi_tilde|/dr -> -Z  (exact Kato nuclear cusp).
Run: JAX_PLATFORMS=cpu python tests/unit/test_cusp_orbital.py
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import pyscf.gto

from pyqmc.wf.jax import gto as gto_mod
from pyqmc.wf.jax import cusp_orbital as cusp_mod


def _build():
    # single carbon atom, all-electron, uncontracted cartesian (folx GTO reqs)
    mol = pyscf.gto.Mole(atom="C 0 0 0", basis="unc-sto-3g", cart=True, spin=2)
    mol.build()
    mf = mol.RHF() if mol.spin == 0 else mol.ROHF()
    mf.kernel()
    nup = int(mol.nelec[0])
    gto_1e, _, _ = gto_mod.create_gto_evaluator(mol, nimages=0)
    gto_ne = jax.vmap(gto_1e, in_axes=0, out_axes=0)
    mo = np.asarray(mf.mo_coeff)[:, :nup]
    c = cusp_mod.compute_cusp_constants(mol, mo, gto_ne, r_cusp_scale=1.0)
    c = {k: jnp.asarray(v) for k, v in c.items()}
    return mol, gto_ne, jnp.asarray(mo), c, nup


def test_outside_rc_matches_gto():
    """OUTSIDE r_c the correction is exactly 0 -> corrected MO == GTO MO."""
    mol, gto_ne, mo, c, nup = _build()
    Z = float(mol.atom_charges()[0]); r_c = min(1.0 / Z, 0.5)
    # points on +z axis well outside r_c
    r = np.linspace(r_c + 0.05, 3.0, 40)
    xyz = jnp.asarray(np.stack([np.zeros_like(r), np.zeros_like(r), r], axis=1))
    aos = gto_ne(xyz)
    r_en = jnp.linalg.norm(xyz[:, None, :] - jnp.asarray(mol.atom_coords())[None], axis=-1)
    shift = cusp_mod.init_cusp_shift(mol.natm, nup)
    corr = cusp_mod.eval_cusp_correction(aos, r_en, c, shift)
    err = float(jnp.max(jnp.abs(corr)))
    print(f"[outside r_c] max |correction| = {err:.2e}  (expect ~0)")
    assert err < 1e-10, f"correction nonzero outside r_c: {err}"


def test_kato_slope_at_nucleus():
    """d log|phi_tilde|/dr -> -Z as r->0 for the corrected 1s-dominant MO."""
    mol, gto_ne, mo, c, nup = _build()
    Z = float(mol.atom_charges()[0])
    shift = cusp_mod.init_cusp_shift(mol.natm, nup)

    def mo0_corrected(rz):
        xyz = jnp.array([[0.0, 0.0, rz]])
        aos = gto_ne(xyz)
        r_en = jnp.linalg.norm(
            xyz[:, None, :] - jnp.asarray(mol.atom_coords())[None], axis=-1)
        mos = aos @ mo + cusp_mod.eval_cusp_correction(aos, r_en, c, shift)
        return mos[0, 0]                       # 1s-dominant MO (lowest)

    r0 = 1e-4
    val = mo0_corrected(r0)
    dval = jax.grad(lambda rz: jnp.abs(mo0_corrected(rz)))(r0)
    slope = float(dval / jnp.abs(val))
    print(f"[Kato] d log|phi|/dr at r={r0} = {slope:.4f}  (expect -Z = {-Z})")
    assert abs(slope + Z) < 0.15 * Z, f"Kato slope {slope} != -Z {-Z}"


if __name__ == "__main__":
    test_outside_rc_matches_gto()
    test_kato_slope_at_nucleus()
    print("\nALL CUSP UNIT TESTS PASSED")
