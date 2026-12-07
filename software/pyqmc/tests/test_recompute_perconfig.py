"""Regression test locking the per-config orbital bug (job 69975).

ROOT CAUSE (fixed): NNSlaterJastrow.recompute froze the Slater orbitals to
config-0 electron-0 and broadcast them across every config, because the
Gamma-PBC evaluator returns aos FLATTENED as (1, nconf*nelec, nao) and the old
code sliced aos[:, 0:1, :] (flat index 0 = config 0) instead of reshaping to
(1, nconf, nelec, nao) and slicing the electron axis.

SYMPTOM (job 69975): logdet_up - log|g0| was CONSTANT (-1.683042) across all
configs = log|phi(r0[0])|, while the true per-config phi ranges ~-0.3..-0.05.

This test builds the SAME 2-H gth-szv Gamma cell as job 69975, places each
config's spin-up electron at a DIFFERENT position, and asserts that the
per-config orbital residual  logdet_up - log|g|  VARIES across configs.

  * FIXED code: residual = log|phi(r0_c)| -> varies (std >> 0)   => PASS
  * OLD  code:  residual = log|phi(r0[0])| -> frozen constant     => FAIL

Requires pyscf + jax + flax (deepqmc env). CPU-only is fine.
"""

import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("pyscf")

import jax
import jax.numpy as jnp

EXAMPLES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"
)
H5_FILE = os.path.join(EXAMPLES, "h2chain_mf.h5")


def _build_wf(hidden=(16, 16), n_shells=2, seed=0):
    """Build the real 2-H gth-szv Gamma NNSlaterJastrow (matches job 69975)."""
    import h5py
    from pyscf.pbc import gto, scf
    from pyqmc.wf.nn_slater_jastrow import NNSlaterJastrow
    from pyqmc.wf.nn_models import FNNModel, init_fnn
    from pyqmc.wf.periodic_features import (
        reciprocal_lattice_shells,
        periodic_features,
    )

    with h5py.File(H5_FILE, "r") as f:
        lat = f["lattice_vectors"][:]
        ac = f["atom_coords"][:]
        moc = f["mo_coeff"][:]
        moe = f["mo_energy"][:]
        moo = f["mo_occ"][:]

    cell = gto.Cell()
    cell.atom = [["H", ac[0]], ["H", ac[1]]]
    cell.a = lat
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pade"
    cell.unit = "B"
    cell.verbose = 0
    cell.build()

    mf = scf.RHF(cell)
    mf.mo_coeff = moc
    mf.mo_energy = moe
    mf.mo_occ = moo

    lat_j = jnp.array(lat, dtype=jnp.float32)
    model = FNNModel(hidden_dims=hidden)
    Gv = reciprocal_lattice_shells(lat_j, n_shells=n_shells)
    feat = periodic_features(
        jnp.array(ac[0], dtype=jnp.float32), lat_j, n_shells=n_shells, G_vecs=Gv
    )
    params = init_fnn(model, feat, jax.random.PRNGKey(seed))
    wf = NNSlaterJastrow(cell, mf, params, model, lat_j, n_shells=n_shells)
    return wf, cell


class _Configs:
    """Minimal PyQMC Configs-like wrapper exposing .configs."""

    def __init__(self, configs):
        self.configs = configs


@pytest.mark.skipif(not os.path.exists(H5_FILE), reason="h2chain_mf.h5 missing")
def test_recompute_orbitals_are_per_config():
    """logdet_up - log|g| must VARY per config (frozen => bug of job 69975).

    Each config places spin-up electron 0 at a distinct position, so the true
    orbital phi(r0_c) -- and hence logdet_up after removing the g=1+f_NN factor
    -- must differ across configs. The OLD frozen code yields a CONSTANT
    residual; the FIXED code yields a varying one.
    """
    wf, cell = _build_wf()
    nconf = 5

    # Distinct spin-up (electron 0) positions per config; spin-dn fixed-ish.
    rng = np.random.default_rng(69975)
    coords = np.zeros((nconf, sum(cell.nelec), 3), dtype=np.float32)
    for c in range(nconf):
        coords[c, 0, :] = np.array([0.1 + 0.7 * c, 0.2 + 0.3 * c, 0.05 * c])
        coords[c, 1, :] = np.array([2.0, 2.0, 2.0]) + 0.01 * c  # dn electron
    configs = _Configs(coords)

    wf.recompute(configs)

    logdet_up = np.asarray(wf._dets[0][1]).reshape(-1)  # (nconf,)
    assert logdet_up.shape == (nconf,), f"unexpected logdet shape {logdet_up.shape}"

    # Remove the g = 1 + f_NN(r0_c) factor to isolate log|phi(r0_c)|.
    # For the 1x1 spin-up block, logdet_up = log|phi(r0_c) * g_c|, so
    # residual_c = logdet_up_c - log|g_c| = log|phi(r0_c)|.
    g = wf._fnn_correction_single(coords[:, 0, :])  # (nconf,)
    residual = logdet_up - np.log(np.abs(g))

    # FIXED: residual varies with r0_c. OLD (frozen): residual constant.
    spread = float(np.std(residual))
    assert spread > 1e-3, (
        "logdet_up residual is FROZEN across configs (job-69975 bug): "
        f"residual={residual}, std={spread:.3e}. Orbitals are not per-config."
    )

    # Sanity: the per-config orbital values themselves must differ.
    assert np.ptp(residual) > 1e-2, (
        f"orbital residual range too small: ptp={np.ptp(residual):.3e}"
    )


@pytest.mark.skipif(not os.path.exists(H5_FILE), reason="h2chain_mf.h5 missing")
def test_recompute_matches_direct_orbital_eval():
    """logdet_up residual must equal log|phi(r0_c)| from a direct MO eval.

    This pins the fix to the correct per-config orbital, not merely 'varies'.
    """
    wf, cell = _build_wf()
    nconf = 4
    coords = np.zeros((nconf, sum(cell.nelec), 3), dtype=np.float32)
    for c in range(nconf):
        coords[c, 0, :] = np.array([0.3 + 0.5 * c, 0.1 + 0.2 * c, 0.02 * c])
        coords[c, 1, :] = np.array([2.0, 2.0, 2.0]) + 0.01 * c
    configs = _Configs(coords)

    wf.recompute(configs)
    logdet_up = np.asarray(wf._dets[0][1]).reshape(-1)
    g = wf._fnn_correction_single(coords[:, 0, :])
    residual = logdet_up - np.log(np.abs(g))

    # Direct per-config orbital: reshape aos to (1,nconf,nelec,nao), slice e0.
    aos = np.asarray(wf.orbitals.aos(wf._gtoval, configs))
    ne = sum(cell.nelec)
    av = aos.reshape(-1, nconf, ne, aos.shape[-1])
    mo = np.asarray(wf.orbitals.mos(av[:, :, 0:1, :], 0))  # (nconf,1,1)
    phi = mo[:, 0, 0]
    expected = np.log(np.abs(phi))

    assert np.allclose(residual, expected, atol=1e-5), (
        f"residual {residual} != direct log|phi| {expected}"
    )

