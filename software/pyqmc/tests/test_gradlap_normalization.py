"""RED->GREEN test locking the val_ratio normalization in
NNSlaterJastrow.gradient_laplacian (nn_slater_jastrow.py lines 459-467).

WHAT THE FIX DOES
-----------------
gradient_laplacian divides grad_logdet / lap_logdet by

    val_ratio = einsum('ci,ci->c', mo_val*g, inv_col)

matching PyQMC's Slater.gradient_laplacian (slater.py:426 `ratios = ratios/ratios[:1]`).
This cancels inverse-matrix error: `self._inverse[s]` is built during recompute from
`_gtoval` MOs, but gradient_laplacian evaluates MOs via `_gtoval_deriv2[0]` (a DIFFERENT
GTO evaluator) and additionally clips the inverse to +/-1e8 (P0-B). So the stored inverse
is NOT the exact inverse of the deriv2-evaluated `mo_val*g`, hence val_ratio != 1, and
without the division the Laplacian is wrong. Cluster diagnostic job 69961 confirmed:
without normalization the Laplacian differed from the correct reference by up to 1317 Ha;
with it, agreement was 4.4e-16.

WHY THE OLD MOCK TESTS MISSED IT
--------------------------------
test_nn_slater_jastrow.py's mocks returned fresh randoms per call (never asserting exact
kinetic values), and test_kinetic_convention.py uses ONE self-consistent analytic evaluator
so recompute and gradient_laplacian see the SAME MOs -> val_ratio ~= 1 by construction, so
dividing by ~1 is a no-op there. Neither test ever engineered val_ratio != 1 with a KNOWN
expected normalized result.

HOW THIS TEST ENGINEERS val_ratio != 1
--------------------------------------
1-up/1-dn, nmo=1 system so everything is a hand-computable scalar. The mock orbital
evaluator deliberately returns DIFFERENT values on the two code paths:
  * recompute path  (_gtoval, value call):    phi_recompute = 2.0  -> inverse = 1/2.0 = 0.5
  * grad_lap path   (_gtoval_deriv2):          value plane phi_gl = 3.0, laplacian plane = 5.0
FNN params are zeroed so g == 1 exactly and all product-rule cross terms vanish. Then:
  val_ratio      = phi_gl * inv       = 3.0 * 0.5 = 1.5   (!= 1, the whole point)
  lap_raw        = lap_phi * inv      = 5.0 * 0.5 = 2.5   (WRONG, un-normalized)
  lap_normalized = lap_raw / val_ratio= 2.5 / 1.5 = 5/3  = 1.666667  (CORRECT)
The correct answer equals PyQMC's exact ratio  lap_phi / phi_gl = 5.0/3.0 = 1.666667.

The test asserts the returned lap == 5/3 (normalized) and explicitly asserts it is NOT 2.5
(un-normalized), so commenting out the 4 normalization lines makes it FAIL (RED).
"""

import numpy as np
import jax
from unittest.mock import MagicMock, patch


# Hand-computable scalar constants (see module docstring).
PHI_RECOMPUTE = 2.0   # value returned by the _gtoval (recompute) path
PHI_GL = 3.0          # value plane returned by the _gtoval_deriv2 path
LAP_PHI = 5.0         # laplacian plane returned by the _gtoval_deriv2 path

INV = 1.0 / PHI_RECOMPUTE                 # 0.5   (g == 1 so mo_nn == mo)
VAL_RATIO = PHI_GL * INV                  # 1.5   != 1  <-- engineered mismatch
LAP_UNNORMALIZED = LAP_PHI * INV          # 2.5   (buggy answer)
LAP_NORMALIZED = LAP_UNNORMALIZED / VAL_RATIO   # 5/3 = 1.666667 (correct)


class _Electron:
    """Minimal Electron/Configs-like wrapper exposing a .configs attribute."""

    def __init__(self, configs):
        self.configs = np.asarray(configs, dtype=np.float64)

    def electron(self, e):
        return _Electron(self.configs[:, e, :])


def _make_mock_orb(nmo):
    """Mock orbital evaluator returning DIFFERENT MOs on the two code paths.

    We distinguish paths purely by the shape of the AO array handed to mos():
      * deriv2 AO call -> aos returns (5, nconf, nao); mos returns (5, nconf, nmo)
        with value plane = PHI_GL and laplacian plane (index 4) = LAP_PHI, grads 0.
      * recompute value AO call -> aos returns (nconf, nelec, nao); mos returns
        (nconf, nelec, nmo) filled with PHI_RECOMPUTE.
    nconf==1 keeps shape[0]==5 (deriv2) vs shape[0]==1 (value) unambiguous.
    """
    nao = 4
    mock_orb = MagicMock()
    mock_orb.nmo.return_value = [nmo, nmo]

    def mock_aos(gtokey, epos, mask=None):
        cfg = np.asarray(epos.configs, dtype=np.float64)
        if "deriv2" in str(gtokey):          # single-electron deriv2 call (nconf, 3)
            n = cfg.shape[0]
            return np.zeros((5, n, nao))
        if cfg.ndim == 3:                    # recompute value call (nconf, nelec, 3)
            return np.zeros((cfg.shape[0], cfg.shape[1], nao))
        return np.zeros((cfg.shape[0], nao)) # single-electron value call

    def mock_mos(ao, spin):
        ao = np.asarray(ao, dtype=np.float64)
        if ao.ndim == 3 and ao.shape[0] == 5:        # deriv2 path
            n = ao.shape[1]
            out = np.zeros((5, n, nmo))
            out[0] = PHI_GL                          # value plane
            out[4] = LAP_PHI                         # laplacian plane (grads stay 0)
            return out
        if ao.ndim == 4:                             # recompute value: (1, nconf, nelec_s, nao)
            return np.full((ao.shape[1], ao.shape[2], nmo), PHI_RECOMPUTE)
        if ao.ndim == 3:                             # recompute value path
            return np.full((ao.shape[0], ao.shape[1], nmo), PHI_RECOMPUTE)
        return np.full((ao.shape[0], nmo), PHI_RECOMPUTE)  # single-electron value

    mock_orb.aos.side_effect = mock_aos
    mock_orb.mos.side_effect = mock_mos
    return mock_orb


def _build_wf():
    """NNSlaterJastrow (1-up,1-dn,nmo=1) backed by the two-value mock evaluator.

    jastrow=None isolates the pure Slater kinetic path (no Jastrow cross-term),
    so the assertion targets ONLY the val_ratio normalization. FNN params are
    zeroed so g == 1 exactly (float64-clean) and every product-rule cross term
    involving grad_g / lap_g vanishes.
    """
    from pyqmc.wf.nn_models import FNNModel, init_fnn
    from pyqmc.wf.periodic_features import periodic_features, reciprocal_lattice_shells
    from pyqmc.wf.nn_slater_jastrow import NNSlaterJastrow

    nelec_up, nelec_dn, nmo = 1, 1, 1
    lattice = np.array([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]])

    model = FNNModel(hidden_dims=(8, 8))
    G_vecs = reciprocal_lattice_shells(lattice, n_shells=2)
    feat = periodic_features(np.array([0.3, 0.5, 0.1]), lattice, G_vecs=G_vecs)
    params = init_fnn(model, feat, jax.random.PRNGKey(0))
    params = jax.tree_util.tree_map(lambda x: x * 0.0, params)  # f_NN == 0 -> g == 1

    mock_orb = _make_mock_orb(nmo)
    det_coeff = np.array([1.0])
    det_occup = [[list(range(nmo))], [list(range(nmo))]]
    det_map = [[0], [0]]

    with patch(
        "pyqmc.wf.nn_slater_jastrow.pyqmc.pyscftools.orbital_evaluator_from_pyscf",
        return_value=(det_coeff, det_occup, det_map, mock_orb),
    ):
        mol = MagicMock()
        mol.nelec = (nelec_up, nelec_dn)
        mol.cart = False
        wf = NNSlaterJastrow(mol, MagicMock(), params, model, lattice, jastrow=None)
    return wf, nelec_up, nelec_dn


# Well-separated positions (only the mock values matter, not the coords).
_CFG0 = np.array([[[1.0, 2.0, 0.5], [4.0, 1.0, 2.5]]], dtype=np.float64)  # (1, 2, 3)


def test_gradlap_val_ratio_normalization_active():
    """gradient_laplacian must divide lap by val_ratio (== 1.5 here), returning
    lap = LAP_PHI/PHI_GL = 5/3, NOT the un-normalized LAP_PHI*INV = 2.5.

    See module docstring for the full engineering of val_ratio != 1 and the
    reference to cluster diagnostic job 69961 (1317 Ha error without this line).
    """
    wf, nup, ndn = _build_wf()

    # Sanity: recompute builds the inverse from PHI_RECOMPUTE (g==1) -> INV == 0.5.
    wf.recompute(_Electron(_CFG0))
    for s in (0, 1):
        assert wf._inverse[s].shape == (1, 1, 1)
        assert np.allclose(wf._inverse[s], INV), (
            f"spin {s} inverse {wf._inverse[s].ravel()} != expected {INV}; "
            "recompute path must use PHI_RECOMPUTE so val_ratio != 1 downstream")

    for e in range(nup + ndn):
        grad, lap = wf.gradient_laplacian(e, _Electron(_CFG0[:, e, :]))
        lap = float(np.atleast_1d(np.asarray(lap, dtype=np.float64))[0])

        # GREEN: normalized Laplacian == LAP_PHI / PHI_GL == 5/3.
        assert abs(lap - LAP_NORMALIZED) < 1e-6, (
            f"e={e}: normalization inactive/incorrect. got lap={lap:.8f}, "
            f"expected normalized {LAP_NORMALIZED:.8f} (=LAP_PHI/PHI_GL=5/3). "
            f"val_ratio was engineered to {VAL_RATIO} != 1.")

        # RED guard: must NOT equal the un-normalized value 2.5.
        assert abs(lap - LAP_UNNORMALIZED) > 1e-3, (
            f"e={e}: lap=={lap:.8f} matches the UN-normalized {LAP_UNNORMALIZED}; "
            "the val_ratio division (nn_slater_jastrow.py:464-467) is missing.")

        # g == 1, grads zero -> log-gradient is exactly 0.
        grad = np.asarray(grad, dtype=np.float64).reshape(3, -1)[:, 0]
        assert np.allclose(grad, 0.0, atol=1e-6), f"e={e}: grad {grad} != 0"
