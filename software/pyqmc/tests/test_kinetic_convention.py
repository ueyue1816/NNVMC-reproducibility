"""Test that NNSlaterJastrow.gradient_laplacian returns the FULL local-kinetic
convention:  lap = ∇²log|Ψ| + |∇log|Ψ||².

The consumer pyqmc/train/kfac_vmc.py::_local_kinetic_energy does
    ke += -0.5 * lap
so `lap` MUST equal ∇²log|Ψ| + |∇log|Ψ||² (not just the bare Laplacian).

Ground truth here is a finite-difference estimate of that quantity computed by
numerically differentiating log|Ψ| (from wf.recompute). Finite differencing a
2nd derivative is noisy, so tolerances are deliberately loose and documented.

All tests use a fully analytic mock orbital evaluator (cosine MOs) so that the
Slater determinant is well-conditioned and smooth. No PySCF / GPU required.
"""

import numpy as np
import jax
from unittest.mock import MagicMock, patch


# ----------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------
class _Electron:
    """Minimal Electron/Configs-like wrapper exposing a .configs attribute."""

    def __init__(self, configs):
        self.configs = np.asarray(configs, dtype=np.float64)

    def electron(self, e):
        return _Electron(self.configs[:, e, :])


# Analytic cosine orbitals: phi_{s,k}(r) = cos(w[s,k] . r + ph[s,k]).
# Distinct frequencies keep the per-spin matrix non-singular.
_W = {
    0: np.array([[0.31, -0.12, 0.05], [0.08, 0.27, -0.11]]),
    1: np.array([[-0.19, 0.22, 0.07], [0.14, -0.09, 0.18]]),
}
_PH = {0: np.array([0.2, -0.4]), 1: np.array([0.5, 0.1])}


def _phi_vals(r, s):
    """(npts, nmo) cosine orbital values for spin s at positions r (npts,3)."""
    arg = r @ _W[s].T + _PH[s][None, :]        # (npts, nmo)
    return np.cos(arg)


def _make_mock_orb(nmo, nelec_up, nelec_dn, nao):
    """Mock orbital evaluator returning analytic cosine MOs.

    aos(gtokey, epos) packs the raw positions into the returned array; mos()
    then computes the analytic cosine values/derivatives from those positions.
    This keeps values, gradients and Laplacians mutually consistent.
    """
    mock_orb = MagicMock()
    mock_orb.nmo.return_value = [nmo, nmo]

    def mock_aos(gtokey, epos, mask=None):
        cfg = np.asarray(epos.configs, dtype=np.float64)
        deriv2 = "deriv2" in str(gtokey)
        deriv1 = ("deriv1" in str(gtokey)) and not deriv2
        if cfg.ndim == 3:                      # (nconf, nelec, 3) value call
            n, ne = cfg.shape[0], cfg.shape[1]
            out = np.zeros((n, ne, nao))
            out[:, :, :3] = cfg
            return out
        # single-electron call (nconf, 3)
        n = cfg.shape[0]
        if deriv2:
            out = np.zeros((5, n, nao))
            out[0, :, :3] = cfg
            return out
        if deriv1:
            out = np.zeros((4, n, nao))
            out[0, :, :3] = cfg
            return out
        out = np.zeros((n, nao))
        out[:, :3] = cfg
        return out

    def mock_mos(ao, spin):
        ao = np.asarray(ao, dtype=np.float64)
        if ao.ndim == 3 and ao.shape[0] == 5:            # deriv2: (5, n, nao)
            r = ao[0, :, :3]                             # (n, 3)
            out = np.zeros((5, r.shape[0], nmo))
            out[0] = _phi_vals(r, spin)                  # value
            for d in range(3):
                arg = r @ _W[spin].T + _PH[spin][None, :]
                out[1 + d] = -np.sin(arg) * _W[spin][:, d][None, :]
            arg = r @ _W[spin].T + _PH[spin][None, :]
            out[4] = -np.cos(arg) * np.sum(_W[spin] ** 2, axis=1)[None, :]
            return out
        if ao.ndim == 3 and ao.shape[0] == 4:            # deriv1: (4, n, nao)
            r = ao[0, :, :3]
            out = np.zeros((4, r.shape[0], nmo))
            out[0] = _phi_vals(r, spin)
            for d in range(3):
                arg = r @ _W[spin].T + _PH[spin][None, :]
                out[1 + d] = -np.sin(arg) * _W[spin][:, d][None, :]
            return out
        if ao.ndim == 4:                                 # recompute value: (1, nconf, nelec_s, nao)
            a = ao[0]                                    # (nconf, nelec_s, nao)
            n, ne = a.shape[0], a.shape[1]
            r = a[:, :, :3].reshape(n * ne, 3)
            return _phi_vals(r, spin).reshape(n, ne, nmo)
        if ao.ndim == 3:                                 # value: (n, ne, nao)
            n, ne = ao.shape[0], ao.shape[1]
            r = ao[:, :, :3].reshape(n * ne, 3)
            return _phi_vals(r, spin).reshape(n, ne, nmo)
        # (n, nao) single electron value
        r = ao[:, :3]
        return _phi_vals(r, spin)

    mock_orb.aos.side_effect = mock_aos
    mock_orb.mos.side_effect = mock_mos
    return mock_orb


class _AnalyticJastrow:
    """One-body analytic Jastrow: logJ = sum_i (p . r_i + q . r_i^2).

    gradient_laplacian(e, epos) returns (grad, lap_pure + |grad|^2), matching
    pyqmc.wf.jastrowspin's convention (returned lap already includes |grad|^2).
    """

    def __init__(self, p, q):
        self.p = np.asarray(p, dtype=np.float64)   # (3,)
        self.q = np.asarray(q, dtype=np.float64)   # (3,)
        self._cfg = None

    def recompute(self, configs):
        self._cfg = np.asarray(configs.configs, dtype=np.float64)
        return self.value()

    def value(self):
        cfg = self._cfg                              # (nconf, nelec, 3)
        u = cfg @ self.p + (cfg ** 2) @ self.q       # (nconf, nelec)
        logJ = np.sum(u, axis=1)                     # (nconf,)
        return np.ones_like(logJ), logJ

    def gradient_laplacian(self, e, epos):
        r = np.asarray(epos.configs, dtype=np.float64)       # (nconf, 3)
        grad = self.p[None, :] + 2.0 * self.q[None, :] * r    # (nconf, 3) grad logJ_e
        lap_pure = 2.0 * np.sum(self.q)                       # scalar lap logJ_e
        grad_sq = np.sum(grad ** 2, axis=1)                   # |grad logJ_e|^2
        return grad.T, lap_pure + grad_sq            # (3,nconf), (nconf,) [J convention]

    def updateinternals(self, *a, **k):
        pass

    def testvalue(self, e, epos, mask=None):
        return np.ones(np.asarray(epos.configs).shape[0]), None


def _build_wf(jastrow=None, zero_fnn=True):
    """Construct an NNSlaterJastrow backed by the analytic cosine mock.

    nconf=1 keeps the fancy-indexed reshape in gradient_laplacian unambiguous.
    zero_fnn=True nulls the FNN params so g == 1 exactly (float64-clean), which
    isolates the Slater+Jastrow assembly the P1-A formula governs.
    """
    from pyqmc.wf.nn_models import FNNModel, init_fnn
    from pyqmc.wf.periodic_features import periodic_features, reciprocal_lattice_shells
    from pyqmc.wf.nn_slater_jastrow import NNSlaterJastrow

    nelec_up, nelec_dn, nmo, nao = 2, 2, 2, 4
    lattice = np.array([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]])

    model = FNNModel(hidden_dims=(8, 8))
    G_vecs = reciprocal_lattice_shells(lattice, n_shells=2)
    feat = periodic_features(np.array([0.3, 0.5, 0.1]), lattice, G_vecs=G_vecs)
    params = init_fnn(model, feat, jax.random.PRNGKey(0))
    if zero_fnn:
        params = jax.tree_util.tree_map(lambda x: x * 0.0, params)

    mock_orb = _make_mock_orb(nmo, nelec_up, nelec_dn, nao)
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
        wf = NNSlaterJastrow(mol, MagicMock(), params, model, lattice, jastrow=jastrow)
    return wf, nelec_up, nelec_dn


def _logpsi(wf, cfg):
    """Return log|Psi| (nconf,) for a full (nconf,nelec,3) config."""
    _, logval = wf.recompute(_Electron(cfg))
    return np.atleast_1d(np.asarray(logval, dtype=np.float64))


# Well-separated positions -> non-singular cosine determinant.
_CFG0 = np.array([[
    [1.0, 2.0, 0.5],
    [4.0, 1.0, 2.5],
    [2.0, 5.0, 1.5],
    [3.0, 3.0, 4.0],
]], dtype=np.float64)  # (1, 4, 3)


def _fd_full_kinetic(wf, cfg0, e, h=1e-4):
    """Finite-difference reference for the FULL local-kinetic convention:
        lap_ref = ∇²log|Ψ| + |∇log|Ψ||²   (differentiating electron e only)
    Returns (grad_fd (3,), lap_ref float).
    """
    wf.recompute(_Electron(cfg0))
    f0 = _logpsi(wf, cfg0)[0]
    grad_fd = np.zeros(3)
    d2 = 0.0
    for d in range(3):
        cp = cfg0.copy(); cp[0, e, d] += h
        cm = cfg0.copy(); cm[0, e, d] -= h
        fp = _logpsi(wf, cp)[0]
        fm = _logpsi(wf, cm)[0]
        grad_fd[d] = (fp - fm) / (2 * h)
        d2 += (fp + fm - 2 * f0) / h ** 2
    return grad_fd, d2 + float(np.sum(grad_fd ** 2))


def _analytic_grad_lap(wf, cfg0, e):
    """Call gradient_laplacian for electron e; return (grad (3,), lap float)."""
    wf.recompute(_Electron(cfg0))
    grad, lap = wf.gradient_laplacian(e, _Electron(cfg0[:, e, :]))
    grad = np.asarray(grad, dtype=np.float64).reshape(3, -1)[:, 0]
    lap = float(np.atleast_1d(np.asarray(lap, dtype=np.float64))[0])
    return grad, lap


# ----------------------------------------------------------------
# Test A: Slater+Jastrow -- full local-kinetic convention vs finite differences
# ----------------------------------------------------------------
def test_gradient_laplacian_matches_fd_with_jastrow():
    """gradient_laplacian must return lap = ∇²log|Ψ| + |∇log|Ψ||².

    Move ONE electron e and finite-difference log|Ψ| in its 3 coords. FNN is
    zeroed so g==1 exactly (float64-clean); 2nd-order central differences with
    h=1e-4 reach ~1e-6 accuracy. Tolerance 1e-3 is loose per the task guidance
    (finite-differencing a 2nd derivative is inherently noisy).
    """
    jas = _AnalyticJastrow(p=[0.13, -0.07, 0.05], q=[0.03, 0.02, -0.01])
    wf, nup, ndn = _build_wf(jastrow=jas, zero_fnn=True)
    for e in range(nup + ndn):
        grad, lap = _analytic_grad_lap(wf, _CFG0, e)
        grad_fd, lap_fd = _fd_full_kinetic(wf, _CFG0, e)
        assert np.allclose(grad, grad_fd, atol=1e-3), (
            f"e={e} grad mismatch analytic={grad} fd={grad_fd}")
        assert abs(lap - lap_fd) < 1e-3, (
            f"e={e} lap convention mismatch: analytic={lap:.6f} "
            f"fd(∇²+|∇|²)={lap_fd:.6f} diff={abs(lap - lap_fd):.2e}")


# ----------------------------------------------------------------
# Test B: Slater-only branch -- same full convention vs finite differences
# ----------------------------------------------------------------
def test_gradient_laplacian_matches_fd_no_jastrow():
    """No-Jastrow branch must also return ∇²log|Ψ| + |∇log|Ψ||²."""
    wf, nup, ndn = _build_wf(jastrow=None, zero_fnn=True)
    for e in range(nup + ndn):
        grad, lap = _analytic_grad_lap(wf, _CFG0, e)
        grad_fd, lap_fd = _fd_full_kinetic(wf, _CFG0, e)
        assert np.allclose(grad, grad_fd, atol=1e-3), (
            f"e={e} grad mismatch analytic={grad} fd={grad_fd}")
        assert abs(lap - lap_fd) < 1e-3, (
            f"e={e} lap mismatch: analytic={lap:.6f} fd={lap_fd:.6f} "
            f"diff={abs(lap - lap_fd):.2e}")


# ----------------------------------------------------------------
# Test C: Jastrow cross-term is exactly 2*∇logS·∇logJ + (∇²logJ+|∇logJ|²)
# ----------------------------------------------------------------
def test_jastrow_increment_is_exact_cross_term():
    """(lap_with_J - lap_no_J) must equal j_lap + 2*∇logS·∇logJ, locking the
    P1-A merge algebra directly against the real code path (no re-derivation)."""
    jas = _AnalyticJastrow(p=[0.13, -0.07, 0.05], q=[0.03, 0.02, -0.01])
    wf_j, nup, ndn = _build_wf(jastrow=jas, zero_fnn=True)
    wf_s, _, _ = _build_wf(jastrow=None, zero_fnn=True)
    for e in range(nup + ndn):
        grad_s, lap_s = _analytic_grad_lap(wf_s, _CFG0, e)
        _, lap_j = _analytic_grad_lap(wf_j, _CFG0, e)
        # Jastrow pieces for electron e at its position.
        # jas returns (grad_J, j_lap_raw) with j_lap_raw = ∇²logJ + |∇logJ|².
        # lap_j - lap_s = j_lap_raw + 2·∇logS·∇logJ   (A is identical in both wfs).
        j_grad, j_lap_raw = jas.gradient_laplacian(e, _Electron(_CFG0[:, e, :]))
        j_grad = np.asarray(j_grad, dtype=np.float64).reshape(3, -1)[:, 0]
        j_lap_raw = float(np.atleast_1d(j_lap_raw)[0])
        expected_increment = j_lap_raw + 2.0 * float(np.dot(grad_s, j_grad))
        assert abs((lap_j - lap_s) - expected_increment) < 1e-8, (
            f"e={e} cross-term mismatch: got={(lap_j - lap_s):.8f} "
            f"exp={expected_increment:.8f}")


