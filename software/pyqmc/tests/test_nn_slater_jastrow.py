"""Tests for NNSlaterJastrow and supporting modules (periodic_features, nn_models, laplacian_utils).

All tests use mock/synthetic data — no PySCF, no GPU required.
Target: completes in <60s, at least 5/6 tests passing.
"""

import pytest
import numpy as np
import jax
import jax.numpy as jnp
from unittest.mock import MagicMock, patch


# ----------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------

@pytest.fixture
def graphene_lattice():
    a = 2.46
    return jnp.array([
        [a, 0.0, 0.0],
        [a / 2, a * np.sqrt(3) / 2, 0.0],
        [0.0, 0.0, 20.0]
    ])


@pytest.fixture
def fnn_setup(graphene_lattice):
    from pyqmc.wf.nn_models import FNNModel, init_fnn
    from pyqmc.wf.periodic_features import periodic_features, reciprocal_lattice_shells
    model = FNNModel(hidden_dims=(8, 8))
    G_vecs = reciprocal_lattice_shells(graphene_lattice, n_shells=2)
    r = jnp.array([0.3, 0.5, 0.0])
    feat = periodic_features(r, graphene_lattice, G_vecs=G_vecs)
    params = init_fnn(model, feat, jax.random.PRNGKey(42))
    return model, params, graphene_lattice, G_vecs


# ----------------------------------------------------------------
# Test 1: periodic_features periodicity
# ----------------------------------------------------------------
def test_periodic_features_periodicity(graphene_lattice):
    """Verify periodic_features is invariant under lattice translations."""
    from pyqmc.wf.periodic_features import periodic_features

    r = jnp.array([0.3, 0.7, 0.0])
    f1 = periodic_features(r, graphene_lattice, n_shells=2)
    # Translate by first lattice vector
    f2 = periodic_features(r + graphene_lattice[0], graphene_lattice, n_shells=2)
    assert jnp.allclose(f1, f2, atol=1e-4), \
        f"Not periodic: max diff {jnp.max(jnp.abs(f1 - f2))}"

    # Translate by second lattice vector
    f3 = periodic_features(r + graphene_lattice[1], graphene_lattice, n_shells=2)
    assert jnp.allclose(f1, f3, atol=1e-4), \
        f"Not periodic (2nd vector): max diff {jnp.max(jnp.abs(f1 - f3))}"


# ----------------------------------------------------------------
# Test 2: f_NN near-zero initialization
# ----------------------------------------------------------------
def test_fnn_near_zero_init(fnn_setup):
    """FNN with tiny-output-init should produce values near zero."""
    from pyqmc.wf.nn_models import apply_fnn

    model, params, lattice, G_vecs = fnn_setup
    r = jnp.array([0.5, 0.3, 0.0])
    val = apply_fnn(params, r, lattice, model, G_vecs=G_vecs)
    assert abs(float(val)) < 0.05, f"Init value too large: {val}"


# ----------------------------------------------------------------
# Test 3: laplacian_product_rule
# ----------------------------------------------------------------
def test_laplacian_product_rule():
    """Verify laplacian_product_rule against a known analytic example."""
    from pyqmc.wf.laplacian_utils import laplacian_product_rule

    nconf, nmo = 4, 3
    r0 = 1.0
    phi = np.tile(np.sin(r0), (nconf, nmo))
    grad_phi = np.zeros((nconf, 3, nmo))
    grad_phi[:, 0, :] = np.cos(r0)  # derivative only in x
    lap_phi = np.tile(-np.sin(r0), (nconf, nmo))

    g = np.ones(nconf) * (1 + 0.1 * r0 ** 2)
    grad_g = np.zeros((nconf, 3))
    grad_g[:, 0] = 0.2 * r0
    lap_g = np.ones(nconf) * 0.2

    result = laplacian_product_rule(phi, grad_phi, lap_phi, g, grad_g, lap_g)

    # Analytic: g*lap_phi + 2*grad_phi*grad_g + phi*lap_g
    expected = (1 + 0.1 * r0 ** 2) * (-np.sin(r0)) + 2 * np.cos(r0) * 0.2 * r0 + np.sin(r0) * 0.2
    assert abs(result[0, 0] - expected) < 1e-5, \
        f"Product rule mismatch: {result[0, 0]:.8f} vs {expected:.8f}"


# ----------------------------------------------------------------
# Test 4: fnn_val_grad_lap finite-difference Laplacian check
# ----------------------------------------------------------------
def test_fnn_val_grad_lap_fd(fnn_setup):
    """Compare JAX analytic Laplacian against finite differences."""
    from pyqmc.wf.laplacian_utils import fnn_val_grad_lap
    from pyqmc.wf.nn_models import apply_fnn

    model, params, lattice, G_vecs = fnn_setup
    r = jnp.array([1.0, 0.5, 0.0])

    apply_fn = lambda p, r_, L: apply_fnn(p, r_, L, model, G_vecs=G_vecs)
    val, grad, lap = fnn_val_grad_lap(apply_fn, params, r, lattice)

    # Finite-difference Laplacian
    h = 1e-2
    lap_fd = 0.0
    for d in range(3):
        rp = r.at[d].add(h)
        rm = r.at[d].add(-h)
        lap_fd += (float(apply_fnn(params, rp, lattice, model, G_vecs=G_vecs))
                   + float(apply_fnn(params, rm, lattice, model, G_vecs=G_vecs))
                   - 2 * float(val)) / h ** 2

    assert abs(float(lap) - lap_fd) < 0.1, \
        f"Laplacian FD mismatch: |{float(lap):.4f} - {lap_fd:.4f}| = {abs(float(lap) - lap_fd):.4f}"


# ----------------------------------------------------------------
# Test 5: NNSlaterJastrow recompute with mocked orbital evaluator
# ----------------------------------------------------------------
def test_nn_slater_jastrow_recompute(fnn_setup):
    """Test NNSlaterJastrow recompute/testvalue with a fully mocked orbital evaluator."""
    from pyqmc.wf.nn_slater_jastrow import NNSlaterJastrow

    model, params, lattice, G_vecs = fnn_setup
    nconf, nelec_up, nelec_dn = 3, 2, 2
    nelec = nelec_up + nelec_dn
    nmo = nelec_up  # square matrix per spin
    nao = 10

    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # Build mock orbital evaluator
    # ------------------------------------------------------------------
    mock_orb = MagicMock()
    mock_orb.nmo.return_value = [nmo, nmo]

    def mock_aos(gtokey, configs_or_epos):
        """aos(gtokey, configs) -> (nconf, nelec, nao) or similar."""
        if hasattr(configs_or_epos, 'configs'):
            cfgs = configs_or_epos.configs
            n = cfgs.shape[0]
            ne = cfgs.shape[1] if len(cfgs.shape) > 1 else 1
        else:
            n = cfgs.shape[0] if hasattr(configs_or_epos, 'shape') else nconf
            ne = nelec
        # For gtokey containing 'deriv', prepend extra dim
        if 'deriv' in str(gtokey):
            # deriv2 has 10 planes, deriv1 has 4 planes
            nd = 10 if 'deriv2' in str(gtokey) else 4
            return rng.standard_normal((nd, n, nao))
        return rng.standard_normal((n, ne, nao))

    def mock_mos(ao, spin):
        """mos(ao, spin) -> MO-shaped array."""
        if ao.ndim == 4:
            # recompute value: (1, nconf, nelec_s, nao) -> (nconf, nelec_s, nmo)
            return rng.standard_normal((ao.shape[1], ao.shape[2], nmo))
        if ao.ndim == 3:
            # ao: (nd, n, nao) or (n, ne, nao)
            if ao.shape[0] in (4, 10):
                # derivative mode: (nd, n, nmo)
                return rng.standard_normal((ao.shape[0], ao.shape[1], nmo))
            else:
                # normal mode: (n, ne, nmo)
                return rng.standard_normal((ao.shape[0], ao.shape[1], nmo))
        elif ao.ndim == 2:
            # (n, nao) -> (n, nmo)
            return rng.standard_normal((ao.shape[0], nmo))
        return rng.standard_normal((*ao.shape[:-1], nmo))

    mock_orb.aos.side_effect = mock_aos
    mock_orb.mos.side_effect = mock_mos

    # ------------------------------------------------------------------
    # Patch orbital_evaluator_from_pyscf
    # ------------------------------------------------------------------
    det_coeff = np.array([1.0])
    det_occup = [[list(range(nmo))], [list(range(nmo))]]
    det_map = [[0], [0]]

    with patch('pyqmc.wf.nn_slater_jastrow.pyqmc.pyscftools.orbital_evaluator_from_pyscf',
               return_value=(det_coeff, det_occup, det_map, mock_orb)):
        mol_mock = MagicMock()
        mol_mock.nelec = (nelec_up, nelec_dn)
        mol_mock.cart = False
        mf_mock = MagicMock()

        wf = NNSlaterJastrow(mol_mock, mf_mock, params, model, lattice)

    # ------------------------------------------------------------------
    # Build synthetic configs
    # ------------------------------------------------------------------
    configs_mock = MagicMock()
    configs_mock.configs = rng.standard_normal((nconf, nelec, 3)).astype(np.float32)

    # Seed the RNG so recompute's orbitals are well-conditioned
    mo_clean = rng.standard_normal((nconf, nelec_up, nmo))
    mo_dn = rng.standard_normal((nconf, nelec_dn, nmo))

    call_count = [0]

    def mock_aos_controlled(gtokey, configs_or_epos):
        """Controlled aos for recompute: ensure non-singular determinants."""
        call_count[0] += 1
        if hasattr(configs_or_epos, 'configs'):
            cfgs = configs_or_epos.configs
            n = cfgs.shape[0]
            ne = cfgs.shape[1] if len(cfgs.shape) > 1 else nelec
        else:
            n = nconf
            ne = nelec
        if 'deriv' in str(gtokey):
            nd = 10 if 'deriv2' in str(gtokey) else 4
            return rng.standard_normal((nd, n, nao))
        ao = rng.standard_normal((n, ne, nao))
        return ao

    def mock_mos_controlled(ao, spin):
        """Controlled mos: return known non-singular matrices for recompute."""
        if ao.ndim == 4:
            # recompute value path: (1, nconf, nelec_s, nao) -> (nconf, nelec_s, nmo)
            ne = ao.shape[2]
            if spin == 0 and ne == nelec_up:
                return mo_clean
            elif spin == 1 and ne == nelec_dn:
                return mo_dn
            return rng.standard_normal((ao.shape[1], ne, nmo))
        if ao.ndim == 3:
            if ao.shape[0] in (4, 10):
                nd, n = ao.shape[0], ao.shape[1]
                return rng.standard_normal((nd, n, nmo))
            else:
                n, ne = ao.shape[0], ao.shape[1]
                if spin == 0 and ne == nelec_up:
                    return mo_clean
                elif spin == 1 and ne == nelec_dn:
                    return mo_dn
                return rng.standard_normal((n, ne, nmo))
        elif ao.ndim == 2:
            return rng.standard_normal((ao.shape[0], nmo))
        return rng.standard_normal((*ao.shape[:-1], nmo))

    mock_orb.aos.side_effect = mock_aos_controlled
    mock_orb.mos.side_effect = mock_mos_controlled

    # ------------------------------------------------------------------
    # Run recompute
    # ------------------------------------------------------------------
    phase, logval = wf.recompute(configs_mock)
    phase  = np.squeeze(phase)
    logval = np.squeeze(logval)
    assert phase.shape == (nconf,), f"phase shape wrong: {phase.shape}"
    assert logval.shape == (nconf,), f"logval shape wrong: {logval.shape}"
    assert not np.any(np.isnan(logval)), "logval has NaN"
    assert not np.any(np.isinf(logval)), "logval has Inf"


# ----------------------------------------------------------------
# Test 6: Sherman-Morrison row update
# ----------------------------------------------------------------
def test_sherman_morrison():
    """Verify _sherman_morrison_row against direct determinant/linalg."""
    from pyqmc.wf.nn_slater_jastrow import _sherman_morrison_row

    rng = np.random.default_rng(1)
    nconf, n = 4, 3
    M = rng.standard_normal((nconf, n, n)) + 2 * np.eye(n)
    inv_M = np.linalg.inv(M)
    e = 1
    new_row = rng.standard_normal((nconf, n))

    ratio, inv_new = _sherman_morrison_row(e, inv_M.copy(), new_row)

    # Verify ratio[c] = det(M_new[c]) / det(M[c])
    for c in range(nconf):
        M_new = M[c].copy()
        M_new[e] = new_row[c]
        ratio_full = np.linalg.det(M_new) / np.linalg.det(M[c])
        assert abs(ratio[c] - ratio_full) < 1e-4, \
            f"SM ratio wrong at config {c}: {ratio[c]:.8f} vs {ratio_full:.8f}"

    # Verify inv_new * M_new ~= I (for a couple configs)
    for c in [0, 2]:
        M_new = M[c].copy()
        M_new[e] = new_row[c]
        product = inv_new[c] @ M_new
        assert np.allclose(product, np.eye(n), atol=1e-4), \
            f"SM inverse wrong at config {c}: max err {np.max(np.abs(product - np.eye(n)))}"


# ----------------------------------------------------------------
# Test 7: gradient_laplacian kinetic-energy convention (finite-difference)
# ----------------------------------------------------------------

class _Obj:
    """Minimal Electron/Configs-like wrapper exposing a .configs attribute."""
    def __init__(self, configs):
        self.configs = configs


class _AnalyticJastrow:
    """One-body analytic Jastrow with logJ = sum_i (p.r_i + q.r_i^2).

    value() returns (phase, logJ) for the stored config;
    gradient_laplacian(e, epos) returns (grad, lap + |grad|^2) w.r.t. electron e,
    matching pyqmc.wf.jastrowspin's convention (lap already includes |grad|^2).
    """
    def __init__(self, p, q):
        self.p = np.asarray(p, dtype=float)   # (3,)
        self.q = np.asarray(q, dtype=float)   # (3,)
        self._cfg = None

    def recompute(self, configs):
        self._cfg = np.asarray(configs.configs, dtype=float)  # (nconf, nelec, 3)
        return self.value()

    def value(self):
        cfg = self._cfg
        u = cfg @ self.p + (cfg ** 2) @ self.q       # (nconf, nelec)
        logJ = np.sum(u, axis=1)                      # (nconf,)
        return np.ones_like(logJ), logJ

    def gradient_laplacian(self, e, epos):
        r = np.asarray(epos.configs, dtype=float)    # (nconf, 3)
        grad = self.p[None, :] + 2.0 * self.q[None, :] * r   # (nconf, 3) = grad logJ_e
        lap_pure = 2.0 * np.sum(self.q)              # scalar = lap logJ_e
        grad_sq = np.sum(grad ** 2, axis=1)          # |grad logJ_e|^2
        return grad.T, lap_pure + grad_sq            # (3,nconf), (nconf,) [jastrow convention]