"""Numerical-equivalence tests for the P4 performance refactor.

P4-A: hoisting the r-independent lattice constants (inv(lattice.T) and the
(2π)²·(L@Lᵀ) metric) out of ``periodic_features`` must not change its output.
This test asserts bit-close equivalence between the precomputed-constants path
and the compute-inline path on identical inputs.

P4-B (Ewald): NOT vectorized — ``EwaldSum.energy`` calls ``float()`` on traced
arrays (ewald.py lines 207/214/229/244/250), which raises
``ConcretizationTypeError`` under ``jax.vmap``.  The training loop therefore
keeps its Python for-loop.  No Ewald equivalence test is generated here (see the
module-level comment in pyqmc/train/kfac_vmc.py).

All tests use mock/synthetic data — no PySCF, no GPU required.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest


@pytest.fixture
def graphene_lattice():
    a = 2.46
    return jnp.array([
        [a, 0.0, 0.0],
        [a / 2, a * np.sqrt(3) / 2, 0.0],
        [0.0, 0.0, 20.0],
    ])


def _precomputed_constants(lattice):
    inv_lattice_T = jnp.linalg.inv(lattice.T)
    lattice_metric = (2.0 * jnp.pi) ** 2 * (lattice @ lattice.T)
    return inv_lattice_T, lattice_metric


# ----------------------------------------------------------------
# P4-A: periodic_features with vs without precomputed constants
# ----------------------------------------------------------------
def test_periodic_features_precompute_equivalence(graphene_lattice):
    """periodic_features output must be identical whether inv_lattice_T /
    lattice_metric are precomputed and passed in, or computed inline (None)."""
    from pyqmc.wf.periodic_features import (
        periodic_features,
        reciprocal_lattice_shells,
    )

    G_vecs = reciprocal_lattice_shells(graphene_lattice, n_shells=2)
    inv_lattice_T, lattice_metric = _precomputed_constants(graphene_lattice)

    rng = np.random.default_rng(0)
    for _ in range(8):
        r = jnp.array(rng.uniform(-3.0, 3.0, size=3))

        f_inline = periodic_features(r, graphene_lattice, n_shells=2, G_vecs=G_vecs)
        f_precomp = periodic_features(
            r, graphene_lattice, n_shells=2, G_vecs=G_vecs,
            inv_lattice_T=inv_lattice_T, lattice_metric=lattice_metric,
        )
        assert jnp.allclose(f_inline, f_precomp, atol=1e-6), \
            f"mismatch: max diff {jnp.max(jnp.abs(f_inline - f_precomp))}"


def test_periodic_features_partial_precompute(graphene_lattice):
    """Passing only one of the two constants must still match the inline path
    (each defaults independently when None)."""
    from pyqmc.wf.periodic_features import (
        periodic_features,
        reciprocal_lattice_shells,
    )

    G_vecs = reciprocal_lattice_shells(graphene_lattice, n_shells=2)
    inv_lattice_T, lattice_metric = _precomputed_constants(graphene_lattice)
    r = jnp.array([0.31, -1.7, 0.9])

    f_inline = periodic_features(r, graphene_lattice, n_shells=2, G_vecs=G_vecs)
    f_only_inv = periodic_features(
        r, graphene_lattice, n_shells=2, G_vecs=G_vecs,
        inv_lattice_T=inv_lattice_T,
    )
    f_only_metric = periodic_features(
        r, graphene_lattice, n_shells=2, G_vecs=G_vecs,
        lattice_metric=lattice_metric,
    )
    assert jnp.allclose(f_inline, f_only_inv, atol=1e-6)
    assert jnp.allclose(f_inline, f_only_metric, atol=1e-6)


def test_periodic_features_grad_equivalence(graphene_lattice):
    """The autodiff graph (grad + hessian-trace) must be identical between the
    precomputed-constants path and the inline path — this is the exact quantity
    consumed by gradient_laplacian's vmap/grad/hessian in nn_slater_jastrow."""
    from pyqmc.wf.periodic_features import (
        periodic_features,
        reciprocal_lattice_shells,
    )

    G_vecs = reciprocal_lattice_shells(graphene_lattice, n_shells=2)
    inv_lattice_T, lattice_metric = _precomputed_constants(graphene_lattice)

    def scalar_inline(r):
        return jnp.sum(periodic_features(r, graphene_lattice, n_shells=2, G_vecs=G_vecs))

    def scalar_precomp(r):
        return jnp.sum(periodic_features(
            r, graphene_lattice, n_shells=2, G_vecs=G_vecs,
            inv_lattice_T=inv_lattice_T, lattice_metric=lattice_metric,
        ))

    rng = np.random.default_rng(1)
    for _ in range(5):
        r = jnp.array(rng.uniform(-3.0, 3.0, size=3))
        g_inline = jax.grad(scalar_inline)(r)
        g_precomp = jax.grad(scalar_precomp)(r)
        assert jnp.allclose(g_inline, g_precomp, atol=1e-6)

        lap_inline = jnp.trace(jax.hessian(scalar_inline)(r))
        lap_precomp = jnp.trace(jax.hessian(scalar_precomp)(r))
        assert jnp.allclose(lap_inline, lap_precomp, atol=1e-6)
