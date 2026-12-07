"""Periodic features for plane-wave / reciprocal-lattice representations.

Provides differentiable feature construction based on reciprocal lattice vectors for use
in neural-network wavefunctions of periodic many-electron systems (2D materials, solids).

All functions are pure JAX (jnp) and differentiable via ``jax.grad``.  The shell-finding
routine uses numpy outside of jit so the returned G-vectors can be traced as constants.
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Optional


def _reciprocal_basis_numpy(inv_lattice: np.ndarray) -> np.ndarray:
    """Reciprocal basis vectors stored as rows of shape (3, 3).

    G = (h, k, l) @ inv_lattice.T gives the reciprocal lattice vector for integer
    indices (h, k, l).  Convention: lattice rows are real-space vectors a_i and
    ``B = 2*pi * inv(lattice).T`` so that a_i . b_j = 2*pi*delta_{ij}.
    """
    return 2.0 * np.pi * inv_lattice.T  # shape (3, 3), rows are b1, b2, b3


def reciprocal_lattice_shells(
    lattice: jnp.ndarray, n_shells: int = 2, ndim: int = 3
) -> jnp.ndarray:
    """Return |n_shells| shells of non-zero reciprocal-lattice vectors.

    Parameters
    ----------
    lattice : array-like, shape (3, 3)
        Rows are real-space primitive vectors a1, a2, a3.
    n_shells : int
        Number of distinct magnitude shells to keep (sorted by |G| ascending).
    ndim : int, optional
        Dimensionality of the active space.  For 2D materials set ``ndim=2`` to
        only include G vectors with ``l=0`` (i.e. confined to the in-plane
        reciprocal lattice).  Default 3.

    Returns
    -------
    jnp.ndarray, shape (n_G, 3)
        G vectors belonging to the first ``n_shells`` distinct shells, sorted by |G|.

    Notes
    -----
    Shell-finding uses numpy and a Python loop so it runs *outside* jax.jit.
    The output is a JAX array; callers should treat it as a constant inside jit.

    For 2D materials set ``ndim=2``; this restricts G vectors to the in-plane
    reciprocal lattice (h*b1 + k*b2 only), which is the physically relevant set
    for electrons confined to a single layer.
    """
    lattice_np = np.array(lattice)
    inv_lattice = np.linalg.inv(lattice_np)
    B = _reciprocal_basis_numpy(inv_lattice)  # (3, 3)

    lim = n_shells + 1
    idx_hk = np.arange(-lim, lim + 1)
    idx_l = np.array([0]) if ndim == 2 else idx_hk
    G, K, L = np.meshgrid(idx_hk, idx_hk, idx_l, indexing="ij")
    G_vecs = (G[:, :, :, None] * B[0]
              + K[:, :, :, None] * B[1]
              + L[:, :, :, None] * B[2])

    G_vecs = G_vecs.reshape(-1, 3)
    mag2 = np.sum(G_vecs ** 2, axis=1)

    # Remove G = 0
    mask = mag2 > 1e-20
    G_vecs = G_vecs[mask]
    mag2 = mag2[mask]

    # Sort by |G|
    order = np.argsort(mag2)
    G_vecs = G_vecs[order]
    mag2 = mag2[order]

    # Assign shell indices
    mag_tol = 1e-6
    n_shells_found = 0
    shell_ids = np.zeros(len(mag2), dtype=np.intp)
    shell_mags2 = np.empty(len(mag2), dtype=mag2.dtype)

    for i, m in enumerate(mag2):
        placed = False
        for s in range(n_shells_found):
            if abs(np.sqrt(m) - np.sqrt(shell_mags2[s])) < mag_tol:
                shell_ids[i] = s
                placed = True
                break
        if not placed:
            shell_mags2[n_shells_found] = m
            n_shells_found += 1
            shell_ids[i] = n_shells_found - 1

    keep = shell_ids < n_shells
    G_vecs = G_vecs[keep]

    return jnp.array(G_vecs)


def periodic_features(
    r: jnp.ndarray,
    lattice: jnp.ndarray,
    n_shells: int = 2,
    G_vecs: Optional[jnp.ndarray] = None,
    inv_lattice_T: Optional[jnp.ndarray] = None,
    lattice_metric: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Build periodic feature vector for a single electron coordinate.

    The feature vector consists of sin/cos of G · r (phase coordinates in the
    reciprocal basis) followed by a periodic norm of the fractional coordinate.

    Parameters
    ----------
    r : jnp.ndarray, shape (3,)
        Single electron coordinate in real space.
    lattice : jnp.ndarray, shape (3, 3)
        Rows are real-space primitive vectors a1, a2, a3.
    n_shells : int
        Number of reciprocal-lattice shells (used only when ``G_vecs`` is None).
    G_vecs : array-like or None, shape (n_G, 3)
        Precomputed G vectors.  If provided they are used directly to avoid
        recomputation inside vmap / jit.
    inv_lattice_T : array-like or None, shape (3, 3)
        Precomputed ``inv(lattice.T)``.  These are lattice constants independent
        of ``r``; passing them precomputed lifts the matrix inverse out of any
        surrounding vmap / grad / hessian autodiff graph.  When None it is
        computed here as before (backward compatible).
    lattice_metric : array-like or None, shape (3, 3)
        Precomputed ``(2*pi)**2 * (lattice @ lattice.T)``.  Lattice constant
        independent of ``r``.  When None it is computed here as before.

    Returns
    -------
    jnp.ndarray, shape (2*n_G + 1,)
        ``[sin(G₁·r), ..., cos(Gₙ·r), periodic_norm(r)]``

        The periodic norm follows the pattern from FermiNet's ``periodic_norm``
        (sin/cos of fractional coordinates contracted with the lattice metric),
        guaranteeing strict invariance under any lattice-vector translation.
    """
    if G_vecs is None:
        G_vecs = reciprocal_lattice_shells(lattice, n_shells)

    # Phase coordinates  G · r  (n_G,), already contains 2π in definition of G.
    phases = G_vecs @ r

    # sin/cos components  (2*n_G,)
    sine = jnp.sin(phases)
    cosine = jnp.cos(phases)

    # Periodic norm of the fractional coordinate.
    # For non-orthogonal lattices (rows = a_i), inv(L) @ a_j != e_j.
    # We use column-convention fractional coords: inv(L.T) @ r, where
    # inv(L.T) @ a_j = e_j.  Metric = (2*pi)^2 * (L @ L.T) = (2*pi)^2 * Gram matrix.
    # See periodic_norm in FermiNet's feature_layer.py for the derivation.
    pi2 = 2.0 * jnp.pi
    # inv(lattice.T) and the lattice metric are r-independent lattice constants.
    # Use precomputed values when supplied (lifts the inverse out of autodiff);
    # otherwise compute them here exactly as before (backward compatible).
    if inv_lattice_T is None:
        inv_lattice_T = jnp.linalg.inv(lattice.T)
    if lattice_metric is None:
        lattice_metric = (2.0 * jnp.pi) ** 2 * (lattice @ lattice.T)  # (3,3)
    r_frac_col = inv_lattice_T @ r                             # (3,)
    cos_2pfr = 1.0 - jnp.cos(pi2 * r_frac_col)                # (3,)
    sin_2pfr = jnp.sin(pi2 * r_frac_col)                      # (3,)
    cos_term = jnp.einsum('m,mn,n->', cos_2pfr, lattice_metric, cos_2pfr)
    sin_term = jnp.einsum('m,mn,n->', sin_2pfr, lattice_metric, sin_2pfr)
    r_norm = (1.0 / (2.0 * jnp.pi)) * jnp.sqrt(cos_term + sin_term)

    return jnp.concatenate([sine, cosine, r_norm[None]])


def periodic_features_batch(
    coords: jnp.ndarray, lattice: jnp.ndarray, n_shells: int = 2, ndim: int = 3
) -> jnp.ndarray:
    """Build periodic feature matrix over a batch of electron coordinates.

    Parameters
    ----------
    coords : jnp.ndarray, shape (n_elec, 3)
        Electron positions.
    lattice : jnp.ndarray, shape (3, 3)
        Rows are real-space primitive vectors a1, a2, a3.
    n_shells : int
        Number of reciprocal-lattice shells.
    ndim : int, optional
        Dimensionality for G-vector selection (passed to ``reciprocal_lattice_shells``).

    Returns
    -------
    jnp.ndarray, shape (n_elec, 2*n_G + 1)
        One feature vector per electron.
    """
    G_vecs = reciprocal_lattice_shells(lattice, n_shells, ndim=ndim)
    fn = lambda r: periodic_features(r, lattice, n_shells, G_vecs=G_vecs)
    return jax.vmap(fn)(coords)