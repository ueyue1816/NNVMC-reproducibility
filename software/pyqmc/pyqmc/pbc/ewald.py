# Adapted from DeepSolid (MIT License, Lucas K Wagner)
# Ported for use with PyQMC configs format and JAX differentiability.

import logging

import jax
import jax.numpy as jnp
import numpy as np


def dist_i(jlatvec, jinvvec, atom_coords, elec_coords):
    """Minimal image distance between atoms and electrons.

    Args:
        jlatvec: lattice vectors (3, 3)
        jinvvec: inverse lattice vectors (3, 3)
        atom_coords: atomic positions (natom, 3)
        elec_coords: electron positions (nelec, 3)

    Returns:
        displacement vectors with shape (nelec, natom, 3)
    """
    d1 = elec_coords[:, None, :] - atom_coords[None, :, :]
    frac = jnp.einsum("ijk,lk->ijl", d1, jinvvec)
    wrapped = (frac + 0.5) % 1.0 - 0.5
    return jnp.einsum("ijk,lk->ijl", wrapped, jlatvec)


def dist_matrix(jinvvec, jlatvec, coords):
    """Minimal image distance matrix for electron-electron pairs.

    Returns displacement vectors with shape (nelec, nelec, 3).
    Diagonal is zeroed.
    """
    d1 = coords[:, None, :] - coords[None, :, :]
    frac = jnp.einsum("ijk,lk->ijl", d1, jinvvec)
    wrapped = (frac + 0.5) % 1.0 - 0.5
    disp = jnp.einsum("ijk,lk->ijl", wrapped, jlatvec)
    eye3d = jnp.eye(disp.shape[0])[:, :, None]
    return disp * (1.0 - eye3d)


class EwaldSum:
    r"""3D Ewald summation for periodic Coulomb energy.

    Splits the Coulomb interaction into three contributions:
      - electron-ion (attractive)
      - electron-electron (repulsive)
      - ion-ion (constant, repulsive between ions)

    The ion-ion part is precomputed in __init__.  The electron-dependent
    part splits into real-space (erfc-screened) and reciprocal-space
    (Fourier) sums.

    Args:
        cell: a PySCF pbc.gto.Cell object
        ewald_gmax: reciprocal-space G-vector cutoff (default 200)
        nlatvec: real-space image summation range (default 1)
    """

    def __init__(self, cell, ewald_gmax=200, nlatvec=1):
        self.atom_coords = jnp.asarray(cell.atom_coords())
        self.atom_charges = jnp.asarray(cell.atom_charges())
        self.latvec = jnp.asarray(cell.lattice_vectors())

        # Pre-compute for JAX branch (used in energy(), differentiable)
        self.jinvvec = jnp.linalg.inv(self.latvec)
        self.jlatvec = self.latvec

        # --- Lattice displacement vectors (real-space PBC images) ---
        XYZ = jnp.meshgrid(*[jnp.arange(-nlatvec, nlatvec + 1)] * 3, indexing="ij")
        xyz = jnp.stack(XYZ, axis=-1).reshape((-1, 3))
        self.lattice_displacements = jnp.asarray(jnp.dot(xyz, self.latvec))

        # --- G-vectors, weights, alpha ---
        self._setup_reciprocal(ewald_gmax)

        # --- Ion-ion constant and other constants ---
        self._setup_constants()

        logging.info(
            f"EwaldSum: alpha={float(self.alpha):.4f}, "
            f"G-points={self.gpoints.shape[0]}, "
            f"ion_ion={float(self.ion_ion):.6f}"
        )

    # ------------------------------------------------------------------
    # Pre-computation (NumPy is fine, happens once)
    # ------------------------------------------------------------------

    def _setup_reciprocal(self, ewald_gmax):
        cellvolume = float(jnp.linalg.det(self.latvec))
        recvec = jnp.linalg.inv(self.latvec).T

        # Determine alpha: scale to smallest reciprocal lattice dimension
        smallestheight = float(jnp.amin(1.0 / jnp.linalg.norm(recvec, axis=1)))
        self.alpha = 5.0 / smallestheight

        # Build G-points from three non-overlapping meshes to avoid (0,0,0)
        gpts = [
            tuple(jnp.meshgrid(
                jnp.arange(1, ewald_gmax + 1),
                *[jnp.arange(-ewald_gmax, ewald_gmax + 1)] * 2,
                indexing="ij"),
            ),
            tuple(jnp.meshgrid(
                jnp.asarray([0]),
                jnp.arange(1, ewald_gmax + 1),
                jnp.arange(-ewald_gmax, ewald_gmax + 1),
                indexing="ij"),
            ),
            tuple(jnp.meshgrid(
                jnp.asarray([0]), jnp.asarray([0]),
                jnp.arange(1, ewald_gmax + 1),
                indexing="ij"),
            ),
        ]

        all_gpoints, all_gweight = [], []
        for mesh in gpts:
            gp, gw = select_big(mesh, cellvolume, recvec, self.alpha)
            all_gpoints.append(gp)
            all_gweight.append(gw)

        self.gpoints = jnp.concatenate(all_gpoints, axis=0)
        self.gweight = jnp.concatenate(all_gweight, axis=0)

    def _setup_constants(self):
        cellvolume = float(jnp.linalg.det(self.latvec))
        i_sum = float(jnp.sum(self.atom_charges))
        ii_sum2 = float(jnp.sum(self.atom_charges ** 2))
        ii_sum = (i_sum ** 2 - ii_sum2) / 2.0

        self.i_sum = i_sum
        self.ijconst = -jnp.pi / (cellvolume * self.alpha ** 2)
        self.squareconst = -self.alpha / jnp.sqrt(jnp.pi) + self.ijconst / 2.0
        self.ii_const = ii_sum * self.ijconst + ii_sum2 * self.squareconst

        # Ion-ion energy (constant w.r.t. electron positions)
        self.ion_ion = self._ewald_ion()

    def _ewald_ion(self):
        """Precompute ion-ion Coulomb energy (constant, independent of electrons)."""

        natom = len(self.atom_charges)

        # --- Real-space part ---
        if natom <= 1:
            ion_ion_real = 0.0
        else:
            ion_dists = dist_matrix(
                np.asarray(self.jinvvec), np.asarray(self.jlatvec),
                np.asarray(self.atom_coords),
            )
            rvec = ion_dists[None, :, :, :] + self.lattice_displacements[:, None, None, :]
            r = jnp.linalg.norm(rvec, axis=-1)
            charge_ij = self.atom_charges[:, None] * self.atom_charges[None, :]
            ion_ion_real = float(
                jnp.sum(jnp.triu(charge_ij * jax.lax.erfc(self.alpha * r) / r, k=1))
            )

        # --- Reciprocal-space part ---
        GdotR = jnp.dot(self.gpoints, self.atom_coords.T)
        self.ion_exp = jnp.dot(jnp.exp(1j * GdotR), self.atom_charges)
        ion_ion_rec = float(jnp.dot(self.gweight, jnp.abs(self.ion_exp) ** 2))

        return float(ion_ion_real) + ion_ion_rec

    # ------------------------------------------------------------------
    # JAX-differentiable energy (no PySCF / numpy calls here)
    # ------------------------------------------------------------------

    def _real_cij(self, dists):
        """Compute real-space Ewald 1/r summed over PBC images.

        Args:
            dists: displacement vectors with broadcastable dims,
                  last axis is the spatial dimension (3).
                  e.g. (nelec, natom, 3) or (nelec, nelec, 3).

        Returns:
            Real-space Coulomb sum with shape matching ``dists`` minus last axis,
            with an extra axis for lattice images that is then summed over.
        """
        r = jnp.linalg.norm(
            dists[..., None, :] + self.lattice_displacements[None, None, None, :, :],
            axis=-1,
        )
        return jnp.sum(jax.lax.erfc(self.alpha * r) / r, axis=-1)

    def energy(self, elec_coords):
        """Electron-dependent Coulomb energy via Ewald summation.

        Args:
            elec_coords: electron positions with shape (nelec, 3).

        Returns:
            (ee, ei, ii) — electron-electron, electron-ion, and ion-ion
            contributions.  ``ii`` is a scalar constant precomputed in __init__.
        """
        nelec = elec_coords.shape[0]

        # --- Real-space electron-ion ---
        ei_dists = dist_i(self.jlatvec, self.jinvvec,
                          self.atom_coords, elec_coords)  # (nelec, natom, 3)
        ei_cij = self._real_cij(ei_dists)
        ei_real = float(jnp.sum(-self.atom_charges[None, :] * ei_cij))

        # --- Real-space electron-electron ---
        if nelec > 1:
            ee_dists = dist_matrix(self.jinvvec, self.jlatvec, elec_coords)
            rvec = ee_dists[None, :, :, :] + self.lattice_displacements[:, None, None, :]
            r = jnp.linalg.norm(rvec, axis=-1)
            ee_real = float(jnp.sum(jnp.triu(jax.lax.erfc(self.alpha * r) / r, k=1)))
        else:
            ee_real = 0.0

        # --- Reciprocal-space electron contributions ---
        ee_recip, ei_recip = self._reciprocal_space_electron(elec_coords)

        ee = ee_real + ee_recip
        ei = ei_real + ei_recip

        # --- Add constant offsets ---
        ee += nelec * (nelec - 1) / 2.0 * self.ijconst + nelec * self.squareconst
        ei += -nelec * self.i_sum * self.ijconst
        ii = self.ion_ion + self.ii_const

        return float(ee), float(ei), ii

    def _reciprocal_space_electron(self, elec_coords):
        """Reciprocal-space contributions for electron-electron and electron-ion.

        Returns:
            (ee_recip, ei_recip) — both scalars.
        """
        nelec = elec_coords.shape[0]

        # Phase factors: G · r_e
        e_GdotR = jnp.einsum("ik,jk->ij", elec_coords, self.gpoints)
        sum_e_sin = jnp.sin(e_GdotR).sum(axis=0)
        sum_e_cos = jnp.cos(e_GdotR).sum(axis=0)

        ee_recip = float(jnp.dot(sum_e_sin ** 2 + sum_e_cos ** 2, self.gweight))

        # Ion-electron cross term
        coscos_sinsin = -(
            self.ion_exp.real * sum_e_cos + self.ion_exp.imag * sum_e_sin
        )
        ei_recip = float(2.0 * jnp.dot(coscos_sinsin, self.gweight))

        return ee_recip, ei_recip


def select_big(gpts, cellvolume, recvec, alpha):
    """Select G-vectors above a weight threshold.

    Args:
        gpts: tuple of 3 ndarrays from ``jnp.meshgrid`` — integer grid indices.
        cellvolume: simulation cell volume (float).
        recvec: 3x3 reciprocal lattice vectors.
        alpha: Ewald splitting parameter (float).

    Returns:
        (gpoints, gweight) filtered by ``gweight > 1e-12``.
    """
    # Stack grid arrays: (3, d1, d2, d3) -> (d1, d2, d3, 3)
    gpts_stacked = jnp.stack(gpts, axis=0)
    gpts_flat = jnp.moveaxis(gpts_stacked, 0, -1)
    gpoints = (gpts_flat @ recvec) * (2.0 * jnp.pi)  # (d1, d2, d3, 3)
    gsquared = jnp.sum(gpoints ** 2, axis=-1)
    gweight = 4.0 * jnp.pi * jnp.exp(-gsquared / (4.0 * alpha ** 2))
    gweight /= cellvolume * gsquared

    keep = gweight > 1e-12
    return gpoints[keep], gweight[keep]


def local_coulomb_energy(elec_coords, ewald):
    """Total Coulomb potential energy for one electron configuration.

    Args:
        elec_coords: electron positions (nelec, 3).
        ewald: an ``EwaldSum`` instance.

    Returns:
        ``ee + ei + ii`` — total Coulomb energy (scalar).
    """
    ee, ei, ii = ewald.energy(elec_coords)
    return ee + ei + ii