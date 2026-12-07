"""Quasi-2D (Yeh-Berkowitz) Ewald adapter for the folx/JAX VMC path.

Graphene and other slab systems (vacuum in one direction) are QUASI-2D. Their
Coulomb summation MUST use the 2D formula in ``observables/ewald2d.py``; using
the 3D ``pbc/ewald.py`` EwaldSum on a slab is WRONG (the +0.26 Ha graphene bug,
nnqmc-dev skill section C).

This adapter exposes the 2D Ewald with the SAME interface the folx VMC path
already consumes from ``pbc.ewald.EwaldSum``, so ``train/folx_vmc.py`` needs NO
change:
  - ``.jinvvec`` / ``.jlatvec``  : JAX arrays for the JAX Metropolis PBC wrap
  - ``.energy(coords (nelec,3))`` : per-walker (ee, ei, ii) floats

Device (Gate 3): the physics delegates to ``observables.ewald2d.Ewald``
(numpy/cupy, CPU) exactly like the 3D EwaldSum path. It is called in the numpy
per-config loop in ``folx_vmc_train`` BEFORE the JAX loss (same, unavoidable
CPU->JAX transfer point as the 3D path); it never enters the autodiff graph.
"""
import numpy as np
import jax.numpy as jnp

from pyqmc.observables.ewald2d import Ewald as _Ewald2D
from pyqmc.configurations.coord import PeriodicConfigs


class Ewald2DAdapter:
    """Wrap ``observables.ewald2d.Ewald`` to match ``pbc.ewald.EwaldSum``'s
    folx-facing interface (``jinvvec``/``jlatvec`` + per-config ``energy``)."""

    def __init__(self, cell, gmax=200, nlatvec=1, alpha_scaling=5.0):
        self._e2d = _Ewald2D(cell, gmax=gmax, nlatvec=nlatvec,
                             alpha_scaling=alpha_scaling)
        self._latvec_np = np.asarray(cell.lattice_vectors())
        # Same convention as pbc.ewald.EwaldSum (lines 67-68): full 3x3 lattice
        # for the JAX Metropolis wrap. Wrapping the vacuum (z) direction is
        # harmless -- electrons stay inside the slab, minimum image is a no-op.
        self.jlatvec = jnp.asarray(self._latvec_np)
        self.jinvvec = jnp.linalg.inv(self.jlatvec)

    def energy(self, elec_coords):
        """(nelec, 3) single walker -> (ee, ei, ii) floats. Mirrors
        ``EwaldSum.energy`` so ``folx_vmc_train`` can sum the tuple unchanged."""
        cfg = np.asarray(elec_coords)[np.newaxis]          # (1, nelec, 3)
        configs = PeriodicConfigs(cfg, self._latvec_np)
        ee, ei, ii = self._e2d.energy(configs)             # ee,ei: (1,), ii: scalar
        ii_array = np.asarray(ii)
        if ii_array.size != 1:
            raise ValueError(
                "Ewald2D ion-ion energy must contain exactly one value; "
                f"got shape {ii_array.shape}.")
        return (float(np.asarray(ee)[0]), float(np.asarray(ei)[0]),
                float(ii_array.item()))
