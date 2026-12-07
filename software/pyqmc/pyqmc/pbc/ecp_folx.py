"""ECP potential for the folx-unified VMC path (Solution A: ccECP pseudopotential).

The folx training loop only has a raw ``log_psi(params, xyz)`` closure, not a
pyqmc ``WaveFunction`` object, so pyqmc's ECPAccumulator (which needs
``wf.testvalue``) can't be used directly. This module bridges the gap with a
thin wf-shim whose ``testvalue`` computes the SIGNED ratio psi(R')/psi(R) from a
batched signed log-psi evaluator, and reuses the *unchanged* ECPAccumulator for
all the heavy lifting (v_l radial functions, spherical quadrature P_l, move
downselection, local + nonlocal assembly, PBC min-image via PeriodicConfigs).

The returned ECP energy is a per-config numpy array added to the VMC potential
(stop-gradient, exactly like Ewald) -- it never enters the folx autodiff graph.
"""
import numpy as np

from pyqmc.observables.jax_ecp import ECPAccumulator
from pyqmc.configurations.coord import PeriodicConfigs, OpenConfigs


class _WFShim:
    """Minimal wf presenting (.dtype, .testvalue) to ECPAccumulator.

    Backed by ``signed_batched(params, coords)`` where coords is (M, N, 3) and
    the return is ``(signs (M,), logabs (M,))`` = (sign psi, log|psi|). Real
    Gamma-point wavefunction -> dtype float."""

    dtype = float

    def __init__(self, params, signed_batched, base_coords):
        self.params = params
        self.signed_batched = signed_batched
        self.base = np.asarray(base_coords)               # (nconf, N, 3)
        nconf, N, _ = self.base.shape
        s, la = signed_batched(params, self.base)          # (nconf,), (nconf,)
        self._s0 = np.asarray(s)
        self._la0 = np.asarray(la)
        self._N = N

    def testvalue(self, e, epos, mask=None):
        """psi(R with electron e -> epos)/psi(R). epos.configs: (nconf, naip, 3).
        Returns (ratio,) with ratio (nconf, naip), sign included."""
        newpos = np.asarray(epos.configs)                  # (nconf, naip, 3)
        nconf, naip, _ = newpos.shape
        # broadcast base over aux points, overwrite electron e
        allc = np.repeat(self.base[:, None, :, :], naip, axis=1)  # (nconf,naip,N,3)
        allc[:, :, e, :] = newpos
        flat = allc.reshape(nconf * naip, self._N, 3)
        s, la = self.signed_batched(self.params, flat)
        s = np.asarray(s).reshape(nconf, naip)
        la = np.asarray(la).reshape(nconf, naip)
        ratio = s * self._s0[:, None] * np.exp(la - self._la0[:, None])
        return (ratio,)


class FolxECP:
    """ECP energy provider for the folx VMC loop.

    Usage:
        ecp = FolxECP(cell, log_psi.signed_batched)
        e_ecp = ecp.energy(params, coords_np)   # (nconf,) numpy, stop-gradient

    ``signed_batched(params, coords)`` -> (signs, logabs); coords (M,N,3).
    For periodic ``cell`` a PeriodicConfigs (min-image) is built; for a molecule
    an OpenConfigs is used. ``deterministic=True`` (stochastic_rotation=False +
    evaluate ALL aux points) makes the ECP energy reproducible -- required for
    the consistency check against classical pyqmc; the production run can use the
    default stochastic downselection for speed."""

    def __init__(self, cell, signed_batched, naip=None, deterministic=False):
        self.cell = cell
        self.signed_batched = signed_batched
        self._periodic = hasattr(cell, "lattice_vectors")
        self.lvecs = np.asarray(cell.lattice_vectors()) if self._periodic else None
        if deterministic:
            # no random rotation + huge deterministic budget -> all aux points,
            # no random selection: exactly reproducible, matches full-sum classical.
            self.acc = ECPAccumulator(cell, naip=naip, stochastic_rotation=False,
                                      nselect_deterministic=10**6, nselect_random=0)
        else:
            self.acc = ECPAccumulator(cell, naip=naip)

    def _make_configs(self, coords_np):
        if self._periodic:
            return PeriodicConfigs(coords_np, self.lvecs)
        return OpenConfigs(coords_np)

    def energy(self, params, coords_np):
        """Return the ECP energy (1D array, nconf).
        
        ECP energy must be real (observable). K-point wavefunction is complex,
        but ECP expectation value naturally has zero imaginary part.
        """
        coords_np = np.asarray(coords_np)
        configs = self._make_configs(coords_np)
        # ECPAccumulator reads configs.configs (PBC-enforced); build the shim on
        # the SAME wrapped coords so base psi and moved psi are consistent.
        wf = _WFShim(params, self.signed_batched, configs.configs)
        ecp_energy = self.acc(configs, wf)
        # Take real part of final result (imaginary part should be ~0)
        return np.real(np.asarray(ecp_energy))           # (nconf,)
