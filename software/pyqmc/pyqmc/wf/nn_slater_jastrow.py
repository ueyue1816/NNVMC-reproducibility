"""Neural-network augmented Slater-Jastrow wave function for PBC systems.

Wave function form:
    Psi(r) = J_analytic(r) * det_up[phi_i(r_j) * (1 + f_NN(r_j))] * det_dn[...]

where:
    - phi_i are PySCF Gamma-point RHF orbitals (real, single k-point)
    - f_NN(r) is the one-body NN correction (nn_models.py)
    - J_analytic is an optional PyQMC JastrowSpin instance

Mirror the PyQMC Slater interface so this class works as a drop-in replacement
for vmc_worker / vmc.
"""

import numpy as np
import pyqmc.gpu as gpu
import pyqmc.pyscftools
import pyqmc.wf.orbitals
from pyqmc.wf.nn_models import apply_fnn, apply_fnn_batch


class NNSlaterJastrow:
    """Single-determinant NN-corrected Slater-Jastrow for Gamma-point PBC."""

    def __init__(
        self,
        mol,
        mf,
        fnn_params,
        fnn_model,
        lattice,
        jastrow=None,
        n_shells=2,
        eval_gto_precision=None,
        evaluate_orbitals_with="pyscf",
    ):
        """
        Args:
            mol: pyscf cell / supercell object.
            mf: pyscf RHF mean-field object.
            fnn_params: Flax params PyTree (from init_fnn).
            fnn_model: FNNModel instance.
            lattice: jnp array (3,3), real-space lattice vectors (rows).
            jastrow: optional PyQMC JastrowSpin instance.
            n_shells: number of reciprocal lattice shells for periodic features.
            eval_gto_precision: passed to orbital evaluator for rcut estimation.
            evaluate_orbitals_with: 'pyscf' or 'numba'.
        """
        self._mol = mol
        self._nelec = mol.nelec
        self.fnn_params = fnn_params
        self.fnn_model = fnn_model
        self.lattice = lattice
        self.n_shells = n_shells
        self.jastrow = jastrow
        self.eval_gto_precision = eval_gto_precision
        self.myparameters = {}

        # Build orbital evaluator (same as Slater)
        (
            self.myparameters["det_coeff"],
            self._det_occup,
            self._det_map,
            self.orbitals,
        ) = pyqmc.pyscftools.orbital_evaluator_from_pyscf(
            mol,
            mf,
            mc=None,
            twist=0,
            determinants=None,
            tol=-1,
            eval_gto_precision=eval_gto_precision,
            evaluate_orbitals_with=evaluate_orbitals_with,
        )
        self.parameters = {"fnn_params": fnn_params}

        # Gamma-point RHF => real orbitals
        self.dtype = float
        self.get_phase = gpu.cp.sign

        # GTO evaluation keys
        if mol.cart:
            self._gtoval = "GTOval_cart"
            self._gtoval_deriv1 = "GTOval_cart_deriv1"
            self._gtoval_deriv2 = "GTOval_cart_deriv2"
        else:
            self._gtoval = "GTOval_sph"
            self._gtoval_deriv1 = "GTOval_sph_deriv1"
            self._gtoval_deriv2 = "GTOval_sph_deriv2"

    # ------------------------------------------------------------------
    # Core wave-function methods (mirroring PyQMC Slater)
    # ------------------------------------------------------------------

    def recompute(self, configs):
        """Compute wave function values from scratch.

        Returns (phase, log|Psi|) as a tuple of numpy arrays.
        """
        nconf, nelec, ndim = configs.configs.shape

        # Evaluate atomic orbitals at all electron positions.
        # For Gamma-point PBC the evaluator flattens coords to (nconf*nelec, 3),
        # so aos comes back as (1, nconf*nelec, nao) -- FLATTENED. We MUST
        # reshape to (1, nconf, nelec, nao) before slicing the electron axis,
        # exactly as stock slater.py:233 does. Failing to reshape (the previous
        # bug) caused aos[:, 0:1, :] to grab config-0 electron-0 and broadcast
        # that single frozen orbital across every config (job 69975).
        aos = np.asarray(self.orbitals.aos(self._gtoval, configs))
        self._aovals = aos.reshape(-1, nconf, nelec, aos.shape[-1])  # (1, nconf, nelec, nao)
        nmo_s = [self.orbitals.nmo()[s] for s in (0, 1)]

        self._dets = [None, None]
        self._inverse = [None, None]

        for s in (0, 1):
            begin = self._nelec[0] * s
            end = self._nelec[0] + self._nelec[1] * s
            nelec_s = self._nelec[1] if s == 1 else self._nelec[0]

            # Slice the ELECTRON axis (axis 2) of the reshaped 4D aovals, then
            # evaluate MOs. For the single Gamma k-point the evaluator folds the
            # k-axis, returning per-config mo of shape (nconf, nelec_s, nmo_s)
            # (verified empirically against the h2chain gth-szv cell). Each
            # config now carries its OWN orbitals -- no more config-0 freeze.
            mo = np.asarray(self.orbitals.mos(self._aovals[:, :, begin:end, :], s))
            # mo shape: (nconf, nelec_s, nmo_s)

            # Neural-network correction factor (1 + f_NN) per (config, electron)
            fnn_coords = configs.configs[:, begin:end, :]  # (nconf, nelec_s, 3)
            g = self._fnn_correction(nconf, nelec_s, fnn_coords)  # (nconf, nelec_s)

            # Apply correction: mo_nn[c, i, :] = mo[c, i, :] * g[c, i]
            mo_nn = mo * g[:, :, np.newaxis]  # (nconf, nelec_s, nmo_s)

            # For single-determinant: use occupied orbitals directly.
            # occ indexes the ORBITAL axis (axis 2), NOT the electron axis.
            # Indexing the electron axis (the old `mo_nn[:, occ, :]`) is wrong
            # and would corrupt the determinant whenever nmo_s > 1; it was only
            # coincidentally correct while nmo_s == 1.
            occ = [int(x) for x in (self._det_occup[s][0] if isinstance(self._det_occup[s][0], (list, np.ndarray)) else self._det_occup[s])]
            mo_occ = mo_nn[:, :, occ]  # (nconf, nelec_s, nelec_s) -- square matrix

            sign, logdet = np.linalg.slogdet(mo_occ)
            inv = np.linalg.inv(mo_occ)  # (nconf, nelec_s, nelec_s)
            inv = np.clip(inv, -1e8, 1e8)

            self._dets[s] = (sign, logdet)
            self._inverse[s] = inv

        # Jastrow recompute
        if self.jastrow is not None:
            self.jastrow.recompute(configs)

        return self.value()

    def value(self):
        """Return the wave function value as (phase, log|Psi|).

        Both phase and log|Psi| are numpy arrays of shape (nconf,).
        """
        sign_up = self._dets[0][0]
        sign_dn = self._dets[1][0]
        logdet_up = self._dets[0][1]
        logdet_dn = self._dets[1][1]

        phase = np.squeeze(sign_up * sign_dn)
        logval = np.squeeze(logdet_up + logdet_dn)

        if self.jastrow is not None:
            j_phase, j_logval = self.jastrow.value()
            phase = phase * np.squeeze(j_phase)
            logval = logval + np.squeeze(j_logval)

        return (phase, logval)

    def testvalue(self, e, epos, mask=None):
        """Ratio of Psi(new) / Psi(old) when electron e moves to epos.

        Returns:
            ratio: numpy array (nconf,) of Psi(epos) / Psi(r_e).
            saved_values: tuple (ao, mo) for updateinternals.
        """
        if mask is None:
            mask = np.ones(epos.configs.shape[0], dtype=bool)

        s = int(e >= self._nelec[0])
        eeff = e - s * self._nelec[0]

        ao = self.orbitals.aos(self._gtoval, epos, mask)

        mo = self.orbitals.mos(ao, s)

        # mo shape: (nconf_masked, nmo_s)
        # For multi-det, pick occupied orbitals
        occ = [int(x) for x in (self._det_occup[s][0] if isinstance(self._det_occup[s][0], (list, np.ndarray)) else self._det_occup[s])]
        mo = mo[:, occ]  # (nconf_masked, nelec_s)

        # NN correction for new electron position
        g_new = self._fnn_correction_single(epos.configs[mask])  # (nconf_masked,)
        mo_new = mo * g_new[:, np.newaxis]  # (nconf_masked, nelec_s)

        # Sherman-Morrison ratio (single-determinant simplification)
        inv_row = self._inverse[s][mask, :, eeff]  # (nconf_masked, nelec_s)
        ratio = np.einsum("ci,ci->c", mo_new, inv_row)

        # Multiply by jastrow ratio
        if self.jastrow is not None:
            j_ratio, _ = self.jastrow.testvalue(e, epos, mask)
            ratio = ratio * j_ratio

        return ratio, (ao, mo)

    def gradient_value(self, e, epos):
        """Gradient of log|Psi| and wave function ratio at new position.

        Args:
            e: electron index.
            epos: electron position object (nconf, 3).

        Returns:
            derivatives: numpy (3, nconf) gradient of log|Psi| w.r.t. epos.
            values: numpy (nconf,) ratio Psi(epos)/Psi(r_e).
            saved_values: tuple (aograd, mograd) for updateinternals.
        """
        s = int(e >= self._nelec[0])
        eeff = e - s * self._nelec[0]

        # AO gradient at new position: (4, nconf, nao) for spherical
        aograd = self.orbitals.aos(self._gtoval_deriv1, epos)

        # MO gradient: (4, nconf, nmo_s) -> pick occupied orbitals
        # mograd[d, c, i] = d_phi_i(r_e)/dx_d at new position
        mograd = self.orbitals.mos(aograd, s)
        occ = [int(x) for x in (self._det_occup[s][0] if isinstance(self._det_occup[s][0], (list, np.ndarray)) else self._det_occup[s])]
        mograd = mograd[:, :, occ]  # (4, nconf, nelec_s)

        if isinstance(mograd, gpu.cp.ndarray):
            mograd = gpu.asnumpy(mograd)

        # Base mo (no NN) at new position — for a single electron this is (nconf, nmo_s)
        ao_base = self.orbitals.aos(self._gtoval, epos)
        mo_base = self.orbitals.mos(ao_base, s)
        mo_base = mo_base[:, occ]  # (nconf, nelec_s), phi_i(r_e)
        if isinstance(mo_base, gpu.cp.ndarray):
            mo_base = gpu.asnumpy(mo_base)

        inv = self._inverse[s]  # (nconf, nelec_s, nelec_s)

        # NN correction (1 + f_NN) evaluated ONLY at electron e's new position
        g_e = self._fnn_correction_single(epos.configs)  # (nconf,)

        # NN gradient df_NN/dr evaluated ONLY at electron e's new position
        grad_f_e = self._fnn_grad_batch(epos.configs)  # (nconf, 3)

        # --------------------------------------------------------------------------
        # Numerator for the log-gradient: d[det(mo*(1+f))]/dr_e
        #
        # For the determinant with row eeff replaced, the wave function is:
        #   ratio[c] = sum_j inv[c, eeff, j] * mo_base[c, j] * g_e[c]
        #
        # The gradient w.r.t. electron e's position (direction d):
        #   numer[c,d] = sum_i inv[c, eeff, i] *
        #                [ g_e[c] * mograd[d,c,i] + mo_base[c,i] * grad_f_e[c,d] ]
        #
        # The log-gradient = numer / ratio   (after dividing out the base)
        # --------------------------------------------------------------------------

        # Corrected orbital values for electron e: phi_i(r_e) * (1+f_NN(r_e))
        mo_e_corrected = mo_base * g_e[:, np.newaxis]  # (nconf, nelec_s)

        # Ratio (value): det with row eeff replaced by corrected values
        values = np.einsum("ci,cji->c", mo_e_corrected, inv)  # (nconf,)

        # Numerator for gradient:
        #   numer[c,d] = sum_i inv[c, eeff, i] *
        #                [ g_e[c]*mograd[d,c,i] + mo_base[c,i]*grad_f_e[c,d] ]
        # = g_e * sum_i inv[c, eeff, i] * mograd[d, c, i]  +
        #   sum_i inv[c, eeff, i] * mo_base[c, i] * grad_f_e[c, d]

        inv_row = inv[:, :, eeff]  # (nconf, nelec_s)

        # Term 1: g_e * mograd @ inv_row, contracted over orbital index
        # mograd[1:, c, i] * inv[c, i]
        t1 = np.einsum("dci,ci->dc", mograd[1:], inv_row) * g_e[np.newaxis, :]  # (3, nconf)

        # Term 2: mo_base @ inv_row * grad_f_e, contracted over orbital index
        inner = np.einsum("ci,ci->c", mo_base, inv_row)  # (nconf,)
        t2 = inner[:, np.newaxis] * grad_f_e  # (nconf, 1) * (nconf, 3) -> (nconf, 3)

        numer = t1 + t2.T  # (3, nconf)

        # Log-gradient = numer / values
        derivatives = numer / values[np.newaxis, :]  # (3, nconf)

        # NaN/Inf protection
        derivatives[~np.isfinite(derivatives)] = 0.0
        values[~np.isfinite(values)] = 1.0

        # Jastrow contribution
        if self.jastrow is not None:
            j_deriv, j_val, _ = self.jastrow.gradient_value(e, epos)
            derivatives += j_deriv
            values *= j_val

        return derivatives, values, (aograd, mograd)

    def updateinternals(self, e, epos, configs, mask=None, saved_values=None):
        """Update internals after electron e moves to epos.

        Uses Sherman-Morrison update on the inverse determinant matrix.
        """
        if mask is None:
            mask = np.ones(configs.configs.shape[0], dtype=bool)

        s = int(e >= self._nelec[0])
        eeff = e - s * self._nelec[0]

        # Check for singular determinants
        if np.any(np.abs(self._dets[s][1]) > 300):
            self.recompute(configs)
            return

        # Extract occupied orbital indices
        occ = [int(x) for x in (self._det_occup[s][0] if isinstance(self._det_occup[s][0], (list, np.ndarray)) else self._det_occup[s])]

        if saved_values is None:
            ao = self.orbitals.aos(self._gtoval, epos, mask)
            mo = self.orbitals.mos(ao, s)  # (nconf_masked, nmo_s) or similar
        else:
            ao, mo = saved_values
            # mo from gradient_value is the MO gradient shape: (4, nconf, nelec_s)
            # where mo[0] is the value part. Extract it.
            if mo.ndim == 3 and mo.shape[0] == 4:
                mo = mo[0]  # base MO values: (nconf, nelec_s)
            # Apply mask
            if mask is not None:
                if hasattr(epos, 'configs'):
                    mo = mo[mask]
            else:
                mo = mo

        # Select occupied orbitals if mo has more columns than occupied
        if mo.ndim >= 2 and mo.shape[-1] > len(occ):
            mo_occ = mo[:, occ]  # (nconf_masked, nelec_s)
        else:
            mo_occ = mo

        # NN correction for the moved electron at its new position
        if hasattr(epos, 'configs'):
            e_pos = epos.configs[mask] if mask is not None else epos.configs
        else:
            # epos is likely an array (nconf, 3)
            e_pos = epos[mask] if mask is not None and hasattr(epos, '__getitem__') else epos
        g = self._fnn_correction_single(e_pos)  # (nconf_masked,)
        mo_nn = mo_occ * g[:, np.newaxis]

        # Sherman-Morrison update (single-determinant)
        inv = self._inverse[s][mask]  # (nconf_masked, nelec_s, nelec_s)
        ratio, inv_new = _sherman_morrison_row(eeff, inv, mo_nn)

        # Update stored inverse and determinant values
        self._inverse[s][mask] = inv_new
        self._dets[s][0][mask] *= np.sign(ratio)
        self._dets[s][1][mask] += np.log(np.abs(ratio))

        # Update jastrow
        if self.jastrow is not None:
            j_saved = None
            if saved_values is not None and len(saved_values) == 2:
                # gradient_value returns (aograd, mograd), not jastrow-safe
                # so recompute jastrow updateinternals without saved_values
                pass
            self.jastrow.updateinternals(e, epos, configs, mask=mask, saved_values=j_saved)

    def gradient_laplacian(self, e, epos):
        """Compute gradient and Laplacian of log|Psi| w.r.t. electron e's position.

        Uses the product rule: nabla^2(phi*g) = g*nabla^2(phi) + 2*nabla(phi)*nabla(g) + phi*nabla^2(g)
        where g = 1 + f_NN(r_e).

        Args:
            e: global electron index
            epos: Electron object, epos.configs shape (nconf, 3)

        Returns:
            grad: (3, nconf) -- gradient of log|Psi| w.r.t. epos
            lap:  (nconf,)   -- Laplacian of log|Psi|
        """
        import jax
        import jax.numpy as jnp
        from pyqmc.wf.laplacian_utils import laplacian_product_rule
        from pyqmc.wf.periodic_features import reciprocal_lattice_shells, periodic_features

        s = int(e >= self._nelec[0])
        eeff = e - s * self._nelec[0]
        nconf = epos.configs.shape[0]

        # --- 1. PySCF deriv2 AOs at epos ---
        # ao shape: (5, nconf, nao) — cell_eval_gto truncates deriv2 to 5 components
        # index 0: value; 1,2,3: grad x,y,z; 4: Laplacian (xx+yy+zz already summed)
        ao = self.orbitals.aos(self._gtoval_deriv2, epos)
        mo = self.orbitals.mos(ao, s)  # (5, nconf, nmo_s)

        # Occupied orbital indices for this spin
        occ = self._det_occup[s][0] if isinstance(
            self._det_occup[s][0], (list, np.ndarray)) else self._det_occup[s]

        # Extract components
        # Extract components — PBC evaluator may return (nelec_s, nconf); reshape to (nconf, nelec_s)
        nelec_s = len(occ)
        mo_val  = np.asarray(mo[0, :, occ]).reshape(nconf, nelec_s)
        mo_grad = np.asarray(mo[1:4, :, occ]).reshape(3, nconf, nelec_s)
        mo_lap  = np.asarray(mo[4, :, occ]).reshape(nconf, nelec_s)

        # --- 2. f_NN value, gradient, Laplacian at epos ---
        G_vecs = reciprocal_lattice_shells(self.lattice, self.n_shells)

        # P4-A: hoist r-independent lattice constants out of the vmap/grad/hessian
        # autodiff graph.  inv(lattice.T) and the (2π)²·(L@Lᵀ) metric do not depend
        # on r, so recomputing them inside _fnn_single caused ~12× redundant matrix
        # inversions per electron per config.  Precomputing here is numerically
        # identical (same constants fed into periodic_features).
        inv_lattice_T = jnp.linalg.inv(self.lattice.T)
        lattice_metric = (2.0 * jnp.pi) ** 2 * (self.lattice @ self.lattice.T)

        def _fnn_single(r):
            feat = periodic_features(
                r, self.lattice, self.n_shells, G_vecs=G_vecs,
                inv_lattice_T=inv_lattice_T, lattice_metric=lattice_metric,
            )
            return self.fnn_model.apply({"params": self.fnn_params}, feat)

        coords_jax = jnp.array(epos.configs, dtype=jnp.float32)

        # Batch compute: value, grad, lap of f_NN at each config's electron-e position
        g_vals  = np.array(jax.vmap(_fnn_single)(coords_jax))           # (nconf,)
        g_grads = np.array(jax.vmap(jax.grad(_fnn_single))(coords_jax)) # (nconf, 3)
        g_laps  = np.array(jax.vmap(
            lambda r: jnp.trace(jax.hessian(_fnn_single)(r))
        )(coords_jax))                                                    # (nconf,)

        g = 1.0 + g_vals  # (nconf,)

        # --- 3. Product rule: nabla^2(phi_i * g) ---
        # laplacian_product_rule expects:
        #   phi (nconf, nelec_s), grad_phi (nconf, 3, nelec_s),
        #   lap_phi (nconf, nelec_s), g (nconf,), grad_g (nconf,3), lap_g (nconf,)
        grad_phi = np.transpose(mo_grad, (1, 0, 2))  # (nconf, 3, nelec_s)
        lap_mo_nn = laplacian_product_rule(
            mo_val, grad_phi, mo_lap, g, g_grads, g_laps
        )  # (nconf, nelec_s)

        # Gradient of (phi_i * g): g*nabla(phi_i) + phi_i*nabla(g)
        # shape: (nconf, 3, nelec_s)
        grad_mo_nn = (
            g[:, np.newaxis, np.newaxis] * grad_phi
            + mo_val[:, np.newaxis, :] * g_grads[:, :, np.newaxis]
        )

        # --- 4. Contract with inverse to get nabla log|det| ---
        # inv_col[c, i] = (M^{-1})_{i, eeff}  for config c
        inv_col = self._inverse[s][:, :, eeff]  # (nconf, nelec_s)

        # grad_logdet[c, d] = sum_i grad_mo_nn[c,d,i] * inv_col[c,i]
        grad_logdet = np.einsum("cdi,ci->cd", grad_mo_nn, inv_col)  # (nconf, 3)

        # lap_logdet[c] = sum_i lap_mo_nn[c,i] * inv_col[c,i]
        lap_logdet = np.einsum("ci,ci->c", lap_mo_nn, inv_col)  # (nconf,)

        # --- Normalize by value ratio (matches PyQMC slater.py:426).
        # The inverse self._inverse[s] was built from mo_nn = mo*g in recompute,
        # so val_ratio must use the NN-corrected value mo_val*g. Dividing grad/lap
        # ratios by val_ratio cancels inverse error (two-evaluator mismatch + P0-B clip),
        # recovering the exact ∇²det/det = ∇²logS+|∇logS|² and ∇det/det = ∇logS.
        mo_nn_val = mo_val * g[:, np.newaxis]                     # (nconf, nelec_s)
        val_ratio = np.einsum("ci,ci->c", mo_nn_val, inv_col)     # (nconf,) ≈1 ideally
        grad_logdet = grad_logdet / val_ratio[:, np.newaxis]      # (nconf, 3)
        lap_logdet  = lap_logdet / val_ratio                       # (nconf,)

        # --- 5. Jastrow contribution + full local-kinetic convention ---
        # Target: return  lap = ∇²log|Ψ| + |∇log|Ψ||²  so that
        # kfac_vmc._local_kinetic_energy's  `ke += -0.5*lap`  is correct.
        #
        # IMPORTANT (verified empirically against finite differences, see
        # tests/test_kinetic_convention.py): the einsum `lap_logdet` above is the
        # Slater/Jacobi ratio  ∇²det/det = ∇²logS + |∇logS|²  — it ALREADY carries
        # the |∇logS|² term. It is NOT the bare Slater Laplacian. Adding |∇logS|²
        # (or |∇logS+∇logJ|²) again would double-count it, over-inflating KE.
        #
        # With  A ≡ lap_logdet = ∇²logS + |∇logS|²  and  grad_logdet = ∇logS:
        #   full = ∇²log|Ψ| + |∇log|Ψ||²
        #        = (∇²logS + ∇²logJ) + |∇logS + ∇logJ|²
        #        = (∇²logS + |∇logS|²) + ∇²logJ + 2·∇logS·∇logJ + |∇logJ|²
        #        = A + (∇²logJ + |∇logJ|²) + 2·∇logS·∇logJ
        #        = A + j_lap + 2·∇logS·∇logJ                 (j_lap = ∇²logJ + |∇logJ|²)
        # No-Jastrow case: full = A already (nothing to add).
        if self.jastrow is not None:
            j_grad, j_lap = self.jastrow.gradient_laplacian(e, epos)
            # j_grad: (3, nconf) -> (nconf, 3);  j_lap: (nconf,) = ∇²logJ + |∇logJ|²
            j_grad_T = np.asarray(j_grad).T                       # (nconf, 3)
            cross = 2.0 * np.sum(grad_logdet * j_grad_T, axis=1)  # 2·∇logS·∇logJ
            lap_logdet = lap_logdet + np.asarray(j_lap) + cross
            grad_logdet = grad_logdet + j_grad_T                  # ∇logS + ∇logJ
        # else: lap_logdet == A == ∇²logS + |∇logS|² is already the full quantity.

        # Sanitize (P0-A: prevent near-singular-determinant poison from propagating)
        grad_logdet = np.where(np.isfinite(grad_logdet), grad_logdet, 0.0)
        lap_logdet = np.where(np.isfinite(lap_logdet), lap_logdet, 0.0)
        # Return convention: grad (3, nconf), lap (nconf,) = ∇²log|Ψ| + |∇log|Ψ||²
        return grad_logdet.T, lap_logdet

    # ------------------------------------------------------------------
    # Neural-network correction helpers
    # ------------------------------------------------------------------

    def _fnn_correction(self, nconf, nelec, coords):
        """Compute (1 + f_NN) for all electrons in all configurations.

        Args:
            nconf: number of configurations.
            nelec: number of electrons (one spin block).
            coords: (nconf, nelec, 3) positions.

        Returns:
            (nconf, nelec) array of correction factors.
        """
        N = nconf * nelec
        flat = coords.reshape(N, 3)
        correction = np.array(
            apply_fnn_batch(self.fnn_params, flat, self.lattice, self.fnn_model, self.n_shells)
        )
        return 1.0 + correction.reshape(nconf, nelec)

    def _fnn_correction_single(self, coords):
        """Compute (1 + f_NN) for a single batch of electron positions.

        Args:
            coords: (n_pts, 3) positions.

        Returns:
            (n_pts,) array of correction factors.
        """
        correction = np.array(
            apply_fnn_batch(self.fnn_params, coords, self.lattice, self.fnn_model, self.n_shells)
        )
        return 1.0 + correction

    def _fnn_grad_batch(self, coords):
        """Compute gradient of f_NN for a batch of electron positions.

        Uses jax.grad to get analytic derivative.

        Args:
            coords: (n_pts, 3) positions, numpy or jax array.

        Returns:
            (n_pts, 3) array of gradients d(f_NN)/d(r).
        """
        from pyqmc.wf.periodic_features import reciprocal_lattice_shells, periodic_features
        import jax
        import jax.numpy as jnp

        G_vecs = reciprocal_lattice_shells(self.lattice, self.n_shells)

        def _fn(r):
            feat = periodic_features(r, self.lattice, self.n_shells, G_vecs=G_vecs)
            return self.fnn_model.apply({"params": self.fnn_params}, feat)

        grad_fn = jax.grad(_fn)
        grads = jax.vmap(grad_fn)(jnp.array(coords, dtype=jnp.float32))
        return np.array(grads)  # (n_pts, 3)

    # ------------------------------------------------------------------

    def pgradient(self):
        """Parameter gradient placeholder — returns empty dict for now."""
        return {}


# ======================================================================
# Sherman-Morrison for single-determinant (extracted from slater.py)
# ======================================================================

def _sherman_morrison_row(e, inv, vec):
    """Update one row of the inverse determinant matrix.

    Mirrors slater.py's sherman_morrison_row for single-determinant case.

    Args:
        e: index of the row being replaced (0-indexed within spin block).
        inv: (nconf, nelec, nelec) inverse matrices, one per configuration.
        vec: (nconf, nelec) new orbital values for the replaced row.

    Returns:
        ratio: (nconf,) wave function ratio det_new / det_old.
        inv_new: (nconf, nelec, nelec) updated inverse matrices.
    """
    # tmp[c, i] = sum_j vec[c, j] * inv[c, j, i]
    tmp = np.einsum("kj,kji->ki", vec, inv)

    # ratio[c] = tmp[c, e]
    ratio = tmp[:, e]

    # Handle zero determinants
    nonzero = np.abs(ratio) > 1e-300
    ratio_safe = np.where(nonzero, ratio, np.sign(ratio) * 1e-300)

    # Update: inv_new - (inv_ratio[:, None, :] * tmp[:, :, None])
    inv_ratio = inv[:, :, e] / ratio_safe[:, np.newaxis]
    inv_new = inv - np.einsum("ki,kj->kij", inv_ratio, tmp)
    inv_new[:, :, e] = inv_ratio

    return ratio, inv_new