"""Mixed Adam/PyQMC VMC training loop for the one-body f_NN.

PyQMC handles Metropolis-Hastings electron sampling; the f_NN parameters are
optimized with optax.ADAM (NOT KFAC) on the VMC energy gradient.

NAMING HISTORY: this module was formerly `kfac_vmc.py` and its function
`kfac_vmc_train` -- a misnomer, it never used kfac_jax (see optax.adam below).
Renamed 2026-07 to stop the recurring "we used KFAC" confusion. The ONLY true
KFAC path is `train/kfac_folx_vmc.py::kfac_folx_vmc_train`.
"""
import numpy as np
import jax
import jax.numpy as jnp
from pyqmc.wf.nn_models import apply_fnn_batch


def _local_kinetic_energy(wf, configs):
    """Kinetic energy via gradient_laplacian for all electrons.

    Returns: ke shape (nconf,) = -0.5 * sum_e lap_e (direct Laplacian)
    """
    nconf = configs.configs.shape[0]
    nelec = configs.configs.shape[1]
    ke = np.zeros(nconf)
    for e in range(nelec):
        grad, lap = wf.gradient_laplacian(e, configs.electron(e))
        # grad: (3, nconf), lap: (nconf,)
        lap = np.asarray(lap).real
        lap = np.where(np.isfinite(lap), lap, 0.0)
        ke += -0.5 * lap
    return ke


def nn_vmc_adam_train(
    wf,
    configs,
    ewald,
    n_iter=500,
    mcmc_steps=10,
    kfac_lr=1e-3,
    kfac_damping=1e-3,
    n_shells=2,
    log_every=10,
    rng_seed=42,
    use_kfac=False,
):
    """Run mixed PyQMC MCMC + optax.ADAM optimization (NOT KFAC).

    Args:
        wf: NNSlaterJastrow instance
        configs: PyQMC configs object (initial electron positions)
        ewald: EwaldSum instance for Coulomb energy
        n_iter: optimization iterations
        mcmc_steps: MCMC steps per iteration
        kfac_lr: KFAC learning rate
        kfac_damping: KFAC damping
        n_shells: reciprocal lattice shells
        log_every: print interval
        rng_seed: JAX RNG seed

    Returns:
        energy_history: list of (iter, e_mean) tuples
    """
    from pyqmc.method.mc import vmc_worker, initial_guess
    from pyqmc.pbc.ewald import local_coulomb_energy

    lattice = wf.lattice
    fnn_model = wf.fnn_model
    nconf = configs.configs.shape[0]
    nelec = configs.configs.shape[1]
    energy_history = []
    rng = jax.random.PRNGKey(rng_seed)

    import optax

    optimizer = optax.adam(learning_rate=kfac_lr)
    opt_state = optimizer.init(wf.fnn_params)

    # --- Training loop ---
    for iteration in range(n_iter):
        # 1. MCMC sampling (PyQMC)
        vmc_worker(wf, configs, tstep=0.2, nsteps=mcmc_steps, accumulators={})

        # 2. Potential energy (Ewald)
        # P4-B assessed: EwaldSum.energy is NOT cleanly jax.vmap-compatible.
        # It calls float(...) on traced jnp arrays at several points (ewald.py
        # ei_real, ee_real, the ee/ei returns, and _reciprocal_space_electron's
        # ee_recip/ei_recip). Under jax.vmap those values are tracers, so float()
        # raises ConcretizationTypeError. It also branches on nelec (python int
        # from .shape[0], fine) but the float() concretizations are the hard
        # blocker. Forcing vmap would require rewriting energy() to return jnp
        # arrays throughout, which risks altering the just-validated numerics.
        # Correctness over speed: keep the per-config loop unchanged.
        e_pot = np.zeros(nconf)
        for c in range(nconf):
            ee, ei, ii = ewald.energy(configs.configs[c])
            e_pot[c] = float(ee) + float(ei) + float(ii)
        # 3. Kinetic energy
        e_kin = _local_kinetic_energy(wf, configs)

        # 4. Local energy
        e_local = e_kin + e_pot
        e_mean = float(np.mean(e_local))
        e_std  = float(np.std(e_local) / np.sqrt(nconf))

        # 5. VMC gradient w.r.t. f_NN params
        # grad_theta E = 2 * <(E_L - <E_L>) * d log|Psi|/d theta>
        coords_jax = jnp.array(configs.configs, dtype=jnp.float32)

        def log_psi_sum(params):
            # NN contribution to log|Psi|: each orbital (row i) is scaled by
            # g_i = 1 + f_NN(r_i), so det[phi_ij * g_i] = (prod_i g_i) * det[phi],
            # hence log|det| picks up sum_i log(1 + f_NN(r_i)). The parameter
            # gradient is therefore sum_i f'_NN/(1 + f_NN), NOT sum_i f'_NN.
            flat = coords_jax.reshape(-1, 3)
            vals = apply_fnn_batch(params, flat, lattice, fnn_model, n_shells)
            return jnp.log(1.0 + vals).reshape(nconf, nelec).sum(axis=1)  # (nconf,)

        dlp = jax.jacobian(log_psi_sum)(wf.fnn_params)
        # dlp: pytree, each leaf shape (nconf, *param_shape)
        e_centered = jnp.array(e_local - e_mean, dtype=jnp.float32)

        def vmc_grad_leaf(leaf):
            # leaf: (nconf, *shape) -> mean over configs weighted by e_centered
            axes = tuple(range(1, leaf.ndim))
            if leaf.ndim == 1:
                return 2.0 * jnp.mean(e_centered * leaf)
            return 2.0 * jnp.mean(
                e_centered[(slice(None),) + (np.newaxis,) * (leaf.ndim - 1)] * leaf,
                axis=0,
            )

        vmc_grad = jax.tree_util.tree_map(vmc_grad_leaf, dlp)

        # 6. Optax Adam step
        updates, opt_state = optimizer.update(vmc_grad, opt_state)
        new_params = optax.apply_updates(wf.fnn_params, updates)

        # Update wave function params
        wf.fnn_params = new_params
        wf.parameters["fnn_params"] = new_params

        # Log
        if iteration % log_every == 0:
            print(f"Iter {iteration:4d}: E = {e_mean:.6f} ± {e_std:.6f} Ha")
        energy_history.append((iteration, e_mean))

    return energy_history

# --- back-compat alias (the old misleading name). Do NOT use in new code:
# it is ADAM, not KFAC. Kept so existing run_nn_vmc_*.py keep working. ---
kfac_vmc_train = nn_vmc_adam_train
