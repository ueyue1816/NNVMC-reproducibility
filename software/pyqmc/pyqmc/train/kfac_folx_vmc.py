"""KFAC-based folx-unified VMC training for pyqmc (Stage-3 backflow).

Sibling to train/folx_vmc.py (which is optax/Adam). This path uses kfac_jax
natural-gradient optimization, which Oracle identified as the correct optimizer
for the many-body backflow ansatz (Adam's scale-invariant step destroys the HF
nodes on step 1; KFAC + norm_constraint bounds the step in the wavefunction
metric).

KFAC integration pattern is REUSED from my_code/PeriodicWave-main (same
folx + kfac_jax stack, proven compatible):
  - loss signature FIXED to (params, key, batch) -> (loss, aux)
    (kfac_jax value_func_has_aux=True, value_func_has_rng=True)
  - wrapped in @jax.custom_jvp; the custom JVP both (a) returns the VMC energy
    gradient surrogate dot(psi_tangent, e_diff)/N and (b) calls
    kfac_jax.register_normal_predictive_distribution(psi_primal) so KFAC gets
    the Fisher curvature. See PeriodicWave/periodicwave/loss.py:207-296.

Adaptations for THIS setup (single-device CPU, numpy Ewald):
  - multi_device=False, no pmap/pmean (PeriodicWave is multi-device GPU).
  - e_pot (numpy Ewald) is precomputed per iter and packed into `batch` as a
    stop-gradient constant; only log|psi| carries the parameter gradient, so a
    non-JAX potential is correct here.
  - register_only_generic=True for the FIRST run (robust generic curvature
    blocks; our graph = dense NN + slogdet + HF-add is not a standard pattern).
    Switch to graph_patterns later for speed once convergence is confirmed.
"""
import numpy as np
import jax
import jax.numpy as jnp
import optax
import kfac_jax

from pyqmc.wf.jax.unified import make_local_kinetic


def _finite_stats(e_loc, clip_width=5.0):
    """Finite-guarded median-MAD clip (ported from unified.py:107-121, the
    Oracle-validated Adam guard). Returns (diff, finite, n_fin, e_mean, e_err):
    diff = clipped (e-<e>) with non-finite walkers parked at the finite mean so
    they neither define the clip bounds nor weight the surrogate. On an all-
    finite batch (e.g. 4-H) this is byte-identical to the old raw median/mean."""
    finite = jnp.isfinite(e_loc)
    n_fin = jnp.maximum(jnp.sum(finite), 1.0)
    mean_fin = jnp.sum(jnp.where(finite, e_loc, 0.0)) / n_fin
    e_filled = jnp.where(finite, e_loc, mean_fin)
    var = jnp.sum(jnp.where(finite, (e_loc - mean_fin) ** 2, 0.0)) / n_fin
    e_err = jnp.sqrt(var) / jnp.sqrt(n_fin)
    center = jnp.median(e_filled)
    mad = jnp.sum(jnp.where(finite, jnp.abs(e_loc - center), 0.0)) / n_fin
    e_clip = jnp.clip(e_filled, center - clip_width * mad,
                      center + clip_width * mad)
    e_mean_clip = jnp.sum(jnp.where(finite, e_clip, 0.0)) / n_fin
    return e_clip - e_mean_clip, finite, n_fin, mean_fin, e_err


def make_kfac_loss(log_psi, clip_width=5.0):
    """Build total_energy(params, key, batch) -> (loss, aux) with a custom JVP
    that yields the VMC energy gradient AND registers psi for KFAC Fisher.

    batch = (coords, e_pot):
        coords: (nconf, nelec, 3)   e_pot: (nconf,) numpy-precomputed Ewald.
    Pattern mirrors PeriodicWave/periodicwave/loss.py:207-296 (real-orbital case).
    """
    local_kinetic = make_local_kinetic(log_psi)          # (params, xyz)->(nconf,)
    batch_log_psi = jax.vmap(log_psi, in_axes=(None, 0))  # (params, coords)->(nconf,)

    @jax.custom_jvp
    def total_energy(params, key, batch):
        coords, e_pot = batch
        e_kin = local_kinetic(params, coords)            # folx forward-Laplacian
        e_loc = e_kin + e_pot                            # local energy (nconf,)
        # finite-guarded primal loss: a single near-node NaN walker must NOT
        # poison jnp.mean -> NaN loss -> NaN Fisher EMA (permanent death). All
        # stats over finite walkers only (Oracle H1; matches unified.py Adam).
        _, finite, n_fin, e_mean, e_err = _finite_stats(e_loc, clip_width)
        frac_finite = n_fin / e_loc.shape[0]
        aux = {"e_loc": e_loc, "energy": e_mean, "e_err": e_err,
               "frac_finite": frac_finite}
        return e_mean, aux

    @total_energy.defjvp
    def total_energy_jvp(primals, tangents):
        params, key, batch = primals
        coords, _ = batch
        loss, aux = total_energy(params, key, batch)
        # finite-guarded clipped diff; non-finite walkers parked at finite mean
        diff, finite, n_fin, _, _ = _finite_stats(aux["e_loc"], clip_width)
        # gradient flows ONLY through log|psi| (e_loc is stop-gradient constant)
        psi_primal, psi_tangent = jax.jvp(
            lambda p: batch_log_psi(p, coords), (params,), (tangents[0],))
        # guard psi before Fisher registration: a non-finite log|psi| row would
        # poison the Kronecker G-factor EMA permanently. Park at 0 (measure-zero
        # near-node walkers, FermiNet-standard low-bias handling).
        psi_reg = jnp.where(finite, psi_primal, 0.0)
        kfac_jax.register_normal_predictive_distribution(psi_reg[:, None])
        # surrogate: only finite walkers contribute (where-mask avoids 0*inf=nan).
        surrogate_t = jnp.sum(
            jnp.where(finite, psi_tangent * diff, 0.0)) / n_fin
        primals_out = (loss, aux)
        tangents_out = (surrogate_t, aux)
        return primals_out, tangents_out

    return total_energy


def _restore_frozen(new_params, old_params, frozen_keys):
    """Freeze top-level keys by discarding their KFAC update (restore old)."""
    for k in frozen_keys:
        new_params[k] = old_params[k]
    return new_params


def kfac_folx_vmc_train(log_psi, params, ewald, coords0, n_iter=2000,
                        mcmc_steps=20, tstep=0.4, rng_seed=42, hf_energy=None,
                        lr_rate=0.05, lr_delay=1000.0, lr_decay=1.0,
                        damping=1e-3, norm_constraint=1e-3, cov_ema_decay=0.95,
                        l2_reg=0.0, min_damping=1e-4, clip_width=5.0,
                        freeze=(), freeze_staged=(), freeze_steps=0,
                        mcmc_steps_early=None, mcmc_early_iters=0, log_every=10,
                        ecp=None, register_only_generic=False, grad_clip=None,
                        graph_patterns=None):
    """KFAC natural-gradient VMC on the {det, jastrow, nn} pytree.

    KFAC config defaults reused from PeriodicWave base_config.py (rate/damping/
    norm_constraint/cov_ema_decay) with delay shortened to 1000 for this tiny
    system per Oracle. freeze/freeze_staged emulate the optax path by restoring
    frozen keys after each KFAC step (update discarded for those keys).

    ecp: optional FolxECP (pbc.ecp_folx). When given, its per-config local+
        nonlocal pseudopotential energy is ADDED to the numpy Ewald potential
        (stop-gradient, never differentiated) -- identical treatment to
        folx_vmc.py. None (default) = all-electron, behaviour unchanged.
    """
    import copy
    from pyqmc.train.folx_vmc import metropolis_sweep

    total_energy = make_kfac_loss(log_psi, clip_width=clip_width)
    _vg = jax.value_and_grad(total_energy, argnums=0, has_aux=True)

    if grad_clip is not None:
        # Global-norm clip on grads before KFAC preconditioning (Stage-A safety;
        # DeepSolid uses gradient_clip=5.0 alongside norm_constraint).
        def val_and_grad(params, key, batch):
            (loss, aux), grads = _vg(params, key, batch)
            gnorm = optax.global_norm(grads)
            scale = jnp.minimum(1.0, grad_clip / (gnorm + 1e-12))
            grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
            return (loss, aux), grads
    else:
        val_and_grad = _vg
    log_psi_batched = jax.jit(jax.vmap(log_psi, in_axes=(None, 0)))

    def lr_schedule(t):
        return lr_rate * jnp.power(1.0 / (1.0 + t / lr_delay), lr_decay)

    # Structured registration (canonical FermiNet/PeriodicWave path): with
    # register_only_generic=False, kfac_jax matches our bare x@w+b layers to its
    # DEFAULT_GRAPH_PATTERNS (dense / repeated[1] / repeated[2]) and builds
    # DenseTwoKroneckerFactored blocks instead of the NaiveDiagonal block that
    # generic mode assigns to every param -- the diagonal block on the large
    # det (aos@mo_coeff) layer is what sent the natural gradient uphill.
    # graph_patterns: optionally pass a custom tuple (e.g. PeriodicWave's
    # curvature_tags_and_blocks.GRAPH_PATTERNS); None => kfac_jax defaults.
    opt_kwargs = {}
    if not register_only_generic and graph_patterns is not None:
        opt_kwargs["auto_register_kwargs"] = dict(graph_patterns=graph_patterns)
    optimizer = kfac_jax.Optimizer(
        val_and_grad,
        l2_reg=l2_reg,
        norm_constraint=norm_constraint,
        value_func_has_aux=True,
        value_func_has_rng=True,
        learning_rate_schedule=lr_schedule,
        curvature_ema=cov_ema_decay,
        inverse_update_period=1,
        min_damping=min_damping,
        num_burnin_steps=0,
        register_only_generic=register_only_generic,  # False=structured (canonical)
        estimation_mode="fisher_exact",
        multi_device=False,              # single-device CPU
        **opt_kwargs,
    )

    key = jax.random.PRNGKey(rng_seed)
    coords = jnp.asarray(coords0, dtype=jnp.float32)
    nconf = coords.shape[0]
    damping_j = jnp.asarray(damping)

    hist = {"iter": [], "energy": [], "error": [], "accept": [],
            "ekin_min": [], "ekin_max": []}
    local_kinetic = make_local_kinetic(log_psi)

    # KFAC optimizer init needs a sample batch
    cnp0 = np.asarray(coords)
    e_pot0 = np.array([sum(ewald.energy(cnp0[c])) for c in range(nconf)],
                      dtype=np.float32)
    # optional ccECP (local+nonlocal, stop-gradient like Ewald). Same pattern as
    # folx_vmc.py: added to the numpy potential, never differentiated. ecp=None
    # (default) => all-electron, byte-identical to the original behaviour.
    if ecp is not None:
        e_pot0 = e_pot0 + np.asarray(ecp.energy(params, cnp0), dtype=np.float32)
    key, subkey = jax.random.split(key)
    opt_state = optimizer.init(params, subkey, (coords, jnp.asarray(e_pot0)))
    momentum = jnp.asarray(0.0)   # Oracle: momentum=0 for this ansatz

    for it in range(n_iter):
        nstep = (mcmc_steps_early if (mcmc_steps_early is not None
                 and it < mcmc_early_iters) else mcmc_steps)
        coords, key, acc = metropolis_sweep(
            log_psi_batched, params, coords, key, tstep, nstep,
            invvec=ewald.jinvvec, latvec=ewald.jlatvec)

        cnp = np.asarray(coords)
        e_pot = np.array([sum(ewald.energy(cnp[c])) for c in range(nconf)],
                         dtype=np.float32)
        if ecp is not None:
            e_pot = e_pot + np.asarray(ecp.energy(params, cnp), dtype=np.float32)
        batch = (coords, jnp.asarray(e_pot))

        # staged freeze: save keys to restore after the KFAC step
        frozen = set(freeze)
        if it < freeze_steps:
            frozen |= set(freeze_staged)
        old = {k: copy.deepcopy(params[k]) for k in frozen}

        key, subkey = jax.random.split(key)
        params, opt_state, stats = optimizer.step(
            params=params, state=opt_state, rng=subkey, batch=batch,
            momentum=momentum, damping=damping_j)
        params = _restore_frozen(params, old, frozen)

        aux = stats["aux"]
        e_mean = float(aux["energy"]); e_err = float(aux["e_err"])
        frac_finite = float(aux.get("frac_finite", 1.0))
        ekin = np.asarray(local_kinetic(params, coords))
        hist["iter"].append(it); hist["energy"].append(e_mean)
        hist["error"].append(e_err); hist["accept"].append(float(acc))
        hist["ekin_min"].append(float(ekin.min()))
        hist["ekin_max"].append(float(ekin.max()))
        hist.setdefault("frac_finite", []).append(frac_finite)

        if it % log_every == 0:
            msg = (f"Iter {it:4d}: E = {e_mean:.5f} +/- {e_err:.5f} Ha"
                   f"  acc={acc:.2f}  Ekin[{ekin.min():.2f},{ekin.max():.2f}]"
                   f"  fin={frac_finite:.3f}"
                   f"  lr={float(lr_schedule(it)):.4f}")
            if hf_energy is not None:
                msg += f"  vs HF: {e_mean - hf_energy:+.4f}"
            print(msg, flush=True)

    return params, hist
