"""folx-unified VMC training loop for pyqmc (Stage 1).

Optimizes the UNIFIED pytree ({"det", "jastrow"}) jointly with optax on the VMC
energy, using folx forward-Laplacian kinetic energy (unified.make_local_kinetic)
and the stop-gradient surrogate loss (unified.make_loss).

Sampling: self-contained vectorized JAX Metropolis (symmetric Gaussian proposal,
accept |psi_new/psi_old|^2) that needs ONLY the log_psi closure.
Potential: numpy per-config Ewald loop (pbc.ewald.EwaldSum), never differentiated.

This is a sibling to train/nn_vmc_adam.py (formerly kfac_vmc.py -- renamed as it
never used KFAC); it does NOT modify the existing hybrid.
"""
from pathlib import Path
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import optax

from pyqmc.train.multi_k_checkpoint import (
    _canonical_json_value,
    _finite_numeric_array,
    _multi_k_training_config,
    _validate_schedule,
    _validate_state_arrays,
    _validate_tree_against_template,
    _validate_training_config,
    load_multi_k_checkpoint,
    save_multi_k_checkpoint,
)


def _build_multi_k_state(n_kpts, coords_by_k, keys_by_k, tsteps_by_k,
                         adapt_window_sum, adapt_window_count, opt_state,
                         iteration, k_schedule, k_weights, k_rng,
                         training_config):
    """Construct the single continuation schema used by memory and disk state."""
    return {
        "version": np.int64(1),
        "n_kpts": np.int64(n_kpts),
        "coords": coords_by_k,
        "keys": keys_by_k,
        "tsteps": np.asarray(tsteps_by_k, dtype=np.float64).copy(),
        "adapt_window_sum": np.asarray(
            adapt_window_sum, dtype=np.float64).copy(),
        "adapt_window_count": np.asarray(
            adapt_window_count, dtype=np.int64).copy(),
        "opt_state": opt_state,
        "iteration": np.int64(iteration),
        "config": training_config.copy(),
        "schedule": {
            "kind": k_schedule,
            "weights": k_weights.copy(),
            "rng_state": k_rng.bit_generator.state,
        },
    }


def _wrap_pbc(coords, invvec, latvec):
    """Wrap Cartesian coords into the primary cell [0,1) fractional range.

    Uses the SAME convention as pbc.ewald (frac = r @ invvec^T via einsum
    "...k,lk->...l").  For a periodic wavefunction this is an identity on
    log|psi|, but it keeps walkers inside the GTO's finite-nimages coverage so
    the image sum stays complete and detailed balance is preserved.  No-op when
    invvec/latvec is None (open-boundary / molecular systems).
    """
    if invvec is None or latvec is None:
        return coords
    frac = jnp.einsum("...k,lk->...l", coords, invvec)
    frac = frac % 1.0
    return jnp.einsum("...k,lk->...l", frac, latvec)


def metropolis_sweep(log_psi_batched, params, coords, key, tstep, nsteps,
                      invvec=None, latvec=None, extra_args=()):
    """Vectorized all-electron JAX Metropolis. coords: (nconf, nelec, 3).

    invvec/latvec: inverse and forward lattice vectors (3,3).  When provided,
    proposed moves are wrapped into the primary cell before evaluation so
    walkers never drift beyond the GTO periodic-image coverage (PBC fix).

    ``log_psi_batched`` may return a COMPLEX log(psi) = log|psi| + i*theta
    (k-point / complex-orbital wavefunctions, see wf.jax.backflow's
    complex_output). The Metropolis accept ratio depends only on
    |psi|^2 = exp(2*Re(log|psi|)); ``jnp.real`` below makes this explicit and
    correct in either case (a no-op, bit-identical, when log_psi is already
    real -- verified).

    extra_args: optional extra positional arguments passed through to
        ``log_psi_batched(params, coords, *extra_args)``, e.g. a k_idx int32
        scalar for multi-k-point wavefunctions (see
        wf.jax.backflow.build_log_psi_backflow_multi_k). Default () preserves
        the original 2-argument call for all existing callers (2026-08-08,
        K-point architecture refactor).
    """
    coords = _wrap_pbc(coords, invvec, latvec)
    logp = 2.0 * jnp.real(log_psi_batched(params, coords, *extra_args))  # (nconf,)
    finite_current = np.asarray(jnp.isfinite(logp))
    if not np.all(finite_current):
        raise FloatingPointError(
            "Metropolis received non-finite log probabilities for "
            f"{int(np.size(finite_current) - np.count_nonzero(finite_current))} "
            "current walkers; repair or reinitialize the walker state.")
    n_acc = 0
    ntot = coords.shape[0] * coords.shape[1]
    for _ in range(nsteps):
        key, ks, ka = jax.random.split(key, 3)
        # one electron at a time (block update over all walkers)
        for e in range(coords.shape[1]):
            prop = coords.at[:, e, :].add(
                tstep * jax.random.normal(ks, (coords.shape[0], 3))
            )
            prop = _wrap_pbc(prop, invvec, latvec)
            key, ks = jax.random.split(key)
            logp_new = 2.0 * jnp.real(log_psi_batched(params, prop, *extra_args))  # (nconf,)
            u = jax.random.uniform(ka, (coords.shape[0],))
            key, ka = jax.random.split(key)
            # Reject invalid proposals explicitly and compare in log space to
            # avoid overflow in exp(logp_new - logp).
            accept = jnp.isfinite(logp_new) & (jnp.log(u) < (logp_new - logp))
            coords = jnp.where(accept[:, None, None] &
                                (jnp.arange(coords.shape[1])[None, :, None] == e),
                                prop, coords)
            logp = jnp.where(accept, logp_new, logp)
            n_acc += int(jnp.sum(accept))
    return coords, key, n_acc / (ntot * nsteps)


def _chunked_grad(grad_fn, params, coords, e_pot, chunk_size, local_kinetic):
    """Chunked gradient accumulation to reduce GPU memory per-iteration.

    Split walkers into chunks of at most *chunk_size*.  Compute per-chunk
    loss+grad and per-walker E_kin.  Accumulate weighted gradients and
    concatenate chunk kinetic energies so the caller can recompute global
    energy stats WITHOUT ever allocating full-batch JAX arrays (which cause
    GPU OOM for large walker counts).

    The weighted average of chunk gradients is mathematically exact for the
    surrogate loss, except the median-MAD clipping stats are per-chunk rather
    than global (slightly different surrogate, same energy stat formulas).

    All computation stays on the JAX device (GPU if available).

    Args:
        grad_fn: ``make_loss`` return -- ``jax.value_and_grad(loss)``.
        params: pytree of model parameters.
        coords: (nconf, nelec, 3) walker positions.
        e_pot: (nconf,) potential energy per walker.
        chunk_size: maximum walkers processed per gradient call.
        local_kinetic: ``make_local_kinetic`` return -- ``f(params, coords) -> (nconf,)``.

    Returns:
        grads: accumulated gradient pytree (weighted average = full-batch equiv).
        e_kin_all: (nconf,) concatenated per-walker kinetic energy.
        local_kinetic: passed through (returned so the caller reuses the same closure).
    """
    nconf = coords.shape[0]
    n_chunks = (nconf + chunk_size - 1) // chunk_size

    # Initialize zero-gradient pytree
    total_grads = jax.tree_util.tree_map(jnp.zeros_like, params)

    # Collect per-walker e_kin from each chunk so we can recompute global stats
    # without ever allocating full-batch arrays that cause GPU OOM.
    e_kin_list = []

    for i_chunk in range(n_chunks):
        start = i_chunk * chunk_size
        end = min(start + chunk_size, nconf)
        cs = end - start
        weight = cs / nconf

        coords_chunk = coords[start:end]
        e_pot_chunk = e_pot[start:end]

        (surr_chunk, (e_mean_c, e_err_c, e_mean_clip_c, frac_finite_c)), grads_chunk = \
            grad_fn(params, coords_chunk, e_pot_chunk)

        # Weighted gradient accumulation
        total_grads = jax.tree_util.tree_map(
            lambda g, gc: g + gc * weight, total_grads, grads_chunk
        )

        # Collect per-walker e_kin (chunked — no OOM)
        e_kin_list.append(local_kinetic(params, coords_chunk))  # (cs,)

    # Concatenate per-chunk e_kin into (nconf,) — each chunk is small,
    # and the final array is just float32 scalars (negligible vs JAX traces).
    e_kin_all = jnp.concatenate(e_kin_list)
    return total_grads, e_kin_all


def _make_lr_schedule(lr, warmup_steps, decay_delay):
    """lr schedule: optional linear warmup (lr*1e-2 -> lr over warmup_steps),
    then hyperbolic decay lr/(1+t/decay_delay) (FermiNet/DeepSolid default).
    warmup_steps=0 and decay_delay=None -> constant lr (Stage-1 backward compat).
    """
    if decay_delay is None:
        decay = optax.constant_schedule(lr)
    else:
        decay = lambda t: lr / (1.0 + t / decay_delay)
    if warmup_steps and warmup_steps > 0:
        warmup = optax.linear_schedule(lr * 1e-2, lr, int(warmup_steps))
        return optax.join_schedules([warmup, decay], [int(warmup_steps)])
    return decay


def folx_vmc_train(log_psi, params, ewald, coords0, n_iter=200, mcmc_steps=10,
                    tstep=0.4, lr=1e-2, log_every=10, rng_seed=42, hf_energy=None,
                    freeze=(), warmup_steps=0, decay_delay=None, grad_clip=None,
                    freeze_staged=(), freeze_steps=0,
                    mcmc_steps_early=None, mcmc_early_iters=0, ecp=None,
                    grad_chunk_size=None, return_coords=False,
                    opt_state=None, return_opt_state=False,
                    adapt_tstep=False, target_accept=0.5, adapt_every=20,
                    adapt_damping=0.5, tstep_bounds=(1e-3, 5.0)):
    """Run folx-unified VMC optimization on the {det, jastrow, ...} pytree.

    Args:
        log_psi: unified closure log_psi(params, xyz) -> scalar.
        params: initial unified pytree {"det", "jastrow", ...}.
        ewald: pbc.ewald.EwaldSum instance (numpy potential).
        coords0: (nconf, nelec, 3) initial walker positions.
        freeze: tuple of top-level pytree keys ALWAYS frozen (gradients zeroed).
        warmup_steps: linear lr warmup length (0 = off).
        adapt_tstep: if True, adjust ``tstep`` every ``adapt_every`` iterations
            based on the mean acceptance rate over that window, targeting
            ``target_accept``. Default False preserves the exact original
            fixed-tstep behavior for all existing call sites. Added 2026-08-08
            after observing acceptance rate collapse (0.53 -> 0.29) over 1600
            iterations of K-point training (see
            CODE_REVIEW_REPORT_20260807.md "接受率下降根本原因确认"):
            backflow training sharpens the wavefunction's nodal structure over
            time (observed: local kinetic energy extrema grew >8x from early
            to late training), so a FIXED Metropolis step size increasingly
            overshoots the |psi|^2 isosurface and gets rejected more often.
            This is a training-function-level gap present in ALL existing
            call sites (verified: single-k-point training, even at only 400
            iterations, already shows the same downward acceptance trend),
            not something specific to K-point training. Gate 1 check: no
            adaptive-step-size implementation exists anywhere in this
            codebase (including the classical pyqmc.method.mc.vmc_worker,
            whose docstring explicitly assumes a fixed tstep "only affects
            efficiency" -- an assumption this observation shows can fail for
            long training runs), so this is new functionality, not a
            duplicate.
        target_accept: desired acceptance rate (standard VMC practice range
            0.4-0.6; 0.5 is a common default). Only used if adapt_tstep=True.
        adapt_every: adjust tstep every this many iterations, using the mean
            acceptance rate over the window since the last adjustment.
        adapt_damping: exponent applied to the acceptance ratio when scaling
            tstep: ``tstep *= (window_acc / target_accept) ** adapt_damping``.
            0.5 (default) gives a gentler, less oscillatory correction than
            a direct proportional (damping=1.0) update; this is the standard
            damped-feedback choice for step-size adaptation.
        tstep_bounds: (min, max) clamp on tstep after each adjustment, so a
            pathological acceptance measurement (e.g. from a single
            transiently poisoned window) cannot drive tstep to zero or to an
            unstable, arbitrarily large value.
        return_coords: if True, return (params, hist, coords) where ``coords``
            is the FINAL walker positions after training (needed by callers
            that continue the same Markov chain across multiple calls, e.g.
            train.folx_vmc_twist_deeperwin's round-robin twist switching).
            Default False preserves the original (params, hist) return for
            all existing call sites.
        opt_state: optional pre-existing optax state (from a PRIOR call's
            return_opt_state=True). When given, training resumes the Adam
            moment estimates (and the lr-schedule step counter) instead of
            re-initializing from zero. When None (default), behaves exactly
            as before: opt_state = opt.init(params). Needed by callers that
            split one logical training run into multiple folx_vmc_train
            calls (e.g. train.folx_vmc_twist_deeperwin's round-robin
            k-point switching) -- WITHOUT this, every call silently resets
            the shared "nn"/"jastrow" parameters' Adam momentum every
            ``iters_per_twist`` steps, which was found (2026-08-07 code
            review, Job 71072) to be a real bottleneck slowing convergence
            of the shared parameters across k-point segments. NOTE: the
            caller is responsible for ensuring ``opt_state``'s pytree
            structure matches the CURRENT ``params`` (e.g. after a "det"
            swap between segments, only "det"'s optax state should differ
            in practice -- but since "det" is frozen for the k-point use
            case, its optax accumulator stays at its init value throughout
            and this is a non-issue for that caller).
        return_opt_state: if True, also return the final opt_state as an
            additional tuple element, for threading into a follow-up call.
            Combine with return_coords for the full continuation contract:
            (params, hist, coords, opt_state) when both are True.
        decay_delay: hyperbolic lr decay scale lr/(1+t/delay) (None = constant).
        grad_clip: global grad-norm clip value (None = off).
        freeze_staged: keys frozen ONLY for the first freeze_steps iterations
            (e.g. ("det","jastrow") to let backflow settle on fixed HF orbitals).
        freeze_steps: number of initial iters to apply freeze_staged.
        mcmc_steps_early / mcmc_early_iters: use more MCMC steps for the first
            mcmc_early_iters iters (walkers track moving nodes).
        ecp: optional FolxECP (pbc.ecp_folx). When given, its per-config nonlocal
            + local pseudopotential energy is ADDED to the Ewald potential
            (stop-gradient, like Ewald). None (default) = all-electron, no ECP.
        grad_chunk_size: if set to an integer < nconf, split walkers into chunks
            of this size for gradient computation to reduce GPU memory.  The
            gradient (weighted average of chunk grads) is mathematically exact;
            the clipping center/MAD differs per-chunk (slightly different surrogate,
            same energy stats).  None (default) = process all walkers at once.
    Returns: dict with per-iteration energy, error, acceptance, and E_kin stats.
    """
    from pyqmc.wf.jax.unified import make_local_kinetic, make_loss

    # Cross-layer contract check (2026-08 code review): a mol with an
    # ECP/pseudopotential supplies ONLY the valence-Coulomb part of its
    # potential via Ewald (using the pseudo-charge Z_eff already baked into
    # mol.atom_charges()); the l-projected core-removal correction MUST come
    # from ecp=FolxECP(...). Training such a system with ecp=None silently
    # optimizes a physically undefined Hamiltonian (bare Z_eff point-charge
    # attraction, no ECP repulsion) -- this produced several unusable Jobs.
    # wf.jax.backflow.build_log_psi_backflow sets log_psi.requires_ecp; other
    # ansätze that do not set this attribute are not checked (opt-in safety).
    if getattr(log_psi, "requires_ecp", False) and ecp is None:
        raise ValueError(
            "This log_psi was built from a mol with an ECP/pseudopotential "
            "(mol.ecp or mol.pseudo set), but folx_vmc_train was called with "
            "ecp=None. The Ewald potential only supplies the valence Coulomb "
            "part; the l-projected ECP correction is missing, which silently "
            "trains an undefined Hamiltonian. Pass "
            "ecp=pyqmc.pbc.ecp_folx.FolxECP(mol, log_psi.signed_batched), or "
            "explicitly build the wavefunction from an all-electron mol if "
            "that was the intent.")

    local_kinetic = make_local_kinetic(log_psi)
    grad_fn = make_loss(log_psi, local_kinetic)
    log_psi_batched = jax.jit(jax.vmap(log_psi, in_axes=(None, 0)))

    schedule = _make_lr_schedule(lr, warmup_steps, decay_delay)
    if grad_clip is not None:
        opt = optax.chain(optax.clip_by_global_norm(grad_clip),
                          optax.adam(learning_rate=schedule))
    else:
        opt = optax.adam(learning_rate=schedule)
    # 2026-08-07 fix: resume caller-supplied optimizer state (Adam moments +
    # lr-schedule step count) instead of always re-initializing from zero.
    # See opt_state= docstring above for why this matters for multi-call
    # training (e.g. k-point round-robin).
    if opt_state is None:
        opt_state = opt.init(params)
    key = jax.random.PRNGKey(rng_seed)
    coords = jnp.asarray(coords0, dtype=jnp.float32)
    nconf = coords.shape[0]

    hist = {"iter": [], "energy": [], "energy_clip": [], "error": [], "accept": [],
            "ekin_min": [], "ekin_max": []}
    if adapt_tstep:
        hist["tstep"] = []
    _adapt_window_acc = []  # accumulates acc over the current adapt_every window

    for it in range(n_iter):
        # more MCMC steps early so walkers track moving (backflow) nodes
        nstep = (mcmc_steps_early if (mcmc_steps_early is not None
                 and it < mcmc_early_iters) else mcmc_steps)
        coords, key, acc = metropolis_sweep(
            log_psi_batched, params, coords, key, tstep, nstep,
            invvec=ewald.jinvvec, latvec=ewald.jlatvec)

        # potential energy: numpy per-config Ewald (never differentiated)
        cnp = np.asarray(coords)
        e_pot = np.array([sum(ewald.energy(cnp[c])) for c in range(nconf)],
                         dtype=np.float32)
        # optional ccECP pseudopotential (Solution A): local + nonlocal, added to
        # the potential; stop-gradient like Ewald. The e-ion Coulomb term in Ewald
        # already uses the pseudo-charge (valence Z) via the cell, so ECP supplies
        # only the l-projected core-removal correction.
        if ecp is not None:
            e_pot = e_pot + np.asarray(ecp.energy(params, cnp), dtype=np.float32)

        # energy + gradient on the unified pytree
        if grad_chunk_size is None or grad_chunk_size >= nconf:
            # Standard: compute gradient on all walkers at once
            (surr, (e_mean, e_err, e_mean_clip, frac_finite)), grads = grad_fn(
                params, coords, jnp.asarray(e_pot))
        else:
            # Chunked gradient: reduce per-call GPU memory
            e_pot_jnp = jnp.asarray(e_pot)
            grads, e_kin_all = _chunked_grad(
                grad_fn, params, coords, e_pot_jnp, grad_chunk_size, local_kinetic)

            # e_kin_all already computed in chunks, no need for full-batch call
            e_loc_all = jax.lax.stop_gradient(e_kin_all + e_pot_jnp)  # (nconf,)
            finite = jnp.isfinite(e_loc_all)
            n_fin = jnp.maximum(jnp.sum(finite), 1.0)
            e_mean = jnp.sum(jnp.where(finite, e_loc_all, 0.0)) / n_fin
            var = jnp.sum(jnp.where(finite, (e_loc_all - e_mean) ** 2, 0.0)) / n_fin
            e_err = jnp.sqrt(var) / jnp.sqrt(n_fin)
            e_filled = jnp.where(finite, e_loc_all, e_mean)
            center = jnp.median(e_filled)
            mad = jnp.sum(jnp.where(finite, jnp.abs(e_loc_all - center), 0.0)) / n_fin
            e_clip_all = jnp.clip(e_filled, center - 5.0 * mad,
                                  center + 5.0 * mad)
            e_mean_clip = jnp.sum(jnp.where(finite, e_clip_all, 0.0)) / n_fin
            frac_finite = n_fin / e_loc_all.shape[0]

        # freeze: always-frozen keys + staged keys (frozen for first freeze_steps)
        active_freeze = set(freeze)
        if it < freeze_steps:
            active_freeze |= set(freeze_staged)
        for fk in active_freeze:
            grads[fk] = jax.tree_util.tree_map(jnp.zeros_like, grads[fk])
        # Non-finite grad guard (Oracle Q5): if the global grad norm is not
        # finite, zero the whole update so params can NEVER latch to NaN. Belt-
        # and-suspenders on top of the finite-masked loss.
        gnorm = optax.global_norm(grads)
        grads = jax.tree_util.tree_map(
            lambda g: jnp.where(jnp.isfinite(gnorm), g, 0.0), grads)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        # Reuse e_kin_all from chunked path, or compute for standard path
        if grad_chunk_size is None or grad_chunk_size >= nconf:
            e_kin_all = local_kinetic(params, coords)  # (nconf,) — standard path
        ekin = np.asarray(e_kin_all)
        ek_fin = ekin[np.isfinite(ekin)]                       # for readable logs
        ek_lo = float(ek_fin.min()) if ek_fin.size else float("nan")
        ek_hi = float(ek_fin.max()) if ek_fin.size else float("nan")
        hist["iter"].append(it); hist["energy"].append(float(e_mean))
        hist["energy_clip"].append(float(e_mean_clip))
        hist["error"].append(float(e_err)); hist["accept"].append(float(acc))
        hist["ekin_min"].append(ek_lo)
        hist["ekin_max"].append(ek_hi)
        hist.setdefault("frac_finite", []).append(float(frac_finite))

        if adapt_tstep:
            hist["tstep"].append(float(tstep))
            _adapt_window_acc.append(float(acc))
            if len(_adapt_window_acc) >= adapt_every:
                window_acc = float(np.mean(_adapt_window_acc))
                if window_acc > 0.0:  # guard against a fully-rejected window
                    scale = (window_acc / target_accept) ** adapt_damping
                    tstep = float(np.clip(tstep * scale, tstep_bounds[0], tstep_bounds[1]))
                _adapt_window_acc = []

        if it % log_every == 0:
            # drop rate = fraction of walkers with non-finite E_loc (near-node
            # poison). Oracle: alert if this climbs >~1% (real ansatz/sampler
            # degradation vs benign measure-zero outliers).
            drop = 1.0 - float(frac_finite)
            msg = (f"Iter {it:4d}: E = {float(e_mean_clip):.5f} +/- {float(e_err):.5f} Ha"
                   f"  acc={acc:.2f}  Ekin[{ek_lo:.2f},{ek_hi:.2f}]  drop={drop:.3%}")
            if hf_energy is not None:
                msg += f"  vs HF: {float(e_mean_clip)-hf_energy:+.4f}"
            print(msg, flush=True)

    if return_coords and return_opt_state:
        return params, hist, coords, opt_state
    if return_coords:
        return params, hist, coords
    if return_opt_state:
        return params, hist, opt_state
    return params, hist

def folx_vmc_train_twist_average(
    mol, mf, ewald, coords0, kpts, weights=None,
    n_iter=200, mcmc_steps=10, tstep=0.3, lr=1e-3,
    log_every=20, hf_energy=None, freeze=(), freeze_staged=(),
    freeze_steps=0, grad_clip=1.0, chunk_size=None, ecp=None, **kwargs
):
    """⚠️ UNVERIFIED / NOT IN BASELINE_MATRIX.md (2026-08 code review):

    This parallel twist-averaging path has NEVER produced a result recorded
    as trustworthy in runs/BASELINE_MATRIX.md, despite being imported by
    several scripts under runs/*/kpoint-*/ and tests/kpoint/. Known-fixed
    bugs in the SEQUENTIAL twist path (train.folx_vmc_twist_deeperwin,
    see its docstring) -- (a) build_log_psi_backflow's KRHF/UHF mo_coeff
    dispatch collision, (b) missing complex_output for the K-point phase
    gradient in the kinetic energy, (c) metropolis_sweep comparing a
    possibly-complex log_psi ratio without jnp.real -- were fixed THERE but
    NOT audited or fixed in this function. Do not trust energies from this
    path without re-verifying all three against the fixes in
    wf.jax.backflow / metropolis_sweep first. Prefer
    train.folx_vmc_twist_deeperwin for new K-point work until this is
    audited.

    Twist-averaged VMC training (Phase 3).
    
    Train wavefunction parameters with twist-averaged boundary conditions:
    compute energy and gradients for multiple k-points, then average.
    
    Args:
        mol: PySCF Cell object
        mf: Mean-field object  
        ewald: EwaldSum object
        coords0: Initial coordinates (nconf, nelec, 3)
        kpts: k-points list/array, each (3,) or None for Γ
        weights: k-point weights (n_kpts,), None = uniform
        n_iter: Training iterations
        mcmc_steps: MCMC steps per iteration
        tstep: MCMC step size
        lr: Learning rate
        log_every: Logging frequency
        hf_energy: HF energy for reporting
        freeze: Parameters to freeze throughout
        freeze_staged: Parameters to freeze initially
        freeze_steps: Steps before unfreezing freeze_staged
        grad_clip: Gradient clipping (median-MAD units)
        chunk_size: Walker chunk size for memory
        ecp: optional FolxECP (pbc.ecp_folx). When given, its per-config nonlocal
            + local pseudopotential energy is ADDED to the Ewald potential
            (stop-gradient, like Ewald). None (default) = all-electron, no ECP.
        **kwargs: Other parameters passed to build_log_psi
        
    Returns:
        params: Optimized parameters
        hist: Training history with per-k energies
    """
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    from pyqmc.wf.jax.unified import make_local_kinetic, make_loss
    import folx
    
    # ========== Input Validation ==========
    # Validate k-points
    if kpts is None or len(kpts) == 0:
        raise ValueError("kpts must be a non-empty list or array")
    
    # Convert and validate k-point dimensions
    kpts_validated = []
    for i, k in enumerate(kpts):
        if k is None:
            kpts_validated.append(None)  # Γ-point
        else:
            k_arr = jnp.array(k)
            if k_arr.shape != (3,):
                raise ValueError(
                    f"k-point {i} must be 3D vector, got shape {k_arr.shape}"
                )
            kpts_validated.append(k_arr)
    kpts = kpts_validated
    n_kpts = len(kpts)
    
    # Validate and normalize weights
    if weights is None:
        weights = jnp.ones(n_kpts) / n_kpts
    else:
        weights = jnp.array(weights)
        if len(weights) != n_kpts:
            raise ValueError(
                f"Weights length {len(weights)} doesn't match k-points {n_kpts}"
            )
        if jnp.any(weights < 0):
            raise ValueError("All weights must be non-negative")
        
        weight_sum = jnp.sum(weights)
        if not jnp.allclose(weight_sum, 1.0, atol=1e-6):
            import warnings
            warnings.warn(
                f"Weights sum to {float(weight_sum):.6f}, normalizing to 1.0"
            )
        weights = weights / weight_sum
    
    print(f"Twist-average: {n_kpts} k-points, weights={weights}")
    
    # Create log_psi for each k
    # SIMPLIFIED FIX: Create independent log_psi per k
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    
    log_psi_list = []
    params_list = []
    
    print(f"Building {len(kpts)} log_psi functions...", flush=True)
    for i, k in enumerate(kpts):
        print(f"  [K-POINT {i}/{len(kpts)}] Starting build for k={k}...", flush=True)
        # For each k, build complete wavefunction with k-dependent Slater
        # Pass kpts=k to get proper Bloch phase exp(ik·r) in GTO
        log_psi_k, params_k = build_log_psi_backflow(mol, mf, kpts=k, **kwargs)
        print(f"  [K-POINT {i}/{len(kpts)}] ✓ Completed", flush=True)
        log_psi_list.append(log_psi_k)
        params_list.append(params_k)
    
    print(f"All {len(kpts)} log_psi functions built successfully", flush=True)
    
    # Use first k's params (Jastrow/backflow are k-independent by construction).
    # Physical justification:
    #   - Jastrow: electron-electron correlation in real space (no k-dependence)
    #   - Backflow: coordinate transformation in real space (no k-dependence)
    #   - MO coefficients: k-dependent but come from mf.mo_coeff, not trainable params
    # Therefore all params_k should be identical. Use any (convention: first).
    params = params_list[0]
    
    # Optional validation: verify all k-points produced identical parameters
    if len(params_list) > 1:
        for i, p_k in enumerate(params_list[1:], start=1):
            try:
                all_close = jax.tree_util.tree_all(
                    jax.tree_map(lambda a, b: jnp.allclose(a, b, rtol=1e-5), params, p_k)
                )
                if not all_close:
                    import warnings
                    warnings.warn(
                        f"K-point {i} parameters differ from k=0. "
                        f"This is unexpected for Jastrow/backflow (should be k-independent). "
                        f"Proceeding with k=0 params."
                    )
            except:
                pass  # Skip validation if tree structures differ
    
    # P0优化：预编译kinetic和loss函数（循环外创建，避免每次迭代重复）
    print("=" * 60, flush=True)
    print("PRE-COMPILING kinetic and loss functions...", flush=True)
    print("=" * 60, flush=True)
    
    import time as time_module
    local_kin_list = []
    grad_fn_list = []
    
    for i, log_psi in enumerate(log_psi_list):
        print(f"\n[K-POINT {i+1}/{len(kpts)}] Pre-compiling...", flush=True)
        
        print(f"  Step 1/2: Creating kinetic function...", flush=True)
        t0 = time_module.time()
        local_kin = make_local_kinetic(log_psi)
        local_kin_list.append(local_kin)
        print(f"    ✓ Done in {time_module.time()-t0:.1f}s", flush=True)
        
        print(f"  Step 2/2: Creating loss/gradient function...", flush=True)
        t0 = time_module.time()
        grad_fn = make_loss(log_psi, local_kin, clip_width=5.0)
        grad_fn_list.append(grad_fn)
        print(f"    ✓ Done in {time_module.time()-t0:.1f}s", flush=True)
    
    print("\n" + "=" * 60, flush=True)
    print("✓ All kinetic and loss functions pre-compiled", flush=True)
    print("=" * 60 + "\n", flush=True)
    
    print("Setting up optimizer...", flush=True)
    # Setup optimizer
    opt = optax.adam(lr)
    print("Pre opt.init", flush=True)
    opt_state = opt.init(params)
    print("Post opt.init ✓", flush=True)
    
    print("Pre PBC setup", flush=True)
    # PBC wrapping
    invvec = jnp.linalg.inv(jnp.array(mol.lattice_vectors())) if hasattr(mol, 'lattice_vectors') else None
    latvec = jnp.array(mol.lattice_vectors()) if hasattr(mol, 'lattice_vectors') else None
    print("Post PBC setup ✓", flush=True)
    
    print("Creating freeze masks...", flush=True)
    # Freeze masks
    def get_mask(p, frozen_keys):
        return jax.tree_map(lambda x: jnp.zeros_like(x), 
                           {k: v for k, v in p.items() if k in frozen_keys})
    
    all_frozen = set(freeze) | set(freeze_staged)
    print("Freeze masks created ✓", flush=True)
    
    print("Creating history dict...", flush=True)
    # History
    hist = {"energy": [], "kinetic": [], "potential": [], "acceptance": []}
    for i in range(n_kpts):
        hist[f"energy_k{i}"] = []
    print(f"History dict created with {n_kpts} k-points ✓", flush=True)
    
    print("Initializing RNG...", flush=True)
    # RNG
    key = jax.random.PRNGKey(0)
    coords = coords0.copy()
    print("RNG initialized ✓", flush=True)
    
    print("Entering training loop...", flush=True)
    # Training loop
    for it in range(n_iter):
        if it == 0:
            print(f"\n[Iter {it}] Starting first iteration (expect slow JAX compilation)...", flush=True)
            import time as time_diagnostic
            t_iter_start = time_diagnostic.time()
        
        # MCMC sweep (use first k's log_psi for sampling)
        if it == 0:
            print(f"  [1/5] MCMC sweep...", flush=True)
            t0 = time_diagnostic.time()
        log_psi_batched = jax.vmap(log_psi_list[0], in_axes=(None, 0))
        coords, new_key, acc = metropolis_sweep(
            log_psi_batched, params, coords, key, tstep, mcmc_steps,
            invvec, latvec
        )
        if it == 0:
            print(f"    ✓ {time_diagnostic.time()-t0:.1f}s", flush=True)
            print(f"  [2/5] Compute potential...", flush=True)
            t0 = time_diagnostic.time()
        key = new_key  # Update key for next iteration
        
        # Compute potential (shared across all k)
        # EwaldSum.energy returns (ee, ei, ii) for each config
        e_pot_list = []
        for c in coords:
            ee, ei, ii = ewald.energy(c)
            e_pot_list.append(ee + ei + ii)
        e_pot = jnp.array(e_pot_list)  # (nconf,)
        if it == 0:
            print(f"    ✓ {time_diagnostic.time()-t0:.1f}s", flush=True)
        
        # optional ccECP pseudopotential: local + nonlocal, added to
        # the potential; stop-gradient like Ewald
        if ecp is not None:
            # Auto-bind ECP to first k-point's log_psi if not already bound
            # This prevents user error of passing FolxECP(cell, None)
            if ecp.signed_batched is None:
                import warnings
                warnings.warn(
                    "ECP was initialized without signed_batched function. "
                    "Auto-binding to first k-point's log_psi. "
                    "To avoid this warning, initialize as: "
                    "ecp = FolxECP(cell, log_psi.signed_batched)"
                )
                from pyqmc.pbc.ecp_folx import FolxECP
                ecp = FolxECP(mol, log_psi_list[0].signed_batched)
            
            cnp = np.asarray(coords)
            ecp_energy = ecp.energy(params, cnp)  # Already returns real (see ecp_folx.py)
            if jnp.iscomplexobj(ecp_energy):
                raise ValueError(
                    f"ECP energy must be real, got {ecp_energy.dtype}")
            e_pot = e_pot + jnp.asarray(ecp_energy, dtype=jnp.float32)
        
        # Compute energy and gradients for each k
        if it == 0:
            print(f"  [3/5] Compute energy and gradients for {len(log_psi_list)} k-points...", flush=True)
            t0 = time_diagnostic.time()
        
        energies_k = []
        grads_k = []
        e_kin_k_list = []
        
        # 使用预编译的函数（P0优化）
        for i, (log_psi, local_kin, grad_fn) in enumerate(zip(log_psi_list, local_kin_list, grad_fn_list)):
            if it == 0 and i == 0:
                print(f"    k-point 0/{len(log_psi_list)}: computing kinetic...", flush=True)
            e_kin = local_kin(params, coords)
            e_kin_k_list.append(e_kin)
            
            # Total energy for this k
            e_total = e_kin + e_pot
            E_k = jnp.mean(e_total)
            energies_k.append(E_k)
            
            # 使用预编译的gradient函数
            if it == 0 and i == 0:
                print(f"    k-point 0/{len(log_psi_list)}: computing gradients (JAX compilation)...", flush=True)
            (surr, (e_mean, e_err, e_mean_clip, frac_finite)), grads = grad_fn(
                params, coords, e_pot
            )
            grads_k.append(grads)
        
        if it == 0:
            print(f"    ✓ All k-points done: {time_diagnostic.time()-t0:.1f}s", flush=True)
            print(f"  [4/5] Average gradients...", flush=True)
            t0 = time_diagnostic.time()
        
        # Weighted average
        E_avg = jnp.sum(weights * jnp.array(energies_k))
        
        # Average gradients
        grads_avg = jax.tree_map(
            lambda *gs: jnp.sum(jnp.array([w * g for w, g in zip(weights, gs)]), axis=0),
            *grads_k
        )
        
        if it == 0:
            print(f"    ✓ {time_diagnostic.time()-t0:.1f}s", flush=True)
            print(f"  [5/5] Apply optimizer update...", flush=True)
            t0 = time_diagnostic.time()
        
        # Apply freeze masks (simplified - zero out frozen gradients)
        frozen_now = set(freeze)
        if it < freeze_steps:
            frozen_now |= set(freeze_staged)
        
        if frozen_now:
            for fkey in frozen_now:  # Renamed from 'key' to avoid conflict
                if fkey in grads_avg:
                    grads_avg[fkey] = jax.tree_map(jnp.zeros_like, grads_avg[fkey])
        
        # Update
        updates, opt_state = opt.update(grads_avg, opt_state)
        params = optax.apply_updates(params, updates)
        
        if it == 0:
            print(f"    ✓ {time_diagnostic.time()-t0:.1f}s", flush=True)
            t_iter_total = time_diagnostic.time() - t_iter_start
            print(f"\n✓ First iteration complete: {t_iter_total:.1f}s", flush=True)
            print(f"  (Subsequent iterations should be faster)\n", flush=True)
        
        # Log - validate complex energies before casting
        if jnp.iscomplexobj(E_avg):
            imag_part = float(jnp.abs(E_avg.imag))
            if imag_part > 1e-6:  # 1 μHa threshold
                import warnings
                warnings.warn(
                    f"Iteration {it}: Energy has significant imaginary part {imag_part:.2e} Ha. "
                    f"This may indicate numerical errors or incorrect complex arithmetic."
                )
            E_avg_real = float(E_avg.real)
        else:
            E_avg_real = float(E_avg)
        
        hist["energy"].append(E_avg_real)
        hist["kinetic"].append(float(jnp.mean(e_kin_k_list[0]).real))
        hist["potential"].append(float(jnp.mean(e_pot)))
        hist["acceptance"].append(float(acc))
        
        for i, E_k in enumerate(energies_k):
            if jnp.iscomplexobj(E_k):
                imag_k = float(jnp.abs(E_k.imag))
                if imag_k > 1e-6:
                    import warnings
                    warnings.warn(f"Iteration {it}, k-point {i}: Imaginary energy {imag_k:.2e} Ha")
                E_k_real = float(E_k.real)
            else:
                E_k_real = float(E_k)
            hist[f"energy_k{i}"].append(E_k_real)
        
        if it % log_every == 0:
            e_kin_str = f"[{jnp.min(e_kin_k_list[0]):.2f},{jnp.max(e_kin_k_list[0]):.2f}]"
            hf_str = f"  vs HF: {E_avg-hf_energy:+.4f}" if hf_energy else ""
            print(f"Iter {it:4d}: E = {E_avg:.5f} Ha  acc={acc:.2f}  "
                  f"Ekin{e_kin_str}{hf_str}")
    
    return params, hist


def folx_vmc_train_multi_k(log_psi, params, ewald_list, coords0, n_kpts,
                            n_iter=200, mcmc_steps=10, tstep=0.4, lr=1e-2,
                            log_every=10, rng_seed=42, hf_energy=None,
                            freeze=(), grad_clip=None, k_schedule="random",
                            k_weights=None, adapt_tstep=False, target_accept=0.5,
                             adapt_every=20, adapt_damping=0.5,
                             tstep_bounds=(1e-3, 5.0), state=None,
                             return_state=False, checkpoint_dir=None,
                             checkpoint_every=None, resume_from=None,
                             state_policy="shared", model_fingerprint=None,
                             overwrite_checkpoints=False,
                             save_final_checkpoint=True):
    """VMC training driver for the SINGLE shared log_psi(params, xyz, k_idx)
    produced by wf.jax.backflow.build_log_psi_backflow_multi_k -- the
    architecture that replaces the per-k-point-log_psi round-robin approach
    in train.folx_vmc_twist_deeperwin (added 2026-08-08, see
    CODE_REVIEW_REPORT_20260807.md "架构重构" sections for the full
    rationale and the Oracle diagnostic experiments that motivated it).

    Key differences from folx_vmc_train + the old round-robin wrapper:
      1. ONE make_local_kinetic/make_loss/log_psi_batched, built ONCE before
         the training loop (has_extra_arg=True) -- switching k_idx never
         retraces or recompiles (verified 2026-08-08: alternating k_idx
         across repeated calls shows only the FIRST call per function is
         slow; all subsequent calls, any k_idx, hit the JIT cache).
      2. k_idx is sampled EVERY iteration (not held fixed for
         ``iters_per_twist`` steps then switched) -- this matches the
         ACTUAL DeepErwin algorithm (verified against mdsunivie/deeperwin's
         optimize_shared_wavefunction() and arXiv:2405.07599 Sec 2.2: "At
         every optimization step we randomly sample a symmetry-reduced
         twist to optimize next"). The OLD architecture could only afford
         a large dwell time (D=20) because each switch cost ~10-14s to
         recompile; with recompilation eliminated, resampling every step
         (D=1, DeepErwin's own practice) is now cheap enough to use
         directly, without the D-tuning tradeoff Oracle identified (chronic
         forgetting favors small D; per-switch overhead favored large D --
         removing the per-switch overhead removes that tradeoff).
      3. Walkers: ONE shared walker population (not per-k-point), matching
         the old architecture's choice (not per-k independent walkers as in
         a true parallel twist-average) -- this keeps the same
         coords0/ewald_list correspondence contract described below and is
         the minimal change from the existing round-robin design. Each
         iteration resamples via Metropolis under the walkers' CURRENT
         k_idx wavefunction before computing that iteration's gradient, so
         over many iterations the walker distribution tracks whichever
         k-point was just sampled -- acceptable because between-iteration
         MCMC mixing (mcmc_steps per iteration) re-equilibrates before the
         gradient step, unlike the old architecture's between-SEGMENT gaps
         of up to (n_kpts-1)*iters_per_twist steps.
      4. "det" is NOT a real pytree key here (build_log_psi_backflow_multi_k
         returns params["det"]={}) -- there is nothing k-point-specific left
         in params to swap between iterations. freeze=("det",) is a no-op
         (kept for call-site compatibility with the old convention) since
         there is no "det" content to freeze.

    Args:
        log_psi: 3-argument closure from build_log_psi_backflow_multi_k,
            log_psi(params, xyz, k_idx) -> complex scalar.
        params: init_params from build_log_psi_backflow_multi_k
            ({"det": {}, "jastrow": ..., "nn": ...}).
        ewald_list: list of length n_kpts of pbc.ewald.EwaldSum instances,
            ONE PER k-point index (potential energy itself does not depend
            on k-point phase, but EwaldSum instances are built from a
            specific cell object -- pass the SAME EwaldSum for every index
            if there is only one physical cell, e.g.
            ``ewald_list = [ewald] * n_kpts``; a list keeps the interface
            uniform for future extensions where per-k potentials might
            legitimately differ).
        coords0: (nconf, nelec, 3) initial walker positions.
        n_kpts: number of k-points log_psi supports (must match
            log_psi.n_kpts if that attribute is set).
        k_schedule: "random" (default, DeepErwin's verified algorithm --
            resample k_idx every iteration, weighted by k_weights) or
            "round_robin" (cycle 0,1,...,n_kpts-1,0,1,... every iteration --
            provided for controlled comparison against "random", NOT
            recommended as the primary choice per the DeepErwin verification
            above).
        k_weights: (n_kpts,) sampling weights for "random" schedule, None =
            uniform (1/n_kpts each).
        adapt_tstep / target_accept / adapt_every / adapt_damping /
            tstep_bounds: same meaning and defaults as folx_vmc_train's
            adaptive-step-size mechanism (see its docstring). Added here for
            the same reason: a 1600-iteration K-point run showed acceptance
            rate collapsing from 0.53 to 0.29 with a fixed tstep (see
            CODE_REVIEW_REPORT_20260807.md), and single-k-point training
            already shows the same downward trend at only 400 iterations --
            this is a training-loop-level gap, not specific to multi-k-point
            scheduling, so it is fixed identically in both functions.
        state: optional plain-Python continuation dictionary returned by an
            earlier call with ``return_state=True``. It owns per-k walker
            coordinates, JAX PRNG keys, adaptive timestep/window state, the
            shared optax state, the global iteration position, and deterministic
            schedule state. Passing state enables per-k walker mode; ``coords0``
            and ``rng_seed`` are then ignored after validating the saved state.
            Newly returned states include a training configuration snapshot,
            which is validated when present. Legacy v1 in-memory states without
            that snapshot remain accepted but cannot detect configuration drift.
            Requires ``state_policy="per_k"``.
        return_state: if True, return ``(params, hist, state)`` and use per-k
            walker/key/adaptation state. Requires ``state_policy="per_k"``.
            Default False preserves the exact ``(params, hist)`` contract.
        state_policy: ``"shared"`` (default) preserves the original single
            shared walker/key trajectory. ``"per_k"`` explicitly selects one
            independent walker/key/adaptation state per k-point, even when no
            state is returned or checkpointed. All continuation/checkpoint
            arguments require ``"per_k"`` so they cannot implicitly change the
            sampling algorithm.
        model_fingerprint: optional caller-owned JSON-safe model identity. It is
            required for disk checkpoint save/resume and compared exactly after
            canonical JSON normalization. The caller is responsible for
            including canonical cell/atoms/lattice/k-points, ansatz and code
            identifier, and Ewald/energy frame. This function deliberately does
            not guess how those physics objects should be serialized. Explicit
            per-k in-memory state includes and validates it when supplied.
        checkpoint_dir: optional directory for atomic versioned ``.npz``
            checkpoints. Requires a positive ``checkpoint_every``. Enabling it
            requires ``state_policy="per_k"`` and saves completed iteration
            boundaries as ``multi_k_checkpoint_XXXXXXXX.npz``.
        checkpoint_every: completed-iteration interval for automatic saves.
            Has no effect unless ``checkpoint_dir`` is provided.
        overwrite_checkpoints: if True, permit replacing an existing checkpoint
            destination. Default False fails loudly on path collisions.
        save_final_checkpoint: when checkpointing and ``n_iter > 0``, save the
            final completed iteration if it was not already saved by the regular
            interval. Default True.
        resume_from: optional checkpoint path. The checkpoint is reconstructed
            against optimizer/parameter templates derived from incoming
            ``params``. ``n_iter`` then means additional iterations. Cannot be
            combined with the in-memory ``state`` argument and requires
            ``state_policy="per_k"``.
        Other args: same meaning as folx_vmc_train.

    Returns:
        (params, hist) where hist additionally has "k_idx" (per-iteration
        sampled k-point index) alongside the usual "energy"/"accept"/etc.
        keys, so callers can group by k_idx post-hoc for per-k-point energy
        statistics (mirrors train.folx_vmc_twist_deeperwin's hist["twist_idx"]
        convention for drop-in compatibility with existing analysis scripts).
        ``hist["per_k"]`` adds aggregate diagnostics without changing any
        existing history key. If return_state=True, the state dictionary is a
        third return value.
    """
    from pyqmc.wf.jax.unified import make_local_kinetic, make_loss

    def _require_integer(name, value, minimum):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < minimum):
            qualifier = "non-negative" if minimum == 0 else "positive"
            raise ValueError(f"{name} must be a {qualifier} integer; got {value!r}.")
        return int(value)

    def _require_finite(name, value, *, positive=False, nonnegative=False):
        if isinstance(value, (bool, np.bool_)):
            valid = False
        else:
            try:
                scalar = float(value)
                valid = np.isfinite(scalar)
            except (TypeError, ValueError, OverflowError):
                valid = False
        if not valid or (positive and scalar <= 0.0) or (nonnegative and scalar < 0.0):
            qualifier = "positive" if positive else "non-negative"
            raise ValueError(f"{name} must be finite {qualifier}; got {value!r}.")
        return scalar

    if getattr(log_psi, "requires_ecp", False):
        raise ValueError(
            "folx_vmc_train_multi_k does not support ECP/pseudopotential "
            "systems yet (log_psi.requires_ecp=True) -- "
            "build_log_psi_backflow_multi_k itself rejects ECP cells, so "
            "seeing this means log_psi was built some other way. No validated "
            "runtime multi-k ECP training path is currently supported; run "
            "separately validated single-k jobs with FolxECP until multi-k ECP "
            "support is implemented and tested.")
    n_iter = _require_integer("n_iter", n_iter, 0)
    mcmc_steps = _require_integer("mcmc_steps", mcmc_steps, 1)
    log_every = _require_integer("log_every", log_every, 1)
    adapt_every = _require_integer("adapt_every", adapt_every, 1)
    n_kpts = _require_integer("n_kpts", n_kpts, 1)
    tstep = _require_finite("tstep", tstep, positive=True)
    lr = _require_finite("lr", lr, nonnegative=True)
    if grad_clip is not None:
        grad_clip = _require_finite("grad_clip", grad_clip, positive=True)
    try:
        target_accept_value = float(target_accept)
    except (TypeError, ValueError, OverflowError):
        target_accept_value = np.nan
    if (isinstance(target_accept, (bool, np.bool_))
            or not np.isfinite(target_accept_value)
            or not 0.0 < target_accept_value <= 1.0):
        raise ValueError(
            f"target_accept must be finite and in (0, 1]; got {target_accept!r}.")
    target_accept = target_accept_value
    adapt_damping = _require_finite(
        "adapt_damping", adapt_damping, positive=True)
    try:
        bounds_length = len(tstep_bounds)
    except TypeError as exc:
        raise ValueError("tstep_bounds must contain exactly two values.") from exc
    if bounds_length != 2:
        raise ValueError("tstep_bounds must contain exactly two values.")
    tstep_bounds = tuple(
        _require_finite("tstep_bounds", bound, positive=True)
        for bound in tstep_bounds)
    if tstep_bounds[0] > tstep_bounds[1]:
        raise ValueError("tstep_bounds must satisfy min <= max.")
    if not isinstance(params, dict):
        raise ValueError("params must be a top-level mapping of parameter groups.")
    try:
        freeze = tuple(freeze)
    except TypeError as exc:
        raise ValueError("freeze must be an iterable of top-level parameter keys.") from exc
    unknown_freeze = sorted(set(freeze).difference(params))
    if unknown_freeze:
        raise ValueError(f"freeze contains unknown top-level parameter keys: {unknown_freeze}.")
    if len(ewald_list) != n_kpts:
        raise ValueError(
            f"ewald_list length {len(ewald_list)} does not match n_kpts={n_kpts}.")
    log_psi_n_kpts = getattr(log_psi, "n_kpts", None)
    if log_psi_n_kpts is not None and int(log_psi_n_kpts) != n_kpts:
        raise ValueError(
            f"log_psi.n_kpts={int(log_psi_n_kpts)} does not match n_kpts={n_kpts}.")
    if k_schedule not in ("random", "round_robin"):
        raise ValueError(
            f"Unknown k_schedule={k_schedule!r}; expected 'random' or 'round_robin'.")
    if state_policy not in ("shared", "per_k"):
        raise ValueError(
            f"Unknown state_policy={state_policy!r}; expected 'shared' or 'per_k'.")
    continuation_requested = (
        state is not None or return_state or checkpoint_dir is not None
        or resume_from is not None)
    if continuation_requested and state_policy != "per_k":
        raise ValueError(
            "state, return_state, checkpoint_dir, and resume_from require "
            "state_policy='per_k'; the default state_policy='shared' preserves "
            "the legacy shared-walker algorithm.")
    if state is not None and resume_from is not None:
        raise ValueError("state and resume_from are mutually exclusive.")
    if (checkpoint_dir is not None or resume_from is not None) and model_fingerprint is None:
        raise ValueError(
            "model_fingerprint is required when checkpoint_dir or resume_from is used.")
    canonical_fingerprint = (
        None if model_fingerprint is None else
        _canonical_json_value(model_fingerprint, "model_fingerprint"))
    if checkpoint_dir is None and checkpoint_every is not None:
        raise ValueError("checkpoint_every requires checkpoint_dir.")
    if checkpoint_dir is not None:
        if not isinstance(checkpoint_every, (int, np.integer)) or checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be a positive integer.")
        checkpoint_dir = Path(checkpoint_dir)
    if k_weights is None:
        k_weights = np.ones(n_kpts, dtype=np.float64) / n_kpts
    else:
        k_weights = np.asarray(k_weights, dtype=np.float64)
        if k_weights.shape != (n_kpts,):
            raise ValueError(
                f"k_weights must have shape ({n_kpts},); got {k_weights.shape}.")
        if not np.all(np.isfinite(k_weights)) or np.any(k_weights < 0.0):
            raise ValueError("k_weights must contain finite, non-negative values.")
        if k_weights.sum() <= 0.0:
            raise ValueError("k_weights must have a positive sum.")
        k_weights = k_weights / k_weights.sum()

    training_config = _multi_k_training_config(
        lr, grad_clip, adapt_tstep, target_accept, adapt_every,
        adapt_damping, tstep_bounds, mcmc_steps, freeze, state_policy,
        canonical_fingerprint)

    local_kinetic = make_local_kinetic(log_psi, has_extra_arg=True)
    grad_fn = make_loss(
        log_psi, local_kinetic, has_extra_arg=True,
        return_local_kinetic=True)
    log_psi_batched = jax.jit(jax.vmap(log_psi, in_axes=(None, 0, None)))

    schedule = _make_lr_schedule(lr, 0, None)
    if grad_clip is not None:
        opt = optax.chain(optax.clip_by_global_norm(grad_clip),
                          optax.adam(learning_rate=schedule))
    else:
        opt = optax.adam(learning_rate=schedule)
    opt_state_template = opt.init(params)
    state_mode = state_policy == "per_k"
    k_rng = np.random.default_rng(rng_seed + 1)  # separate stream from MCMC keys
    if resume_from is not None:
        params, state = load_multi_k_checkpoint(
            resume_from, params_template=params,
            opt_state_template=opt_state_template,
            expected_config=training_config)
    if state is None:
        opt_state = opt_state_template
        start_iter = 0
        fresh_coords = _finite_numeric_array(coords0, "coords0")
        if fresh_coords.ndim != 3 or fresh_coords.shape[-1] != 3:
            raise ValueError(
                "coords0 must have shape (nconf, nelec, 3); "
                f"got {tuple(fresh_coords.shape)}.")
        if fresh_coords.shape[0] <= 0 or fresh_coords.shape[1] <= 0:
            raise ValueError("coords0 must have non-empty nconf and nelec axes.")
        coords = jnp.asarray(fresh_coords, dtype=jnp.float32)
        nconf = coords.shape[0]
        if state_mode:
            # JAX device state (GPU if available): one independent chain and
            # key per k-point. The NumPy Ewald transfer remains below.
            coords_by_k = jnp.repeat(coords[None, ...], n_kpts, axis=0)
            keys_by_k = jax.random.split(jax.random.PRNGKey(rng_seed), n_kpts)
            tsteps_by_k = np.full(n_kpts, float(tstep), dtype=np.float64)
            adapt_window_sum = np.zeros(n_kpts, dtype=np.float64)
            adapt_window_count = np.zeros(n_kpts, dtype=np.int64)
        else:
            key = jax.random.PRNGKey(rng_seed)
    else:
        if not isinstance(state, dict):
            raise ValueError("state must be a plain Python dict returned by this function.")
        required = {
            "n_kpts", "coords", "keys", "tsteps", "adapt_window_sum",
            "adapt_window_count", "opt_state", "iteration", "schedule",
        }
        missing = sorted(required.difference(state))
        if missing:
            raise ValueError(f"state is missing required keys: {missing}.")
        saved_version = np.asarray(state.get("version", np.int64(1)))
        if saved_version.shape != () or saved_version.dtype.kind not in "iu":
            raise ValueError("state['version'] must be an integer scalar.")
        state_version = int(saved_version)
        if state_version != 1:
            raise ValueError(f"unsupported state version {state_version}.")
        saved_n_kpts = np.asarray(state["n_kpts"])
        if saved_n_kpts.shape != () or saved_n_kpts.dtype.kind not in "iu":
            raise ValueError("state['n_kpts'] must be an integer scalar.")
        if int(saved_n_kpts) != n_kpts:
            raise ValueError(
                f"state n_kpts={int(saved_n_kpts)} does not match n_kpts={n_kpts}.")
        array_state = {
            "coords": state["coords"],
            "keys": state["keys"],
            "tsteps": state["tsteps"],
            "adapt_window_sum": state["adapt_window_sum"],
            "adapt_window_count": state["adapt_window_count"],
        }
        (saved_coords, saved_keys, saved_tsteps, saved_window_sum,
         saved_window_count) = _validate_state_arrays(
             array_state, n_kpts, "state")
        coords_by_k = jnp.asarray(saved_coords, dtype=jnp.float32)
        keys_by_k = jnp.asarray(saved_keys)
        tsteps_by_k = np.asarray(saved_tsteps, dtype=np.float64).copy()
        adapt_window_sum = np.asarray(saved_window_sum, dtype=np.float64).copy()
        adapt_window_count = saved_window_count.astype(np.int64, copy=True)
        if "config" not in state:
            warnings.warn(
                "Legacy in-memory multi-k state has no training config or model "
                "fingerprint; future versions will require both.",
                DeprecationWarning, stacklevel=2)
        else:
            state_config = state["config"]
            if not isinstance(state_config, dict):
                raise ValueError("state training config must be a plain Python dict.")
            if "model_fingerprint" not in state_config:
                warnings.warn(
                    "Legacy in-memory multi-k state has no model fingerprint; "
                    "future versions will require it.",
                    DeprecationWarning, stacklevel=2)
                expected_legacy_config = dict(training_config)
                expected_legacy_config.pop("model_fingerprint")
                _validate_training_config(
                    state_config, expected_legacy_config, "state")
            else:
                _validate_training_config(
                    state_config, training_config, "state")
        schedule_state = _validate_schedule(state["schedule"], n_kpts, "state")
        if schedule_state["kind"] != k_schedule:
            raise ValueError(
                "state schedule kind does not match k_schedule: "
                f"{schedule_state['kind']!r} != {k_schedule!r}.")
        if not np.array_equal(schedule_state["weights"], k_weights):
            raise ValueError("state schedule weights do not match normalized k_weights.")
        try:
            k_rng.bit_generator.state = schedule_state["rng_state"]
        except (TypeError, ValueError) as exc:
            raise ValueError("state schedule RNG state is invalid.") from exc
        opt_state = state["opt_state"]
        _validate_tree_against_template(
            opt_state, opt_state_template, "state opt_state")
        saved_iteration = np.asarray(state["iteration"])
        if saved_iteration.shape != () or saved_iteration.dtype.kind not in "iu":
            raise ValueError("state['iteration'] must be an integer scalar.")
        start_iter = int(saved_iteration)
        if start_iter < 0:
            raise ValueError("state['iteration'] must be non-negative.")
        nconf = coords_by_k.shape[1]

    if not state_mode and k_schedule == "random":
        # Legacy path intentionally retains one precomputed NumPy schedule,
        # one JAX key, and one shared walker population bit-for-bit.
        k_idx_sequence = k_rng.choice(n_kpts, size=n_iter, p=k_weights)
    elif not state_mode:
        k_idx_sequence = np.arange(n_iter) % n_kpts

    hist = {"iter": [], "energy": [], "energy_clip": [], "error": [],
            "accept": [], "k_idx": [], "ekin_min": [], "ekin_max": []}
    if adapt_tstep:
        hist["tstep"] = []
    _adapt_window_acc = []
    per_k_count = np.zeros(n_kpts, dtype=np.int64)
    per_k_energy = np.zeros(n_kpts, dtype=np.float64)
    per_k_energy_clip = np.zeros(n_kpts, dtype=np.float64)
    per_k_error = np.zeros(n_kpts, dtype=np.float64)
    per_k_accept = np.zeros(n_kpts, dtype=np.float64)
    per_k_frac_finite = np.zeros(n_kpts, dtype=np.float64)
    per_k_ekin_min = np.full(n_kpts, np.inf, dtype=np.float64)
    per_k_ekin_max = np.full(n_kpts, -np.inf, dtype=np.float64)

    for local_it in range(n_iter):
        it = start_iter + local_it if state_mode else local_it
        if state_mode and k_schedule == "random":
            k_idx_val = int(k_rng.choice(n_kpts, p=k_weights))
        elif state_mode:
            k_idx_val = it % n_kpts
        else:
            k_idx_val = int(k_idx_sequence[local_it])
        k_idx = jnp.asarray(k_idx_val, dtype=jnp.int32)
        ewald = ewald_list[k_idx_val]

        if state_mode:
            coords = coords_by_k[k_idx_val]
            key = keys_by_k[k_idx_val]
            active_tstep = float(tsteps_by_k[k_idx_val])
        else:
            active_tstep = tstep
        coords, key, acc = metropolis_sweep(
            log_psi_batched, params, coords, key, active_tstep, mcmc_steps,
            invvec=ewald.jinvvec, latvec=ewald.jlatvec, extra_args=(k_idx,))
        if state_mode:
            coords_by_k = coords_by_k.at[k_idx_val].set(coords)
            keys_by_k = keys_by_k.at[k_idx_val].set(key)

        # Explicit device boundary: walkers transfer from the JAX device to
        # NumPy/CPU for the existing per-configuration Ewald implementation.
        cnp = np.asarray(coords)
        e_pot = np.array([sum(ewald.energy(cnp[c])) for c in range(nconf)],
                         dtype=np.float32)

        (surr, (e_mean, e_err, e_mean_clip, frac_finite,
                e_kin_all)), grads = grad_fn(
                    params, coords, jnp.asarray(e_pot), k_idx)

        for fk in freeze:
            if fk in grads and jax.tree_util.tree_leaves(grads[fk]):
                grads[fk] = jax.tree_util.tree_map(jnp.zeros_like, grads[fk])
        gnorm = optax.global_norm(grads)
        grads = jax.tree_util.tree_map(
            lambda g: jnp.where(jnp.isfinite(gnorm), g, 0.0), grads)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        ekin = np.asarray(e_kin_all)
        ek_fin = ekin[np.isfinite(ekin)]
        ek_lo = float(ek_fin.min()) if ek_fin.size else float("nan")
        ek_hi = float(ek_fin.max()) if ek_fin.size else float("nan")

        hist["iter"].append(it); hist["energy"].append(float(e_mean))
        hist["energy_clip"].append(float(e_mean_clip))
        hist["error"].append(float(e_err)); hist["accept"].append(float(acc))
        hist["k_idx"].append(k_idx_val)
        hist["ekin_min"].append(ek_lo); hist["ekin_max"].append(ek_hi)

        per_k_count[k_idx_val] += 1
        per_k_energy[k_idx_val] += float(e_mean)
        per_k_energy_clip[k_idx_val] += float(e_mean_clip)
        per_k_error[k_idx_val] += float(e_err)
        per_k_accept[k_idx_val] += float(acc)
        per_k_frac_finite[k_idx_val] += float(frac_finite)
        per_k_ekin_min[k_idx_val] = min(per_k_ekin_min[k_idx_val], ek_lo)
        per_k_ekin_max[k_idx_val] = max(per_k_ekin_max[k_idx_val], ek_hi)

        if adapt_tstep:
            hist["tstep"].append(float(active_tstep))
            if state_mode:
                adapt_window_sum[k_idx_val] += float(acc)
                adapt_window_count[k_idx_val] += 1
                if adapt_window_count[k_idx_val] >= adapt_every:
                    window_acc = adapt_window_sum[k_idx_val] / adapt_window_count[k_idx_val]
                    if window_acc > 0.0:
                        scale = (window_acc / target_accept) ** adapt_damping
                        tsteps_by_k[k_idx_val] = float(np.clip(
                            active_tstep * scale, tstep_bounds[0], tstep_bounds[1]))
                    adapt_window_sum[k_idx_val] = 0.0
                    adapt_window_count[k_idx_val] = 0
            else:
                _adapt_window_acc.append(float(acc))
                if len(_adapt_window_acc) >= adapt_every:
                    window_acc = float(np.mean(_adapt_window_acc))
                    if window_acc > 0.0:
                        scale = (window_acc / target_accept) ** adapt_damping
                        tstep = float(np.clip(
                            tstep * scale, tstep_bounds[0], tstep_bounds[1]))
                    _adapt_window_acc = []

        if it % log_every == 0:
            drop = 1.0 - float(frac_finite)
            msg = (f"Iter {it:4d} (k{k_idx_val}): E = {float(e_mean_clip):.5f} +/- {float(e_err):.5f} Ha"
                   f"  acc={acc:.2f}  Ekin[{ek_lo:.2f},{ek_hi:.2f}]  drop={drop:.3%}")
            if hf_energy is not None:
                msg += f"  vs HF: {float(e_mean_clip)-hf_energy:+.4f}"
            print(msg, flush=True)

        completed_iteration = it + 1
        if (checkpoint_dir is not None
                and completed_iteration % checkpoint_every == 0):
            checkpoint_state = _build_multi_k_state(
                n_kpts, coords_by_k, keys_by_k, tsteps_by_k,
                adapt_window_sum, adapt_window_count, opt_state,
                completed_iteration, k_schedule, k_weights, k_rng,
                training_config)
            save_multi_k_checkpoint(
                checkpoint_dir / f"multi_k_checkpoint_{completed_iteration:08d}.npz",
                params, checkpoint_state, overwrite=overwrite_checkpoints)

    final_iteration = start_iter + n_iter
    if (checkpoint_dir is not None and save_final_checkpoint and n_iter > 0
            and final_iteration % checkpoint_every != 0):
        final_checkpoint_state = _build_multi_k_state(
            n_kpts, coords_by_k, keys_by_k, tsteps_by_k,
            adapt_window_sum, adapt_window_count, opt_state,
            final_iteration, k_schedule, k_weights, k_rng,
            training_config)
        save_multi_k_checkpoint(
            checkpoint_dir / f"multi_k_checkpoint_{final_iteration:08d}.npz",
            params, final_checkpoint_state, overwrite=overwrite_checkpoints)

    sampled = per_k_count > 0
    def _per_k_mean(total):
        return np.divide(
            total, per_k_count, out=np.full(n_kpts, np.nan), where=sampled).tolist()

    hist["per_k"] = {
        "count": per_k_count.tolist(),
        "energy_mean": _per_k_mean(per_k_energy),
        "energy_clip_mean": _per_k_mean(per_k_energy_clip),
        "error_mean": _per_k_mean(per_k_error),
        "accept_mean": _per_k_mean(per_k_accept),
        "frac_finite_mean": _per_k_mean(per_k_frac_finite),
        "ekin_min": np.where(sampled, per_k_ekin_min, np.nan).tolist(),
        "ekin_max": np.where(sampled, per_k_ekin_max, np.nan).tolist(),
    }

    if return_state:
        final_state = _build_multi_k_state(
            n_kpts, coords_by_k, keys_by_k, tsteps_by_k,
            adapt_window_sum, adapt_window_count, opt_state,
            start_iter + n_iter, k_schedule, k_weights, k_rng,
            training_config)
        return params, hist, final_state
    return params, hist
