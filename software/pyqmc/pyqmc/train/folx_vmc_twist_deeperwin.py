"""
DeepErwin-style twist averaging: wrapper around folx_vmc_train.

Key idea: Train sequentially on each twist instead of parallel averaging.
"""

import numpy as np
import pandas as pd


def folx_vmc_train_twist_deeperwin(
    mol, mf, ewald, coords0, kpts, weights=None,
    n_iter=100, mcmc_steps=10, tstep=0.3, lr=1e-3, log_every=10,
    hf_energy=0.0, freeze=(), freeze_staged=(), freeze_steps=0, grad_clip=1.0,
    ecp=None, n_shells=2, d_one=128, d_two=16, n_layers=2,
    jastrow_kwargs=None, env_scale=1.0, twist_schedule="round_robin",
    iters_per_twist=10, rng_seed=42
):
    """
    DeepErwin-style: Train each k-point separately in round-robin fashion.
    
    Instead of parallel twist-average (多个grad_fn同时), we do:
    - Build one log_psi per k-point
    - Train k0 for N steps, then k1 for N steps, ... (shared params)
    - Much simpler than true DeepErwin (which uses k_twist injection)
    
    Args:
        twist_schedule: "round_robin" (default, backward-compatible) cycles
            through k-points in a fixed order 0,1,...,n_kpts-1,0,1,... every
            ``iters_per_twist`` steps. "random" instead RANDOMLY samples one
            k-point (weighted by ``weights``) at the start of each segment --
            this matches the ACTUAL DeepErwin algorithm (verified 2026-08-08
            against mdsunivie/deeperwin's optimize_shared_wavefunction() and
            arXiv:2405.07599 Sec 2.2: "At every optimization step we randomly
            sample a symmetry-reduced twist to optimize next"). Combined with
            a SMALL ``iters_per_twist`` (DeepErwin effectively uses D=1, one
            twist per optimizer step), this fixes the catastrophic-forgetting
            divergence found in "round_robin" with D=20 at n_kpts>=4 (see
            CODE_REVIEW_REPORT_20260807.md "Oracle深度诊断" section): the
            revisit gap between consecutive samples of the same twist shrinks
            from (n_kpts-1)*D (worst case, deterministic cycle) to an
            EXPECTED (n_kpts-1) steps under uniform random sampling,
            independent of D, and the forgetting penalty scales
            quadratically with the revisit gap -- so this is not a minor
            tweak, it removes the n_kpts-dependent blowup entirely.
        iters_per_twist: How many iterations per twist before switching
            (dwell time D). For "random" schedule, keep this SMALL (1-4);
            DeepErwin's own practice is D=1 (resample every step).
        rng_seed: base RNG seed for folx_vmc_train's internal MCMC stream.
            Incremented every segment (see below) so consecutive twist
            segments do NOT replay an identical random-number sequence from
            an identical starting point (fixed 2026-08 code review, see
            walker-continuity note below). Also seeds the "random" schedule's
            twist-sampling RNG (separate stream, does not interact with the
            MCMC seed sequence).

    Walker continuity (fixed 2026-08 code review): folx_vmc_train only
    returns (params, hist) -- it does NOT return the trained walker
    positions, so a naive round-robin loop that keeps re-passing the same
    outer ``coords`` variable as ``coords0`` silently RESTARTS every twist
    segment's MCMC chain from the SAME initial (unequilibrated) positions,
    with the SAME RNG seed -- despite a comment previously claiming
    "coords stays at last MCMC state". This version calls folx_vmc_train
    with ``return_coords=True`` and threads the returned walker positions
    (and an incrementing rng_seed) into the next segment, so each segment
    continues the SAME Markov chain instead of independently re-equilibrating
    a fresh one every ``iters_per_twist`` steps.

    Optimizer continuity (fixed 2026-08 code review, confirmed via Job
    71072): folx_vmc_train's ``opt.init(params)`` was called fresh on EVERY
    segment, resetting Adam's moment estimates (and the lr-schedule step
    counter) for "nn"/"jastrow" -- the parameters SHARED and continuously
    trained across all k-points -- every ``iters_per_twist`` steps. This
    measurably slowed convergence of the shared parameters (k-point 1 never
    caught up to k-point 0's convergence level within 200 iters even after
    the det-swap fix above). This version threads ``opt_state`` across
    segments via ``return_opt_state=True`` / ``opt_state=`` so "nn"/
    "jastrow" train on one continuous Adam trajectory across the whole
    round-robin schedule, exactly as if it were one uninterrupted
    ``folx_vmc_train`` call with k-point-dependent minibatches. "det" stays
    frozen throughout (its Adam accumulators sit at their zero-init value
    regardless of which k-point's det values are swapped in, so reusing
    opt_state across a det swap is safe).
    """
    from pyqmc.wf.jax.backflow import build_log_psi_backflow
    from pyqmc.train.folx_vmc import folx_vmc_train
    
    n_kpts = len(kpts)
    if weights is None:
        weights = np.ones(n_kpts) / n_kpts
    
    print("=" * 60, flush=True)
    print(f"DeepErwin-style: {n_kpts} k-points, schedule={twist_schedule}, D={iters_per_twist}", flush=True)
    print("=" * 60, flush=True)
    
    # Build log_psi for each k-point
    print(f"\n[Step 1] Building {n_kpts} log_psi networks...", flush=True)
    import time
    log_psi_list = []
    params_list = []
    
    for i, k in enumerate(kpts):
        print(f"  k-point {i+1}/{n_kpts}...", flush=True)
        t0 = time.time()
        log_psi_k, params_k = build_log_psi_backflow(
            mol, mf, kpts=k,
            n_shells=n_shells, d_one=d_one, d_two=d_two, n_layers=n_layers,
            jastrow_kwargs=jastrow_kwargs, env_scale=env_scale
        )
        log_psi_list.append(log_psi_k)
        params_list.append(params_k)
        print(f"    ✓ {time.time()-t0:.1f}s", flush=True)
    
    # Shared params init: "nn"/"jastrow" ARE bit-identical across k-points
    # (rng_seed=0 default is unchanged across the build_log_psi_backflow calls
    # above), so they can be carried forward as ONE trainable pytree. "det"
    # (the Slater MO coefficients) CANNOT be shared this way: each k-point's
    # crystal orbitals are physically tied to that k-point's own Bloch phase
    # (log_psi_list[twist_idx] applies exp(i k.r) to the AOs via kpts=k), so
    # k1's log_psi evaluated with k0's mo_coeff is not a valid wavefunction
    # for either k-point -- it is a phase/orbital mismatch, not "twist
    # averaging". This was a real bug (found + confirmed 2026-08-07 via
    # Job 71067: k-point 1 never converged near HF while k-point 0 did,
    # because det stayed frozen at params_list[0]["det"] = k0's MOs for
    # EVERY segment, including all of k1's). Fix: swap in each k-point's
    # OWN det immediately before training that segment (see swap below);
    # "nn"/"jastrow" continue evolving across segments as shared params.
    params = params_list[0]
    
    print(f"\n[Step 2] Round-robin training...", flush=True)
    print(f"  Total iterations: {n_iter}")
    print(f"  Iterations per twist: {iters_per_twist}")
    print(f"  Rounds: {n_iter // (iters_per_twist * n_kpts)}")
    
    # Aggregate history
    hist_combined = {
        "energy": [], "acceptance": [], "twist_idx": []
    }
    
    coords = coords0.copy()
    seed_counter = 0
    opt_state = None  # None on the first call -> folx_vmc_train initializes it
    n_segments = (n_iter + iters_per_twist - 1) // iters_per_twist

    # Build the sequence of (twist_idx, is_first_round_flag) for every segment
    # up front, so both schedules share the exact same downstream loop body.
    # "is_first_round_flag" only matters for the freeze_staged warm-up window
    # (kept as "first N segments" for both schedules, matching prior behavior
    # for round_robin where that meant "first full round through all k-points").
    if twist_schedule == "round_robin":
        segment_twists = [i % n_kpts for i in range(n_segments)]
        warmup_segments = n_kpts  # one full round, matches prior round_idx==0
    elif twist_schedule == "random":
        # DeepErwin's actual algorithm (verified 2026-08-08, see docstring):
        # randomly sample a twist EVERY segment, weighted by `weights`.
        # Independent RNG stream from folx_vmc_train's MCMC rng_seed so the
        # two do not interact.
        twist_rng = np.random.default_rng(rng_seed)
        segment_twists = list(twist_rng.choice(n_kpts, size=n_segments, p=weights))
        warmup_segments = n_kpts
    else:
        raise ValueError(
            f"Unknown twist_schedule={twist_schedule!r}; expected "
            f"'round_robin' or 'random'.")

    n_rounds_display = n_iter // (iters_per_twist * n_kpts) if twist_schedule == "round_robin" else n_segments
    print(f"\n[Step 2] {twist_schedule} training...", flush=True)
    print(f"  Total iterations: {n_iter}")
    print(f"  Iterations per twist (dwell time D): {iters_per_twist}")
    print(f"  Segments: {n_segments}" + (f" ({n_rounds_display} rounds)" if twist_schedule == "round_robin" else ""))

    for seg_idx in range(n_segments):
        twist_idx = segment_twists[seg_idx]
        iter_start = seg_idx * iters_per_twist
        iter_end = min(iter_start + iters_per_twist, n_iter)
        n_iter_this = iter_end - iter_start

        if n_iter_this <= 0:
            continue

        print(f"  Segment {seg_idx+1}/{n_segments}: k-point {twist_idx} for {n_iter_this} iters...", flush=True)

        # Swap in THIS k-point's own det (Slater MO coefficients) before
        # training. Fixed 2026-08-07: previously "det" stayed frozen at
        # k-point 0's MOs for every segment regardless of twist_idx,
        # pairing k1's Bloch phase with k0's orbitals -- see comment above
        # params_list[0] assignment. "nn"/"jastrow" keep evolving as
        # shared params across all k-points/segments.
        params["det"] = params_list[twist_idx]["det"]

        is_warmup = seg_idx < warmup_segments

        # Train this twist, continuing the SAME walker chain (coords), the
        # SAME Adam optimizer state (opt_state, for the shared nn/jastrow
        # params -- see docstring), and advancing the RNG seed so
        # consecutive segments do not replay an identical Metropolis
        # stream from an identical starting point.
        params, hist, coords, opt_state = folx_vmc_train(
            log_psi=log_psi_list[twist_idx],
            params=params,  # Shared params
            ewald=ewald,
            coords0=coords,  # continuation, not the original coords0
            n_iter=n_iter_this,
            mcmc_steps=mcmc_steps,
            tstep=tstep,
            lr=lr,
            log_every=max(1, n_iter_this // 2),
            hf_energy=hf_energy,
            freeze=freeze,
            freeze_staged=freeze_staged if is_warmup else (),
            freeze_steps=min(freeze_steps, n_iter_this) if is_warmup else 0,
            grad_clip=grad_clip,
            grad_chunk_size=16,  # 修复：不能为0
            rng_seed=rng_seed + seed_counter,
            return_coords=True,
            opt_state=opt_state,  # None on segment 0, carried forward after
            return_opt_state=True,
        )
        seed_counter += 1

        # Append to combined history (注意：folx_vmc_train的key是accept不是acceptance)
        hist_combined["energy"].extend(hist["energy"])
        hist_combined["acceptance"].extend(hist["accept"])  # 修复：key名称
        hist_combined["twist_idx"].extend([twist_idx] * len(hist["energy"]))
    
    return params, hist_combined
