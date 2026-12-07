"""folx-unified JAX wavefunction for pyqmc (Stage 1).

Composes the existing single-walker Slater log|det| closure
(``wf.jax.slater.create_slater_logdet``) and Jastrow log-J closure
(``wf.jax.jastrowspin.create_jastrow_logj``) into ONE ``log_psi(params, xyz)``
scalar closure over a unified pytree ``{"det": ..., "jastrow": ...}``.

Kinetic energy is obtained by ``folx.forward_laplacian`` over the xyz argument
only (params closed over), replacing the hand-assembled clipped-inverse
Laplacian that produced numerical "poison points" on near-singular walkers.

THE ANSATZ CONTRACT (frozen for future ansaetze, e.g. PsiFormer at Stage 3):

    log_psi(params: PyTree, xyz: (nelec, 3)) -> scalar log|psi|

folx-kinetic, the loss, optax, Ewald, and MCMC all consume ONLY this closure
plus a ``params`` pytree. Swapping the ansatz (adding a "nn" key) touches
nothing downstream.

Gamma-point only, REAL orbitals. Requires an uncontracted + cartesian basis
(a constraint of the pyqmc JAX GTO evaluator for PBC systems).
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import folx

from pyqmc.wf.jax import gto as gto_mod
from pyqmc.wf.jax.backflow import _select_mo_for_request
from pyqmc.wf.jax.slater import create_slater_logdet
from pyqmc.wf.jax.jastrowspin import create_jastrow_logj

# Register the minimum-image rounding primitives with folx as zero-derivative
# elementwise ops. `jnp.round`/`floor` (used in every PBC minimum-image wrap:
# backflow._min_image_*, jastrowspin.minimum_image) are piecewise-constant, so
# their Jacobian and Laplacian are 0 a.e. -- registering them is exact. Without
# this, folx cannot find them in its registry, falls back to the full symbolic
# Hessian, and spams "round not in registry" warnings on every kinetic eval.
# (Measured value-preserving on 4-H: mean E_kin identical to 1e-7; the round
# fallback is not a runtime bottleneck, but this silences the warning storm and
# keeps folx in its intended forward mode.)
for _prim, _fn in ((jax.lax.round_p, jax.lax.round), (jax.lax.floor_p, jax.lax.floor)):
    try:
        if not folx.wrapped_functions.is_registered(_prim):
            folx.wrapped_functions.register_function(
                _prim, folx.wrapped_functions.wrap_forward_laplacian(_fn, in_axes=()))
    except Exception as exc:
        warnings.warn(
            "Could not register zero-derivative PBC rounding with folx; "
            "falling back to the correct but slower default differentiation "
            f"path ({type(exc).__name__}: {exc}).",
            RuntimeWarning,
            stacklevel=2,
        )


def build_log_psi(mol, mf, det_tol=1e-9, nimages=2, jastrow_kwargs=None,
                   complex_output=False):
    """Build the unified log_psi closure and its initial parameter pytree.

    Returns ``(log_psi, init_params)`` where
    ``log_psi(params, xyz) -> scalar`` and
    ``init_params = {"det": DeterminantParameters, "jastrow": CoefficientParameters}``.

    complex_output: when True, log_psi returns the HOLOMORPHIC COMPLEX log(psi)
        (logabs + i*theta) instead of the real log|psi|. Required for complex
        orbitals / k-points. The real analytic Jastrow adds only to the real
        part, so the phase is carried entirely by the Slater complex log. Kinetic
        (make_local_kinetic) takes jnp.real of the complex d'Alembertian; MCMC
        must sample from |psi|^2 = exp(2*Re(log_psi)) (use jnp.real downstream).
        At Gamma with real orbitals the imaginary part is 0 -> bit-identical to
        the real path (verified). Default False = unchanged real path.
    """
    if not getattr(mol, "cart", False):
        raise ValueError(
            "folx-unified wavefunction requires a cartesian basis "
            "(mol.cart=True).")
    jastrow_kwargs = jastrow_kwargs or {}

    logdet_fn, det_params = create_slater_logdet(
        mol, mf, det_tol=det_tol, nimages=nimages, complex_output=complex_output)
    logj_fn, jastrow_params, _basis = create_jastrow_logj(mol, **jastrow_kwargs)

    def log_psi(params, xyz):
        """log(psi)(xyz) for ONE walker. xyz: (nelec, 3) -> scalar.
        Real when complex_output=False; complex (logabs + i*theta) otherwise."""
        return logdet_fn(params["det"], xyz) + logj_fn(params["jastrow"], xyz)

    init_params = {"det": det_params, "jastrow": jastrow_params}
    return log_psi, init_params


def build_log_psi_slater_only(mol, mf, det_tol=1e-9, nimages=2,
                              complex_output=False, kpts=None):
    """Build a strict Slater-only same-frame reference wavefunction.

    Unlike :func:`build_log_psi`, this builder never constructs a Jastrow
    closure or parameters, so its returned pytree is exactly ``{"det": ...}``.
    The two-argument ``log_psi(params, xyz)`` contract is unchanged. ``kpts``
    enables the existing single-k Slater path and therefore forces the
    holomorphic complex log needed to retain the Bloch phase.

    For ECP/pseudopotential systems, callers computing an energy must still
    pass ``FolxECP(mol, log_psi.signed_batched)`` to the folx trainer; this
    builder only supplies the wavefunction-side signed ratio interface.
    """
    if not getattr(mol, "cart", False):
        raise ValueError(
            "folx-unified wavefunction requires a cartesian basis "
            "(mol.cart=True).")
    complex_output = complex_output or kpts is not None
    logdet_fn, det_params = create_slater_logdet(
        mol, mf, det_tol=det_tol, nimages=nimages, complex_output=complex_output,
        kpts=kpts)
    signed_logdet_fn, _ = create_slater_logdet(
        mol, mf, det_tol=det_tol, nimages=nimages, complex_output=True, kpts=kpts)

    def log_psi(params, xyz):
        return logdet_fn(params["det"], xyz)

    def log_psi_signed(params, xyz):
        complex_log = signed_logdet_fn(params["det"], xyz)
        return jnp.exp(1j * jnp.imag(complex_log)), jnp.real(complex_log)

    log_psi.signed = log_psi_signed
    log_psi.signed_batched = jax.jit(jax.vmap(log_psi_signed, in_axes=(None, 0)))
    log_psi.complex_output = complex_output
    log_psi.requires_ecp = bool(getattr(mol, "ecp", None)) or (
        getattr(mol, "pseudo", None) is not None)
    return log_psi, {"det": det_params}


def build_log_psi_slater_only_multi_k(mol, mf, kpts, nimages=2):
    """Build one strict Slater-only control shared by runtime-selected k-points.

    The returned closure has the explicit multi-k contract
    ``log_psi(params, xyz, k_idx) -> complex scalar`` and the determinant
    coefficients are closure constants indexed by ``k_idx``. The parameter
    pytree is ``{"det": {}}``: it has no Jastrow contribution and no trainable
    k-point-specific leaves. This mirrors the supported multi-k backflow
    interface while retaining only the Slater determinant and its complex phase.

    ECP/pseudopotential multi-k controls remain unsupported, matching
    ``build_log_psi_backflow_multi_k``; do not bypass that boundary.
    """
    if not getattr(mol, "cart", False):
        raise ValueError(
            "folx-unified wavefunction requires a cartesian basis "
            "(mol.cart=True).")
    has_ecp = bool(getattr(mol, "ecp", None)) or getattr(mol, "pseudo", None) is not None
    if has_ecp:
        raise NotImplementedError(
            "build_log_psi_slater_only_multi_k does not yet support ECP/"
            "pseudopotential systems. Use build_log_psi_slater_only with a "
            "single k-point and FolxECP until multi-k ECP support is added.")

    kpts = np.asarray(kpts)
    if kpts.ndim != 2 or kpts.shape[1] != 3 or kpts.shape[0] == 0:
        raise ValueError("kpts must have shape (n_kpts, 3) with n_kpts > 0.")
    nup, ndn = (int(count) for count in mol.nelec)
    gto_1e, _, _ = gto_mod.create_gto_evaluator_multi_k(mol, nimages=nimages)
    gto_ne = jax.vmap(gto_1e, in_axes=(0, None), out_axes=0)

    mo = np.asarray(mf.mo_coeff)
    mo_up, mo_down = zip(*(
        _select_mo_for_request(mf, mo, kpt, nup, ndn) for kpt in kpts))
    mo_up_all = jnp.stack(mo_up)
    mo_down_all = jnp.stack(mo_down)
    kvecs = jnp.asarray(kpts)

    def log_psi_signed(params, xyz, k_idx):
        del params
        aos = gto_ne(xyz, kvecs[k_idx])
        sign_up, logabs_up = jnp.linalg.slogdet(aos[:nup] @ mo_up_all[k_idx])
        sign_down, logabs_down = jnp.linalg.slogdet(aos[nup:] @ mo_down_all[k_idx])
        return sign_up * sign_down, logabs_up + logabs_down

    def log_psi(params, xyz, k_idx):
        sign, logabs = log_psi_signed(params, xyz, k_idx)
        return logabs + 1j * jnp.angle(sign)

    log_psi.signed = log_psi_signed
    log_psi.signed_batched = jax.jit(
        jax.vmap(log_psi_signed, in_axes=(None, 0, None)))
    log_psi.complex_output = True
    log_psi.requires_ecp = False
    log_psi.n_kpts = kpts.shape[0]
    log_psi.has_extra_arg = True
    return log_psi, {"det": {}}


def make_local_kinetic(log_psi, sparsity_threshold=0, has_extra_arg=False):
    """Local kinetic energy E_kin = -0.5 * (lap + |grad|^2) of log|psi|.

    Uses folx forward-Laplacian over the xyz argument (params closed over).
    Returns a jitted function batched over configurations:
        kinetic(params, xyz_batch) -> (nconf,)   xyz_batch: (nconf, nelec, 3)
    or, if ``has_extra_arg=True``:
        kinetic(params, xyz_batch, extra) -> (nconf,)

    folx differentiates slogdet directly via JVP rules rather than reusing a
    stored clipped inverse, which structurally avoids the 1/ratio blow-up that
    produced O(+-7) poison points in the hand-assembled Laplacian path.

    Args:
        has_extra_arg: when True, ``log_psi`` has signature
            ``log_psi(params, xyz, extra) -> scalar`` instead of
            ``log_psi(params, xyz) -> scalar``, and the returned function
            gains a third argument ``extra`` (e.g. a k_idx int32 scalar for
            multi-k-point training, see wf.jax.backflow.
            build_log_psi_backflow_multi_k). ``extra`` is passed through to
            folx's traced closure but is NEVER differentiated -- only
            ``xyz`` is the folx-traced argument, matching the single-arg
            case exactly. Default False preserves the original
            log_psi(params, xyz) contract and signature for ALL existing
            call sites (2026-08-08, K-point architecture refactor -- added
            to fix multi-k-point training divergence traced to per-k-point
            JIT recompilation forcing a broken shared-parameter architecture;
            see CODE_REVIEW_REPORT_20260807.md).
    """
    if has_extra_arg:
        def kinetic_1walker(params, xyz, extra):
            f = lambda r: log_psi(params, r, extra)
            out = folx.forward_laplacian(f, sparsity_threshold=sparsity_threshold)(xyz)
            lap = out.laplacian
            grad = out.jacobian.dense_array
            return jnp.real(-0.5 * (lap + jnp.sum(grad ** 2)))
        return jax.jit(jax.vmap(kinetic_1walker, in_axes=(None, 0, None)))

    def kinetic_1walker(params, xyz):
        f = lambda r: log_psi(params, r)               # (nelec, 3) -> scalar
        out = folx.forward_laplacian(f, sparsity_threshold=sparsity_threshold)(xyz)
        lap = out.laplacian                            # scalar: sum_i d2 log_psi
        grad = out.jacobian.dense_array                # gradient of log_psi
        # E_kin = -0.5 * Re(lap log_psi + (grad log_psi)^2). For a REAL log_psi
        # jnp.real is a no-op (bit-identical to the original). For a COMPLEX
        # log_psi = logabs + i*theta (k-points), this is exactly the complex
        # d'Alembertian -0.5*Re(∇²S + (∇S)²) = -0.5(∇²logabs + |∇logabs|²)
        # + 0.5|∇theta|² - i(...)-> real, capturing the phase-gradient KE.
        # (Verified against x64 finite-difference for both real & complex.)
        return jnp.real(-0.5 * (lap + jnp.sum(grad ** 2)))
    return jax.jit(jax.vmap(kinetic_1walker, in_axes=(None, 0)))


def make_loss(log_psi, local_kinetic, clip_width=5.0, has_extra_arg=False,
              return_local_kinetic=False):
    """Stop-gradient surrogate VMC loss + energy gradient.

    surrogate(theta) = 2 * mean( (E_clip - <E_clip>) * log|psi|_theta )
    whose gradient equals the standard VMC energy gradient, now over the FULL
    pytree (det + jastrow). ``E_clip`` is the local energy clipped to
    ``median +- clip_width * mean-abs-deviation`` (gradient only); the REPORTED
    ``e_mean`` uses the unclipped, unbiased local energy.

    Potential energy ``e_pot`` (nconf,) is precomputed in numpy (Ewald) and
    passed in as a constant; it never enters the autodiff graph.

    Returns ``grad_fn(params, xyz, e_pot) ->
    ((surrogate, (e_mean, e_err, e_mean_clip)), grads)`` where ``e_mean`` is the
    unbiased (unclipped) energy and ``e_mean_clip`` is the low-variance
    monitored energy. If ``has_extra_arg=True``, the returned
    ``grad_fn(params, xyz, e_pot, extra)`` gains a fourth argument -- see
    make_local_kinetic's ``has_extra_arg`` docstring. Gradients are taken
    ONLY w.r.t. ``params`` (argnums=0); ``extra`` (e.g. a k_idx int32 scalar)
    is a plain traced input, never differentiated -- this is the correct fix
    for "k_idx must be visible inside the jit but must not require
    allow_int=True or produce a float0 gradient that breaks optax.apply_updates"
    (verified 2026-08-08: putting k_idx INSIDE params and relying on
    allow_int=True fails downstream in optax's Adam moment update, which
    cannot handle a float0 leaf -- this argnums=0 approach avoids that
    entirely by keeping k_idx OUTSIDE the differentiated pytree).
    """
    logpsi_batched = jax.vmap(log_psi, in_axes=(None, 0) if not has_extra_arg else (None, 0, None))

    def loss(params, xyz, e_pot, *extra):
        e_kin = local_kinetic(params, xyz, *extra) if has_extra_arg else local_kinetic(params, xyz)
        e_loc = jax.lax.stop_gradient(e_kin + e_pot)           # (nconf,)
        # NON-FINITE GUARD (folx GPU divergence fix, Oracle-validated):
        # near a fermionic node d->0, log|psi| Laplacian ~ -1/d^2 and
        # |grad log|psi||^2 ~ +1/d^2 are equal-magnitude opposite-sign. In
        # float32 they either lose all bits (garbage large e_kin) or, for d
        # tiny, give inf - inf = NaN. At 1024 walkers some walker always lands
        # near a node, so a raw jnp.median/jnp.mean PROPAGATES that NaN across
        # the whole batch -> NaN grads -> NaN params -> MCMC acc=0 -> permanent
        # death spiral (observed on GPU, missed by the 16-walker CPU smoke).
        # Fix: compute ALL statistics over FINITE walkers only; the surrogate
        # weights non-finite walkers by 0 (their divergent E_L is spurious for
        # an approximate psi, measure-zero region -> low-bias, FermiNet-standard).
        finite = jnp.isfinite(e_loc)                           # (nconf,)
        n_fin = jnp.maximum(jnp.sum(finite), 1.0)
        mean_fin = jnp.sum(jnp.where(finite, e_loc, 0.0)) / n_fin
        e_filled = jnp.where(finite, e_loc, mean_fin)          # fixed-size, finite
        # Unclipped mean over finite walkers: unbiased physical energy.
        e_mean = mean_fin
        var = jnp.sum(jnp.where(finite, (e_loc - e_mean) ** 2, 0.0)) / n_fin
        e_err = jnp.sqrt(var) / jnp.sqrt(n_fin)
        # Median-MAD clip on the FILLED array (JIT-safe fixed size); non-finite
        # entries sit at the mean so they never define the clip bounds.
        center = jnp.median(e_filled)
        mad = jnp.sum(jnp.where(finite, jnp.abs(e_loc - center), 0.0)) / n_fin
        e_clip = jnp.clip(e_filled, center - clip_width * mad,
                          center + clip_width * mad)
        e_mean_clip = jnp.sum(jnp.where(finite, e_clip, 0.0)) / n_fin
        lp = logpsi_batched(params, xyz, *extra)               # (nconf,) real or complex
        # Surrogate: only finite walkers contribute gradient (poison -> 0 weight).
        # jnp.real: for complex log_psi (k-points) the VMC score function uses
        # Re(d/dtheta log psi); e_clip is real so the surrogate's real part gives
        # the correct real energy gradient. No-op (bit-identical) for real log_psi.
        surrogate = 2.0 * jnp.real(jnp.sum(
            jnp.where(finite, (e_clip - e_mean_clip) * lp, 0.0))) / n_fin
        frac_finite = n_fin / e_loc.shape[0]                   # health metric
        stats = (e_mean, e_err, e_mean_clip, frac_finite)
        if return_local_kinetic:
            stats = stats + (jax.lax.stop_gradient(e_kin),)
        return surrogate, stats

    # argnums=0: gradient ONLY w.r.t. params. When has_extra_arg=True, `extra`
    # (e.g. a k_idx int32 scalar) is a normal *args entry to `loss` -- it is a
    # traced input like `xyz`/`e_pot` but is NEVER an argnums target, so it
    # never needs allow_int=True and never produces a broken float0 gradient
    # leaf (see has_extra_arg docstring above for why that path was rejected).
    return jax.jit(jax.value_and_grad(loss, argnums=0, has_aux=True))
