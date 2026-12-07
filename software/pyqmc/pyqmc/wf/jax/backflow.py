"""Stage-3 many-body backflow orbitals for the folx-unified pyqmc wavefunction.

Every orbital matrix entry Phi_{i,alpha} depends on ALL electrons via a
permutation-equivariant two-stream (FermiNet-style) embedding h_i^MB, read out
PER-ORBITAL (a vector W_alpha . h_i, NOT a per-electron scalar). Per-orbital
readout does NOT factor out of the determinant, so it genuinely changes the
NODES (unlike a Jastrow / the old one-body f_NN).

    Phi^sigma_{i,alpha} = phi^HF_alpha(r_i) + (W^sigma_alpha . h_i^MB)
    log_psi = slogdet(Phi_up) + slogdet(Phi_dn) + logj(jastrow)

Keeps the frozen ansatz contract  log_psi(params, xyz) -> scalar  so folx
kinetic / loss / MCMC / Ewald are untouched. pytree gains an "nn" key.
Gamma-point, real orbitals, single determinant (prototype). Zero-init readout
=> Phi = HF at start, recovering the Stage-1 baseline before optimizing down.
"""
import numpy as np
import jax
import jax.numpy as jnp

from pyqmc.wf.jax import gto as gto_mod
from pyqmc.wf.jax.jastrowspin import create_jastrow_logj
from pyqmc.wf.jax import cusp_orbital as cusp_mod
from pyqmc.wf.periodic_features import (
    periodic_features, reciprocal_lattice_shells,
)
from pyscf.pbc.scf.khf import KSCF

SQRT2 = np.sqrt(2.0)


def _select_mo_for_request(mf, mo, kpts, nup, ndn):
    """Select (mo_up0, mo_dn0) -- (nbasis, norb) each -- for the SPECIFIC
    k-point requested (or Gamma/molecular RHF/UHF), correctly distinguishing
    a k-point mean field (list/array indexed by k-point, e.g. KRHF/KUHF from
    pyscf.pbc.scf.khf.KSCF) from a spin-polarized mean field (array indexed
    by spin, e.g. UHF/ROHF).

    Bug this fixes: ``np.asarray(mf.mo_coeff)`` for a KRHF mean field with
    n_kpts=2 has shape (2, nao, nmo) -- IDENTICAL ndim/shape pattern to a
    genuine UHF (spin, nbasis, norb) array. Dispatching on ``mo.ndim == 3``
    alone silently treats "k-point 0's orbitals" as spin-up and "k-point 1's
    orbitals" as spin-down, mixing two different Bloch phases into one Slater
    determinant. This function disambiguates via ``isinstance(mf, KSCF)``
    (verified: KRHF/KUHF are pyscf.pbc.scf.khf.KSCF instances, RHF/UHF are
    not) and matches ``kpts`` against ``mf.kpts`` to pick the right index.

    Args:
        mf: PySCF (K)RHF/(K)UHF mean-field object.
        mo: np.asarray(mf.mo_coeff) -- already computed by the caller.
        kpts: the k-point requested for THIS wavefunction build (None = Gamma).
        nup, ndn: number of occupied up/down orbitals.

    Returns:
        (mo_up0, mo_dn0): jnp arrays (nbasis, nup) / (nbasis, ndn).
    """
    is_kscf = isinstance(mf, KSCF)
    if is_kscf:
        mf_kpts = np.asarray(mf.kpts)
        k_target = np.zeros(3) if kpts is None else np.asarray(kpts)
        dists = np.linalg.norm(mf_kpts - k_target[None, :], axis=1)
        k_idx = int(np.argmin(dists))
        if dists[k_idx] > 1e-6:
            raise ValueError(
                f"Requested kpts={k_target} not found among mf.kpts={mf_kpts} "
                f"(closest match off by {dists[k_idx]:.2e}); "
                "build_log_psi_backflow's kpts= must match one of the "
                "k-points the KRHF/KUHF mean field was built with.")
        if mo.ndim == 4:   # KUHF: (spin=2, n_kpts, nao, nmo)
            mo_up0 = jnp.asarray(mo[0, k_idx, :, :nup])
            mo_dn0 = jnp.asarray(mo[1, k_idx, :, :ndn])
        else:              # KRHF: (n_kpts, nao, nmo)
            mo_up0 = jnp.asarray(mo[k_idx, :, :nup])
            mo_dn0 = jnp.asarray(mo[k_idx, :, :ndn])
    else:
        if mo.ndim == 3:   # UHF: (spin=2, nbasis, norb)
            mo_up0 = jnp.asarray(mo[0, :, :nup])
            mo_dn0 = jnp.asarray(mo[1, :, :ndn])
        else:              # RHF: (nbasis, norb)
            mo_up0 = jnp.asarray(mo[:, :nup])
            mo_dn0 = jnp.asarray(mo[:, :ndn])
    return mo_up0, mo_dn0


def _min_image_pairwise(xyz, lattice, inv_lat_T):
    """Minimum-image e-e displacement (N,N,3) and distance (N,N,1), PBC-safe.
    Distance is regularized sqrt(sum+1e-10) so folx forward-Laplacian stays
    finite on the coincident diagonal (r_ii = 0)."""
    d = xyz[:, None, :] - xyz[None, :, :]          # (N,N,3)
    f = jnp.einsum("mn,ijn->ijm", inv_lat_T, d)    # frac coords
    f = f - jnp.round(f)                            # wrap to [-0.5, 0.5]
    d_min = jnp.einsum("nm,ijm->ijn", lattice.T, f)
    dist = jnp.sqrt(jnp.sum(d_min ** 2, axis=-1, keepdims=True) + 1e-10)
    return d_min, dist


def _min_image_en_dist(xyz, atoms, lattice, inv_lat_T):
    """Minimum-image electron-nucleus distance (N, natom), PBC-safe.

    Used by the cusp-preserving backflow gate Omega(r_i). Same min-image
    convention as _min_image_pairwise; distance regularized sqrt(sum+1e-10) so
    the folx forward-Laplacian stays finite when an electron sits on a nucleus
    (r_iI = 0 -> the gate 1-exp(-sigma*r^2) still vanishes smoothly there)."""
    d = xyz[:, None, :] - atoms[None, :, :]          # (N,natom,3)
    f = jnp.einsum("mn,ijn->ijm", inv_lat_T, d)      # frac coords
    f = f - jnp.round(f)                              # wrap to [-0.5, 0.5]
    d_min = jnp.einsum("nm,ijm->ijn", lattice.T, f)
    dist = jnp.sqrt(jnp.sum(d_min ** 2, axis=-1) + 1e-10)  # (N,natom)
    return dist


def _apply_bloch_phase(backflow_values, xyz, kvec):
    """Attach the single-particle twist phase to a periodic backflow readout."""
    return jnp.exp(1j * (xyz @ kvec))[:, None] * backflow_values


def _dense(x, w, b):
    return x @ w + b


def _init_nn_params(rng, feat_dim, two_in, nup, ndn, d_one, d_two, n_layers,
                    init_scale=0.1, atom_charges=None, env_scale=1.0,
                    readout_scale=0.0):
    """Initialize two-stream MB embedding + per-orbital readout + cusp gate.

    Streams: one-electron (d_one) and two-electron (d_two). Readout weights
    W_up (nup, d_one) / W_dn (ndn, d_one) are ZERO so Phi=HF at start.
    ``init_scale`` (Oracle: 0.1) shrinks the INTERNAL NN weights so h_i^MB is
    small early, reducing poison-point amplitude when the readout starts moving.

    ``sigma`` (natom,) parametrizes the cusp-preserving gate
    Omega(r_i) = prod_I [1 - exp(-softplus(sigma_I) * r_iI^2)] that multiplies
    the backflow correction. The gate -> 0 (value AND slope) at each nucleus, so
    backflow cannot inject a spurious nuclear slope -> the HF+Jastrow Kato cusp
    is preserved. softplus(sigma_I) ~ (env_scale * Z_I)^2 sets the gate width to
    the core scale ~1/Z (carbon Z=6 -> gate closed within ~0.17 bohr). Stored in
    softplus-inverse space so the trained value stays positive.
    """
    p = {}
    # input up-projections
    k = rng
    def nrm(key, shape, scale):
        return jax.random.normal(key, shape) * scale * init_scale

    k, k1, k2 = jax.random.split(k, 3)
    p["emb_one_w"] = nrm(k1, (feat_dim, d_one), 1.0 / np.sqrt(feat_dim))
    p["emb_one_b"] = jnp.zeros((d_one,))
    p["emb_two_w"] = nrm(k2, (two_in, d_two), 1.0 / np.sqrt(two_in))
    p["emb_two_b"] = jnp.zeros((d_two,))
    # interaction layers
    f_in = 3 * d_one + 2 * d_two  # h_i | mean_up h | mean_dn h | mean_up h2 | mean_dn h2
    for L in range(n_layers):
        k, ka, kb = jax.random.split(k, 3)
        p[f"one_w_{L}"] = nrm(ka, (f_in, d_one), 1.0 / np.sqrt(f_in))
        p[f"one_b_{L}"] = jnp.zeros((d_one,))
        p[f"two_w_{L}"] = nrm(kb, (d_two, d_two), 1.0 / np.sqrt(d_two))
        p[f"two_b_{L}"] = jnp.zeros((d_two,))
    # per-orbital readout. readout_scale=0.0 (default) => zero init => Phi=HF at
    # start (recovers Stage-1 baseline). BUT a zero-weight dense layer gives KFAC
    # a degenerate Kronecker G-factor -> NaN under structured registration. Pass
    # a small readout_scale (e.g. 1e-3) to keep Phi~=HF while making the layer's
    # curvature non-degenerate for KFAC structured mode.
    if readout_scale > 0.0:
        k, kru, krd = jax.random.split(k, 3)
        p["read_up"] = nrm(kru, (nup, d_one), readout_scale / max(init_scale, 1e-12))
        p["read_dn"] = nrm(krd, (ndn, d_one), readout_scale / max(init_scale, 1e-12))
    else:
        p["read_up"] = jnp.zeros((nup, d_one))
        p["read_dn"] = jnp.zeros((ndn, d_one))
    # cusp-preserving gate width, one per atom. Target softplus(sigma)=(scale*Z)^2
    # (gate closes at the ~1/Z core scale). Store softplus-inverse so trained
    # sigma stays positive: softplus_inv(y) = log(exp(y)-1).
    if atom_charges is not None and env_scale is not None:
        Z = np.asarray(atom_charges, dtype=np.float64)
        target = (env_scale * Z) ** 2                       # (natom,)
        sigma0 = np.log(np.expm1(np.clip(target, 1e-6, None)))
        p["sigma"] = jnp.asarray(sigma0, dtype=jnp.float32)  # (natom,)
    return p


def _embed(nn, feats_one, d_two_feats, nup, n_layers):
    """Two-stream permutation-equivariant embedding -> h_i^MB (N, d_one).
    Spin-split mean pooling injects global (all-electron) information."""
    h1 = jnp.tanh(_dense(feats_one, nn["emb_one_w"], nn["emb_one_b"]))   # (N,d_one)
    h2 = jnp.tanh(_dense(d_two_feats, nn["emb_two_w"], nn["emb_two_b"]))  # (N,N,d_two)
    N = h1.shape[0]
    d_one, d_two = h1.shape[1], h2.shape[2]
    # nup / (N-nup) are static Python ints -> these guards resolve at trace time
    # (no graph branch). Prevents jnp.mean of an empty spin block -> NaN for
    # fully spin-polarized systems (nup=0 or ndn=0), e.g. polarized moire.
    for L in range(n_layers):
        mu1_up = jnp.mean(h1[:nup], axis=0) if nup > 0 else jnp.zeros(d_one)      # (d_one,)
        mu1_dn = jnp.mean(h1[nup:], axis=0) if nup < N else jnp.zeros(d_one)
        mu2_up = (jnp.mean(h2[:, :nup], axis=1) if nup > 0                         # (N,d_two)
                  else jnp.zeros((N, d_two)))
        mu2_dn = (jnp.mean(h2[:, nup:], axis=1) if nup < N
                  else jnp.zeros((N, d_two)))
        F = jnp.concatenate([
            h1,
            jnp.broadcast_to(mu1_up, (N, mu1_up.shape[0])),
            jnp.broadcast_to(mu1_dn, (N, mu1_dn.shape[0])),
            mu2_up, mu2_dn], axis=-1)
        h1 = (h1 + jnp.tanh(_dense(F, nn[f"one_w_{L}"], nn[f"one_b_{L}"]))) / SQRT2
        h2 = (h2 + jnp.tanh(_dense(h2, nn[f"two_w_{L}"], nn[f"two_b_{L}"]))) / SQRT2
    return h1


def build_log_psi_backflow(mol, mf, n_shells=2, d_one=128, d_two=16,
                           n_layers=2, jastrow_kwargs=None, rng_seed=0,
                           init_scale=0.1, env_scale=1.0, readout_scale=0.0,
                           use_cusp=False, r_cusp_scale=1.0, kpts=None,
                           complex_output=False):
    """Build (log_psi, init_params) for the many-body backflow ansatz.

    init_params = {"det": {mo_up, mo_dn}, "jastrow": ..., "nn": {..., sigma}}
    All three groups are jointly trainable; freeze=("jastrow",) etc. selects.
    ``init_scale`` shrinks internal NN weights (Oracle: 0.1) for stable KFAC start.
    ``env_scale`` sets the cusp-gate width: softplus(sigma_I)=(env_scale*Z_I)^2,
    so the backflow is switched off within ~1/(env_scale*Z) bohr of each nucleus,
    preserving the HF+Jastrow Kato cusp (see _init_nn_params / log_psi). Solution B.
    ``env_scale=None`` DISABLES the gate (Omega=1, no sigma param) for the ccECP
    path (Solution A), where the smooth pseudopotential removes the bare cusp.

    ``use_cusp=True`` (Solution C, PauliNet-style) moves the -Z nuclear cusp from
    the Jastrow INTO the orbitals via a CASINO/Ma-2005 STO replacement inside
    r_c=min(r_cusp_scale/Z, 0.5). The 5th DOF phi_tilde(0) is a trainable
    per-(atom,MO) shift added to the "det" pytree. REQUIRES ion_cusp OFF (else
    double-counts -Z -> total -2Z, energy blows up) and pairs with the gate ON so
    the backflow stays cuspless at nuclei. mo_coeff stays FROZEN; the cusp
    constants are computed once here from the frozen orbitals.
    
    ``kpts`` specifies the k-point for Bloch phase in periodic systems (None for
    Γ-point). When provided, GTO evaluator will include exp(ik·r) phase factor,
    and ``complex_output`` is force-enabled (see below) since a non-Gamma phase
    makes log_psi genuinely complex.

    ``complex_output``: when True (or forced True by ``kpts is not None``),
    ``log_psi`` returns the HOLOMORPHIC COMPLEX log(psi) = log|psi| + i*theta
    instead of only the real log|psi|. This is REQUIRED for correct kinetic
    energy under a k-point Bloch phase: ``slogdet`` on the complex orbital
    matrices returns a genuinely complex sign exp(i*theta) whose SPATIAL
    VARIATION carries a real physical contribution to the kinetic energy
    (the "phase-gradient" term +0.5*|grad(theta)|^2 in the complex kinetic
    -0.5*Re(lap(logpsi) + (grad logpsi)^2)). Dropping theta (as the old
    real-only log_psi did) silently discards this term -- verified by direct
    finite-difference comparison to be a systematic ~50 Ha-scale kinetic-energy
    error on a Diamond 2x1x1 k-point backflow walker (2026-08 code review).
    At Gamma with real orbitals theta=0 identically, so complex_output=True is
    bit-identical to the real path there (mirrors the convention already used
    by ``pyqmc.wf.jax.slater.create_slater_logdet``).
    """
    if not getattr(mol, "cart", False):
        raise ValueError("backflow requires mol.cart=True")
    jastrow_kwargs = jastrow_kwargs or {}
    if use_cusp and jastrow_kwargs.get("ion_cusp") is not None:
        raise ValueError(
            "use_cusp=True moves the -Z cusp into the orbitals; Jastrow "
            "ion_cusp MUST be None to avoid double-counting (-2Z).")
    # k != 0 forces a complex log_psi (matches wf.jax.slater.create_slater_logdet
    # convention): a nonzero Bloch phase makes slogdet's sign a nontrivial
    # complex unit, and its spatial gradient carries real kinetic energy that a
    # real-only log|psi| silently drops (see docstring above).
    if kpts is not None:
        complex_output = True
    # Pseudopotential / ECP systems have no bare nuclear cusp: the gate exists
    # ONLY to protect the all-electron Kato cusp (see use_gate below), so
    # forcing a cusp treatment there is a modeling error, not a valid choice.
    has_ecp = bool(getattr(mol, "ecp", None)) or getattr(mol, "pseudo", None) is not None
    if use_cusp and has_ecp:
        raise ValueError(
            "use_cusp=True adds an all-electron -Z orbital cusp, but this "
            "mol has an ECP/pseudopotential (mol.ecp or mol.pseudo set). "
            "Pseudopotentials remove the bare nuclear singularity, so this "
            "cusp correction is physically wrong for this system. Pass "
            "use_cusp=False (and use jastrow_kwargs={'ion_cusp': [...]}=None "
            "for ccECP, since ccECP itself supplies the short-range repulsion).")
    use_gate = env_scale is not None
    if use_gate and has_ecp:
        import warnings
        warnings.warn(
            "env_scale is set (cusp-preserving gate enabled) on a mol with an "
            "ECP/pseudopotential. This gate exists to protect the ALL-ELECTRON "
            "Kato cusp; a pseudopotential has no bare nuclear singularity to "
            "protect, so the gate only removes backflow variational freedom "
            "near each nucleus for no physical benefit. Pass env_scale=None "
            "for ccECP/pseudopotential systems.", stacklevel=2)
    nup, ndn = int(mol.nelec[0]), int(mol.nelec[1])

    gto_1e, _, _ = gto_mod.create_gto_evaluator(mol, nimages=2, kpts=kpts)
    gto_ne = jax.vmap(gto_1e, in_axes=0, out_axes=0)   # (N,3)->(N,nbasis)

    mo = np.asarray(mf.mo_coeff)
    # Dispatch on (K)SCF vs spin-polarized, NOT on ndim alone: a KRHF mean
    # field with n_kpts=2 has mo.ndim==3 with the SAME shape pattern as a
    # genuine UHF (spin, nbasis, norb) array -- see _select_mo_for_request
    # docstring for the bug this replaces.
    mo_up0, mo_dn0 = _select_mo_for_request(mf, mo, kpts, nup, ndn)

    # CASINO cusp constants (CPU/numpy, once) from FROZEN occupied orbitals.
    # Only reachable when use_cusp=True, which the has_ecp guard above already
    # restricts to all-electron (no ECP/pseudo) mean fields -- so mo.ndim==3
    # here can only mean UHF (KSCF with ECP/pseudo is rejected above; KSCF
    # without ECP/pseudo -- a true all-electron KRHF/KUHF -- is not yet
    # supported by the cusp path and is rejected explicitly for clarity).
    cusp_up = cusp_dn = None
    if use_cusp:
        if isinstance(mf, KSCF):
            raise NotImplementedError(
                "use_cusp=True with a k-point mean field (KRHF/KUHF) is not "
                "implemented: compute_cusp_constants assumes a single set of "
                "real-space MO coefficients, not one set per k-point.")
        mo_for_cusp_up = mo[0] if mo.ndim == 3 else mo  # UHF: spin-up, RHF: all
        mo_for_cusp_dn = mo[1] if mo.ndim == 3 else mo  # UHF: spin-dn, RHF: all

        cusp_up = {k: jnp.asarray(v) for k, v in
                   cusp_mod.compute_cusp_constants(
                       mol, mo_for_cusp_up[:, :nup], gto_ne, r_cusp_scale).items()}
        cusp_dn = {k: jnp.asarray(v) for k, v in
                   cusp_mod.compute_cusp_constants(
                       mol, mo_for_cusp_dn[:, :ndn], gto_ne, r_cusp_scale).items()}

    logj_fn, jastrow_params, _basis = create_jastrow_logj(mol, **jastrow_kwargs)

    lattice = jnp.asarray(mol.lattice_vectors())
    inv_lat_T = jnp.linalg.inv(lattice.T)
    # nuclei (cusp gate): coords (natom,3) + charges (natom,), traced as constants
    atoms = jnp.asarray(mol.atom_coords())                    # (natom,3)
    atom_charges = np.asarray(mol.atom_charges())             # (natom,)
    G_vecs = reciprocal_lattice_shells(lattice, n_shells, ndim=3)
    feat_dim = 2 * G_vecs.shape[0] + 1   # sin/cos(G.r) + periodic norm
    two_in = 4                            # [d_min(3), dist(1)]

    nn0 = _init_nn_params(jax.random.PRNGKey(rng_seed), feat_dim, two_in,
                          nup, ndn, d_one, d_two, n_layers, init_scale=init_scale,
                          atom_charges=atom_charges, env_scale=env_scale,
                          readout_scale=readout_scale)

    # r-independent lattice constants: precompute ONCE so periodic_features does
    # not recompute inv(lattice.T) for every electron inside vmap+folx autodiff.
    _lattice_metric = (2.0 * jnp.pi) ** 2 * (lattice @ lattice.T)   # (3,3)

    def _one_feats(xyz):
        return jax.vmap(lambda r: periodic_features(
            r, lattice, n_shells, G_vecs,
            inv_lattice_T=inv_lat_T, lattice_metric=_lattice_metric))(xyz)

    def _core(params, xyz):
        """Shared body -> (sign, log|psi|). log_psi returns log|psi| only; the
        ECP nonlocal ratio (Solution A) needs the sign, so it's computed here."""
        det, nn = params["det"], params["nn"]
        # many-body embedding (global info via pooling)
        f_one = _one_feats(xyz)                             # (N,feat_dim)
        d_min, dist = _min_image_pairwise(xyz, lattice, inv_lat_T)
        f_two = jnp.concatenate([d_min, dist], axis=-1)     # (N,N,4)
        h = _embed(nn, f_one, f_two, nup, n_layers)         # (N,d_one)
        # HF orbital matrices + (optionally gated) per-orbital backflow correction
        aos = gto_ne(xyz)                                   # (N,nbasis)
        mos_up = aos[:nup] @ det["mo_up"]                   # (nup,nup)
        mos_dn = aos[nup:] @ det["mo_dn"]                   # (ndn,ndn)
        if use_cusp:
            # CASINO STO cusp correction on the frozen HF orbitals (Solution C):
            # replace the 1s-GTO part of each MO by an STO with exact -Z slope
            # inside r_c. Trainable 5th DOF det["cusp_shift_*"]. Since the -Z is
            # now in the orbitals, ion_cusp is OFF; the gate keeps bf cuspless.
            r_en_c = _min_image_en_dist(xyz, atoms, lattice, inv_lat_T)  # (N,natom)
            mos_up = mos_up + cusp_mod.eval_cusp_correction(
                aos[:nup], r_en_c[:nup], cusp_up, det["cusp_shift_up"])
            mos_dn = mos_dn + cusp_mod.eval_cusp_correction(
                aos[nup:], r_en_c[nup:], cusp_dn, det["cusp_shift_dn"])
        bf_up = h[:nup] @ nn["read_up"].T                   # (nup,nup)
        bf_dn = h[nup:] @ nn["read_dn"].T                   # (ndn,ndn)
        if use_gate:
            # cusp-preserving gate: Omega_i = prod_I [1-exp(-softplus(sigma_I)*r_iI^2)]
            # -> 0 (value AND slope) as any r_iI -> 0, so the backflow correction and
            # its nuclear slope vanish at every nucleus. Phi = phi^HF there, leaving
            # the HF+Jastrow(ion_cusp=Z) Kato cusp intact; Omega -> 1 in the valence
            # region so backflow works the node structure freely. (Solution B)
            # Disabled (env_scale=None) for the ccECP path (Solution A): the smooth
            # pseudopotential has no bare nuclear cusp, so no gate is needed.
            r_en = _min_image_en_dist(xyz, atoms, lattice, inv_lat_T)   # (N,natom)
            sig = jax.nn.softplus(nn["sigma"])                          # (natom,)
            omega = jnp.prod(1.0 - jnp.exp(-sig[None, :] * r_en ** 2), axis=1)  # (N,)
            bf_up = omega[:nup, None] * bf_up
            bf_dn = omega[nup:, None] * bf_dn
        phi_up = mos_up + bf_up
        phi_dn = mos_dn + bf_dn
        s_up, la_up = jnp.linalg.slogdet(phi_up)
        s_dn, la_dn = jnp.linalg.slogdet(phi_dn)
        return s_up * s_dn, la_up + la_dn + logj_fn(params["jastrow"], xyz)

    if complex_output:
        def log_psi(params, xyz):
            """Holomorphic complex log(psi) = log|psi| + i*theta for ONE
            walker. Required whenever the Slater sign carries a nontrivial
            phase (kpts != Gamma): folx's forward-Laplacian of this complex
            scalar captures the phase-gradient kinetic-energy contribution
            that a real-only log|psi| silently drops (see docstring).

            2026-08-08 fix (Oracle-flagged precision bug): do NOT force
            .astype(jnp.complex64) here. logabs/theta already carry whatever
            precision the caller's inputs are in (float32 in production,
            float64 under jax_enable_x64 for validation cross-checks -- see
            nnqmc-dev skill Section B). A hardcoded complex64 cast silently
            downcasts the x64 validation path too, defeating its purpose
            (folx's forward-Laplacian would then compute the k-point second
            derivative in single precision even when x64 was explicitly
            requested for a finite-difference cross-check). The real-only
            branch below never had this cast; letting natural dtype
            promotion happen here matches that behavior and is bit-identical
            to the old code ONLY in the float32-everywhere default case.
            """
            sign, logabs = _core(params, xyz)
            theta = jnp.angle(sign)
            return logabs + 1j * theta
    else:
        def log_psi(params, xyz):
            return _core(params, xyz)[1]

    def log_psi_signed(params, xyz):
        """(sign, log|psi|) for one walker. Used by the ECP nonlocal ratio."""
        return _core(params, xyz)

    log_psi.signed = log_psi_signed   # attach without changing the (log_psi) API
    # batched (M,N,3)->((M,),(M,)) signed evaluator for the ECP adapter (Solution A)
    log_psi.signed_batched = jax.jit(jax.vmap(log_psi_signed, in_axes=(None, 0)))
    log_psi.complex_output = complex_output  # let callers (MCMC, kinetic) branch
    # Attached so folx_vmc_train can assert ecp= was supplied for ECP/pseudo
    # systems (2026-08 code review: several Jobs silently trained ccECP/GTH
    # cells with the Ewald-only Hamiltonian -- valence Coulomb with NO l-projected
    # core-removal correction -- because ecp= was never passed. mol itself is not
    # available inside folx_vmc_train, so the flag travels with log_psi instead).
    log_psi.requires_ecp = has_ecp

    det_params = {"mo_up": mo_up0, "mo_dn": mo_dn0}
    if use_cusp:
        # trainable 5th DOF phi_tilde(0), zero-init => HF value + exact -Z slope.
        det_params["cusp_shift_up"] = cusp_mod.init_cusp_shift(mol.natm, nup)
        det_params["cusp_shift_dn"] = cusp_mod.init_cusp_shift(mol.natm, ndn)
    init_params = {
        "det": det_params,
        "jastrow": jastrow_params,
        "nn": nn0,
    }
    return log_psi, init_params


def build_log_psi_backflow_multi_k(mol, mf, kpts, n_shells=2, d_one=128,
                                   d_two=16, n_layers=2, jastrow_kwargs=None,
                                   rng_seed=0, init_scale=0.1, env_scale=1.0,
                                   readout_scale=0.0):
    """Build ONE (log_psi, init_params) shared across ALL k-points, with the
    active k-point selected at RUNTIME via an EXPLICIT ``k_idx`` argument to
    ``log_psi(params, xyz, k_idx)`` -- not one log_psi PER k-point built at
    construction time, and NOT stored inside ``params`` either (see "Why
    k_idx is not in params" below).

    Added 2026-08-08 for the K-point training architecture refactor (see
    CODE_REVIEW_REPORT_20260807.md "架构重构" sections). Root problem this
    fixes: ``build_log_psi_backflow(mol, mf, kpts=k, ...)`` called once per
    k-point bakes ``k`` into the returned closure via
    ``create_gto_evaluator(kpts=k)``'s ``functools.partial``. N k-points ->
    N different Python function objects -> N separate JIT compilations in
    make_local_kinetic/make_loss every time training switches k-points
    (~10-14s per switch). Independently, Oracle diagnostic experiments A/B/C
    (2026-08-08) confirmed that even after fixing every training-loop bug
    found in the OLD per-k-log_psi architecture (det swap, walker/opt_state
    continuity, freeze-staged interaction), round-robin training with
    n_kpts>=4 still diverges -- including a null-control experiment with 4
    NEAR-IDENTICAL k-points that should behave as one task but still showed
    ~1.6 Ha spread. This function removes the per-k-log_psi architecture
    entirely: there is exactly ONE log_psi/params pytree for all k-points,
    so there is no "switching k-points" operation for the optimizer to be
    confused by -- k_idx changes but nn/jastrow (the trainable content) are
    the SAME objects throughout training, exactly matching DeepErwin's
    verified approach (periodic/geometry data flows as a runtime array, not
    a closure value -- confirmed 2026-08-08 by reading mdsunivie/deeperwin's
    optimize_shared_wavefunction()).

    Design (mirrors build_log_psi_backflow's _core body, minimal diff):
      - GTO evaluator: gto_mod.create_gto_evaluator_multi_k(mol) -- ONE
        evaluator, kpt passed at call time (see that function's docstring).
      - det (MO coefficients): STACKED across k-points into (n_kpts, nbasis,
        nup)/(n_kpts, nbasis, ndn) arrays as CLOSURE CONSTANTS (not part of
        ``params`` at all -- there is no trainable "det" content for this
        ansatz; MO coefficients are always frozen). Indexed by k_idx.
      - nn/jastrow: built ONCE (rng_seed=0 for both, as before), shared and
        jointly trained across all k-points -- unchanged from the old
        architecture's intent, just no longer duplicated/discarded per k.
      - k_idx: an EXPLICIT third argument to log_psi/_core, NOT a key inside
        ``params``. Why not in params: make_loss's ``jax.value_and_grad``
        differentiates the ENTIRE first argument's pytree; an int32 leaf
        inside that pytree either TypeErrors (grad requires inexact dtype)
        or, with allow_int=True, produces a ``float0`` gradient leaf that
        optax's Adam moment update cannot consume (verified 2026-08-08,
        both failure modes reproduced). Passing k_idx as log_psi's third
        positional argument keeps it OUTSIDE the differentiated pytree
        while still being a normal traced JAX value -- changing its VALUE
        never changes log_psi's Python identity or JAX's traced shapes, so
        it never triggers recompilation (verified 2026-08-08, see
        CODE_REVIEW_REPORT_20260807.md). Callers MUST use
        wf.jax.unified.make_local_kinetic(log_psi, has_extra_arg=True) and
        make_loss(..., has_extra_arg=True) (added 2026-08-08) to thread
        k_idx through correctly.

    Not (yet) supported here, matching the single-k function's own
    limitations: use_cusp (all-electron orbital cusp -- not implemented for
    k-point mean fields even in the single-k function, see its
    NotImplementedError), ECP/pseudopotential systems (has_ecp guard is
    intentionally omitted here since K-point + ECP is untested; add it if/
    when that combination is needed -- do not silently allow it meanwhile).

    Args:
        mol: PySCF Cell (periodic, uncontracted + cartesian).
        mf: (K)RHF/(K)UHF mean field with mf.kpts covering (at least) every
            vector in ``kpts`` (see wf.jax.backflow._select_mo_for_request).
        kpts: (n_kpts, 3) array of k-points to support. Order defines the
            k_idx convention used by callers (index 0 = kpts[0], etc).
        Other args: same meaning as build_log_psi_backflow. env_scale
            default 1.0 mirrors that function; pass None for ECP-like
            systems once ECP support is added.

    Returns:
        (log_psi, init_params): log_psi(params, xyz, k_idx) -> complex
        scalar (THREE-argument signature -- ALWAYS complex_output=True
        here, since a multi-k-point wavefunction has no Gamma-point special
        case to optimize for). init_params = {"det": {}, "jastrow": ...,
        "nn": {...}}. "det" is an EMPTY dict (no trainable content) kept
        only so freeze= callers that reference "det" do not KeyError; the
        actual MO coefficients live in log_psi's closure, not in params.
    """
    jastrow_kwargs = jastrow_kwargs or {}
    has_ecp = bool(getattr(mol, "ecp", None)) or getattr(mol, "pseudo", None) is not None
    if has_ecp:
        raise NotImplementedError(
            "build_log_psi_backflow_multi_k does not yet support ECP/"
            "pseudopotential systems (untested combination). Use "
            "build_log_psi_backflow per-k-point for ECP+k-point systems "
            "until this is added.")
    use_gate = env_scale is not None

    kpts = np.asarray(kpts)
    n_kpts = kpts.shape[0]
    nup, ndn = int(mol.nelec[0]), int(mol.nelec[1])

    gto_1e, _, _ = gto_mod.create_gto_evaluator_multi_k(mol, nimages=2)
    gto_ne = jax.vmap(gto_1e, in_axes=(0, None), out_axes=0)  # (N,3),kpt -> (N,nbasis)

    mo = np.asarray(mf.mo_coeff)
    mo_up_list, mo_dn_list = [], []
    for k in kpts:
        mo_up_k, mo_dn_k = _select_mo_for_request(mf, mo, k, nup, ndn)
        mo_up_list.append(mo_up_k)
        mo_dn_list.append(mo_dn_k)
    # (n_kpts, nbasis, nup) / (n_kpts, nbasis, ndn) -- CLOSURE CONSTANTS, not
    # part of the trainable params pytree (see docstring: this is what
    # removes the k-point axis from the optimizer's view entirely).
    mo_up_all = jnp.stack(mo_up_list, axis=0)
    mo_dn_all = jnp.stack(mo_dn_list, axis=0)
    kvecs = jnp.asarray(kpts)  # (n_kpts, 3) closure constant

    logj_fn, jastrow_params, _basis = create_jastrow_logj(mol, **jastrow_kwargs)

    lattice = jnp.asarray(mol.lattice_vectors())
    inv_lat_T = jnp.linalg.inv(lattice.T)
    atoms = jnp.asarray(mol.atom_coords())
    atom_charges = np.asarray(mol.atom_charges())
    G_vecs = reciprocal_lattice_shells(lattice, n_shells, ndim=3)
    feat_dim = 2 * G_vecs.shape[0] + 1
    two_in = 4

    nn0 = _init_nn_params(jax.random.PRNGKey(rng_seed), feat_dim, two_in,
                          nup, ndn, d_one, d_two, n_layers, init_scale=init_scale,
                          atom_charges=atom_charges, env_scale=env_scale,
                          readout_scale=readout_scale)

    _lattice_metric = (2.0 * jnp.pi) ** 2 * (lattice @ lattice.T)

    def _one_feats(xyz):
        return jax.vmap(lambda r: periodic_features(
            r, lattice, n_shells, G_vecs,
            inv_lattice_T=inv_lat_T, lattice_metric=_lattice_metric))(xyz)

    def _core(params, xyz, k_idx):
        """Shared body -> (sign, log|psi|), identical structure to the
        single-k _core, except mo_up/mo_dn and kvec are looked up by the
        EXPLICIT ``k_idx`` argument from the closure-constant stacked
        arrays instead of being fixed at build time.

        k_idx is a plain traced argument (NOT part of the ``params`` pytree
        that gets differentiated by make_loss) -- see
        wf.jax.unified.make_loss's has_extra_arg docstring for why this is
        the correct design (putting k_idx inside params and using
        jax.value_and_grad(..., allow_int=True) instead produces a float0
        gradient leaf that optax's Adam moment update cannot handle)."""
        nn = params["nn"]
        kvec = kvecs[k_idx]                        # (3,) -- traced index, no retrace
        mo_up = mo_up_all[k_idx]                    # (nbasis, nup)
        mo_dn = mo_dn_all[k_idx]                    # (nbasis, ndn)

        f_one = _one_feats(xyz)
        d_min, dist = _min_image_pairwise(xyz, lattice, inv_lat_T)
        f_two = jnp.concatenate([d_min, dist], axis=-1)
        h = _embed(nn, f_one, f_two, nup, n_layers)
        aos = gto_ne(xyz, kvec)                     # (N,nbasis) complex
        mos_up = aos[:nup] @ mo_up
        mos_dn = aos[nup:] @ mo_dn
        bf_up = h[:nup] @ nn["read_up"].T
        bf_dn = h[nup:] @ nn["read_dn"].T
        # The NN features/readout are lattice-periodic. Attach the same
        # single-particle Bloch phase as the HF orbital before adding the
        # backflow correction; otherwise mos_k + bf_periodic is not a
        # twist-covariant orbital at non-Gamma k. Gamma is unchanged because
        # kvec=0. This phase factor is required for
        # Phi_k(r+L)=exp(i*k.L)*Phi_k(r), and is tested independently by the
        # runtime twist-covariance audit.
        bf_up = _apply_bloch_phase(bf_up, xyz[:nup], kvec)
        bf_dn = _apply_bloch_phase(bf_dn, xyz[nup:], kvec)
        if use_gate:
            r_en = _min_image_en_dist(xyz, atoms, lattice, inv_lat_T)
            sig = jax.nn.softplus(nn["sigma"])
            omega = jnp.prod(1.0 - jnp.exp(-sig[None, :] * r_en ** 2), axis=1)
            bf_up = omega[:nup, None] * bf_up
            bf_dn = omega[nup:, None] * bf_dn
        phi_up = mos_up + bf_up
        phi_dn = mos_dn + bf_dn
        s_up, la_up = jnp.linalg.slogdet(phi_up)
        s_dn, la_dn = jnp.linalg.slogdet(phi_dn)
        return s_up * s_dn, la_up + la_dn + logj_fn(params["jastrow"], xyz)

    def log_psi(params, xyz, k_idx):
        """Holomorphic complex log(psi) = log|psi| + i*theta. Always complex
        here (no Gamma-only special case) -- see build_log_psi_backflow's
        complex_output docstring for why theta must be carried for k-point
        kinetic energy correctness.

        THREE-argument signature (params, xyz, k_idx) -- deliberately
        DIFFERENT from the frozen (params, xyz) contract in
        wf.jax.unified.py's module docstring. Callers MUST use
        make_local_kinetic(log_psi, has_extra_arg=True) /
        make_loss(..., has_extra_arg=True) (added 2026-08-08) to consume
        this signature; passing this log_psi to the has_extra_arg=False
        (default) path will TypeError immediately (missing k_idx), which is
        the desired fail-fast behavior rather than a silent Gamma-only bug."""
        sign, logabs = _core(params, xyz, k_idx)
        theta = jnp.angle(sign)
        return logabs + 1j * theta

    def log_psi_signed(params, xyz, k_idx):
        """(sign, log|psi|) for one walker at the given k_idx. Used by the
        ECP nonlocal ratio -- note ECP+multi-k is NOT yet supported (see
        has_ecp guard above), so this is currently only exercised via
        log_psi.signed for diagnostics, not through FolxECP."""
        return _core(params, xyz, k_idx)

    log_psi.signed = log_psi_signed
    # batched (M,N,3),k_idx -> ((M,),(M,)): k_idx is a SCALAR shared by the
    # whole batch (all walkers in one grad_fn call train the SAME k-point),
    # hence in_axes=(None, 0, None) -- matches make_local_kinetic/make_loss's
    # has_extra_arg=True convention (extra is not batched).
    log_psi.signed_batched = jax.jit(jax.vmap(log_psi_signed, in_axes=(None, 0, None)))
    log_psi.complex_output = True
    log_psi.requires_ecp = False  # has_ecp already rejected above
    log_psi.n_kpts = n_kpts        # convenience for callers building k_idx values
    log_psi.has_extra_arg = True   # tells folx_vmc_train-style callers which
                                    # make_local_kinetic/make_loss variant to use

    init_params = {
        "det": {},  # no trainable content; MO coefficients are closure constants
        "jastrow": jastrow_params,
        "nn": nn0,
    }
    return log_psi, init_params
