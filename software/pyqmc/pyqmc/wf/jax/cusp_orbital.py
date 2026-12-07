"""CASINO / Ma-2005 electron-nucleus cusp correction for the folx GTO backflow.

Moves the -Z Kato nuclear cusp from the Jastrow (ion_cusp) INTO the orbitals,
so mo_coeff can stay frozen while the backflow works the nodes and the local
energy stays finite at every nucleus (no +-1000 Ha core spikes).

Design (verified against sources):
  - MO-level correction (after aos @ mo_coeff), matching original PauliNet
    (deepqmc 0.2.0 molorb.py) and DeepErwin (orbitals.py:269-278).
  - Inside r_c ~ 1/Z of nucleus I, the 1s-GTO part of each MO is replaced by an
    STO   phi_tilde(r) = C + sign*exp(p(r)),  p = a0 + a1 r + ... + a4 r^4.
  - 5 constraints (Ma-2005 Eq.9-14): value/1st/2nd deriv match GTO at r_c,
    Kato a1 = -Z at r=0, and the 5th DOF phi_tilde(0).
  - 5th DOF: a TRAINABLE per-(atom,MO) shift `cusp_shift` (PauliNet cusp.py),
    NOT DeepErwin's offline grid search -> fully online, folx/KFAC differentiable.

CPU/GPU split (Gate 3):
  - compute_cusp_constants(): numpy, CPU, ONCE at build (frozen mo_coeff + basis
    -> constants). Captured as closure constants.
  - fit_cusp_poly_jax / eval_cusp_correction(): JAX, GPU, per forward pass;
    reuses the e-n distance the backflow gate already computes.

Precision (Gate B): matches the file it is called from (backflow float32 ship,
x64 for the unit-test cross-check). All r regularized sqrt(sum+eps) for folx.
"""
import numpy as np
import jax
import jax.numpy as jnp

from pyqmc.wf.jax.gto import angular_momentum_xyz

# s-shell normalization prefactor, identical to gto.py `norms[0]`.
_NORM_S = np.sqrt(1.0 / (4 * np.pi))
_EPS = 1e-12


def _build_s_ao_metadata(mol):
    """Walk the basis in the SAME order as gto.create_gto_evaluator so s-AO
    column indices align with the `aos` array. Returns (s_aos, nbasis) where
    s_aos is a list of dicts {iao, idx_atom, alphas (P,), coeffs (P,)} with the
    EXACT gto.py normalization, and nbasis is the total AO count.

    Runs on CPU (numpy); called once at build. Only l==0 shells are recorded;
    the Kato cusp lives entirely in the s (1s-like) part of each MO (Ma-2005).
    """
    atom_names = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
    s_aos = []
    iao = 0
    for idx_atom, nm in enumerate(atom_names):
        for b in mol._basis[nm]:
            ell = b[0]
            exp_coeffs = np.asarray(b[1:])                 # (P, 2): [alpha, coeff]
            for ijk in angular_momentum_xyz(ell):
                if ell == 0:
                    alphas = exp_coeffs[:, 0]
                    # gto.py norm: sqrt(2*(4a)^(l+1)*sqrt(2a/pi)); l=0
                    prim_norm = np.sqrt(
                        2 * (4 * alphas) ** 1 * np.sqrt(2 * alphas / np.pi))
                    coeffs = exp_coeffs[:, 1] * _NORM_S * prim_norm
                    s_aos.append({"iao": iao, "idx_atom": idx_atom,
                                  "alphas": alphas, "coeffs": coeffs})
                iao += 1
    return s_aos, iao


def compute_cusp_constants(mol, mo_coeff, gto_ne, r_cusp_scale=1.0):
    """Build-time (CPU/numpy) cusp constants for a FROZEN mo_coeff.

    Args:
        mol: pyscf Mole/Cell, cart=True, all-electron (no ECP).
        mo_coeff: (nbasis, n_mo) occupied MO coeffs for ONE spin channel.
        gto_ne: vmapped GTO evaluator (M,3)->(M,nbasis) from gto.create_gto_evaluator.
        r_cusp_scale: r_c = min(r_cusp_scale / Z, 0.5) bohr (Ma-2005 / DeepErwin).

    Returns dict of numpy arrays (natom, n_mo) unless noted:
        r_c (natom,), phi_rc_0/1/2, phi_0_1s, phi_0_others,
        coeff_1s (natom, nbasis, n_mo), valid (bool), Z (natom,).
    All quantities are the 1s-on-atom-I part of each MO except phi_0_others.
    """
    s_aos, nbasis = _build_s_ao_metadata(mol)
    Z = np.asarray(mol.atom_charges(), dtype=np.float64)   # full nuclear charge
    natom = mol.natm
    n_mo = mo_coeff.shape[1]
    mo = np.asarray(mo_coeff, dtype=np.float64)
    r_c = np.minimum(r_cusp_scale / Z, 0.5)                # (natom,)

    phi_rc_0 = np.zeros((natom, n_mo)); phi_rc_1 = np.zeros((natom, n_mo))
    phi_rc_2 = np.zeros((natom, n_mo)); phi_0_1s = np.zeros((natom, n_mo))
    coeff_1s = np.zeros((natom, nbasis, n_mo))
    for s in s_aos:
        I, iao = s["idx_atom"], s["iao"]
        a, c = s["alphas"], s["coeffs"]
        rc = r_c[I]
        e = np.exp(-a * rc ** 2)
        v0 = np.sum(c)                                     # exp(0)=1 at r=0
        vrc = np.sum(c * e)
        d1 = np.sum(c * (-2 * a * rc) * e)
        d2 = np.sum(c * (-2 * a + 4 * (a * rc) ** 2) * e)
        mo_iao = mo[iao]                                   # (n_mo,)
        phi_0_1s[I] += v0 * mo_iao
        phi_rc_0[I] += vrc * mo_iao
        phi_rc_1[I] += d1 * mo_iao
        phi_rc_2[I] += d2 * mo_iao
        coeff_1s[I, iao] = mo_iao                          # mask for online GTO subtract

    # full MO value at each nucleus position -> phi_0_others = full - 1s-on-I part
    aos_at_nuc = np.asarray(gto_ne(jnp.asarray(mol.atom_coords())))  # (natom, nbasis)
    full_at_nuc = aos_at_nuc @ mo                          # (natom, n_mo)
    phi_0_others = full_at_nuc - phi_0_1s
    valid = np.abs(phi_0_1s) > 1e-6                        # no s-character -> skip
    return {"r_c": r_c, "phi_rc_0": phi_rc_0, "phi_rc_1": phi_rc_1,
            "phi_rc_2": phi_rc_2, "phi_0_1s": phi_0_1s,
            "phi_0_others": phi_0_others, "coeff_1s": coeff_1s,
            "valid": valid, "Z": Z}


def fit_cusp_poly_jax(c, shift):
    """Online (JAX/GPU, differentiable) analytic solve of the STO polynomial.

    Adapts DeepErwin orbitals.py:1138-1159 but the 5th DOF phi_tilde(0) is the
    PauliNet trainable shift: phi_new_0 = phi_0_1s * (1 + shift). shift=0 keeps
    the HF value at the nucleus while still enforcing the -Z Kato slope.

    Args:
        c: dict of constants from compute_cusp_constants (jnp arrays).
        shift: (natom, n_mo) trainable, zero-init.
    Returns:
        offset, sign (natom, n_mo); poly (natom, n_mo, 5).
    """
    r_c = c["r_c"][:, None]                                 # (natom,1)
    Z = c["Z"][:, None]
    phi_rc_0, phi_rc_1, phi_rc_2 = c["phi_rc_0"], c["phi_rc_1"], c["phi_rc_2"]
    phi_new_0 = c["phi_0_1s"] * (1.0 + shift)
    phi_others = c["phi_0_others"]

    sign = jnp.sign(phi_new_0 - phi_rc_0)
    offset = 2 * phi_rc_0 - phi_new_0                       # "C"
    phi_rc_sh = phi_rc_0 - offset                           # R(r_c) = phi_new_0-phi_rc_0
    # Guard sign-preservingly so s-less MOs (phi_rc_sh~0) give FINITE junk that
    # the eval mask discards; unguarded -> +-inf -> NaN gradient via where.
    sgn_sh = jnp.where(phi_rc_sh >= 0, 1.0, -1.0)
    phi_rc_sh = jnp.where(jnp.abs(phi_rc_sh) < _EPS, sgn_sh * _EPS, phi_rc_sh)
    phi_diff0 = 2 * phi_rc_sh                               # = phi_new_0 - offset

    x1 = jnp.log(jnp.abs(phi_rc_sh))
    x2 = phi_rc_1 / phi_rc_sh
    x3 = phi_rc_2 / phi_rc_sh
    x4 = -Z * (phi_new_0 + phi_others) / phi_diff0             # Kato -Z
    x5 = jnp.log(jnp.abs(phi_diff0))
    rc2, rc3, rc4 = r_c ** 2, r_c ** 3, r_c ** 4
    a0 = x5
    a1 = x4
    a2 = 6 * x1 / rc2 - 3 * x2 / r_c + 0.5 * x3 - 3 * x4 / r_c - 6 * x5 / rc2 - 0.5 * x2 * x2
    a3 = -8 * x1 / rc3 + 5 * x2 / rc2 - x3 / r_c + 3 * x4 / rc2 + 8 * x5 / rc3 + x2 * x2 / r_c
    a4 = 3 * x1 / rc4 - 2 * x2 / rc3 + 0.5 * x3 / rc2 - x4 / rc3 - 3 * x5 / rc4 - 0.5 * x2 * x2 / rc2
    poly = jnp.stack([a0, a1, a2, a3, a4], axis=-1)         # (natom, n_mo, 5)
    return offset, sign, poly


def init_cusp_shift(natom, n_mo):
    """Zero-init trainable 5th-DOF shift (natom, n_mo). Zero => HF value at r=0
    with -Z slope, i.e. exact Kato cusp, recovering the frozen-HF start."""
    return jnp.zeros((natom, n_mo), dtype=jnp.float32)


def eval_cusp_correction(aos, r_en, c, shift):
    """Per-forward (JAX/GPU) MO cusp correction to ADD to mos (N, n_mo).

    correction[i,a] = sum_I mask_iI * valid_Ia * (STO_iIa - GTO1s_iIa), i.e.
    replace the 1s-on-I GTO part of MO a by the STO inside r_c (DeepErwin
    orbitals.py:269-278). Outside r_c the term is 0; STO and GTO match to 2nd
    order at r_c so mask*(STO-GTO) is C^2 -> folx forward-Laplacian is finite.

    Args:
        aos: (N, nbasis) atomic orbitals at electron positions (already computed).
        r_en: (N, natom) min-image electron-nucleus distance (from the gate).
        c: constants dict (jnp arrays); shift: (natom, n_mo) trainable.
    Returns:
        (N, n_mo) correction, add to mos before the backflow term.
    """
    r_c = c["r_c"]                                          # (natom,)
    offset, sign, poly = fit_cusp_poly_jax(c, shift)        # (natom,n_mo),(...,5)
    r_cl = jnp.minimum(r_en, r_c[None, :])                  # (N,natom)
    r_pow = r_cl[..., None] ** jnp.arange(5)                # (N,natom,5)
    p_r = jnp.einsum("nIk,Iak->nIa", r_pow, poly)           # (N,natom,n_mo)
    sto = offset[None] + sign[None] * jnp.exp(p_r)          # (N,natom,n_mo)
    gto_1s = jnp.einsum("ni,Iia->nIa", aos, c["coeff_1s"])  # (N,natom,n_mo)
    # active = inside r_c AND MO has s-character. jnp.where (not *0) so NaN from
    # the poly fit of s-less MOs (log ~0) cannot leak: NaN*0=NaN but where kills it.
    inside = jax.lax.stop_gradient(r_en < r_c[None, :])     # (N,natom) bool
    active = inside[..., None] & c["valid"][None]           # (N,natom,n_mo) bool
    contrib = jnp.where(active, sto - gto_1s, 0.0)
    return jnp.sum(contrib, axis=1)                         # (N,n_mo)
