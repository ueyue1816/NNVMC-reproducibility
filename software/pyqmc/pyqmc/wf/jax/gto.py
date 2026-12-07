import jax
import jax.numpy as jnp
import logging
from functools import partial
from typing import Generator
import itertools
import numpy as np

log = logging.getLogger()


def angular_momentum_xyz(ell: int) -> Generator[tuple[int, int, int], None, None]:
    for lx in reversed(range(ell + 1)):
        for ly in reversed(range(ell + 1 - lx)):
            lz = ell - lx - ly
            yield (lx, ly, lz)
            # basis = 'x' * lx + 'y' * ly + 'z' * lz


# This is intended to be used with partial, vmap, and jit.
def _cartesian_gto(
    centers: jax.Array,
    ijk: jax.Array,
    expts: jax.Array,
    coeffs: jax.Array,
    images: jax.Array,
    xyz: jax.Array,
    kpts: jax.Array = None,
) -> jax.Array:
    """Evaluate a Cartesian Gaussian-type orbital with optional k-point (Bloch phase).

      This evaluates a potentially large collection of basis functions, each of
      which is a mixture of Gaussians.  For JAX reasons we assume that all the
      mixtures have the same number of Gaussians.  We take there to be N basis
      functions, each with M Gaussians.

      This function is based on code originally written by Ryan Adams, with modification by Lucas Wagner

    Args:
      centers: The centers of each Gaussian mixture. (N, 3)

      ijk: The angular momentum of each Gaussian mixture. (N, 3)

      expts: The exponents of each Gaussian mixture. (N, M)

      coeffs: The coefficients of each Gaussian mixture. (N, M)
               It's assumed these are chose such that x^i y^j z^k exp(-alpha r^2)
               is normalized to whatever standard you want (we don't do any normalization of the functions).

      images: what images to evaluate the basis functions at: (N, nimages, 3)

      xyz: The point at which to evaluate the basis functions. (3,)

      kpts: Optional k-point for Bloch phase exp(ik·R). (3,) or None.
            If None, returns real-valued GTOs (k=0 case).
            If provided, returns complex-valued GTOs with phase exp(ik·(xyz-centers)).

    Returns:
      The value of each basis function at the point. (N,)
      Real if kpts is None, complex if kpts is provided.
    """
    centers2d: jax.Array = jnp.atleast_2d(centers)
    ctr_xyz_first: jax.Array = xyz[jnp.newaxis, :] - centers2d  # (N, 3)
    ctr_xyz = ctr_xyz_first[:, jnp.newaxis, :] + images  # (N, nimages, 3)
    # Cartesian monomials.
    xyz_ijk: jax.Array = jnp.prod(ctr_xyz ** ijk[:, jnp.newaxis, :], axis=-1)[
        :, :, jnp.newaxis
    ]  # (N,nimages, 1)
    # Actual Gaussian.
    gauss: jax.Array = jnp.exp(
        -expts[:, jnp.newaxis, :] * jnp.sum(ctr_xyz**2, axis=-1)[:, :, jnp.newaxis]
    )  # (N,nimages, M)
    
    # Apply the coordinate-independent Bloch phase before summing images.
    # Runtime multi-k evaluators always have a complex output dtype: kpt is a
    # traced argument and JAX cannot vary a function's dtype by its value.
    if kpts is not None:
        phases_per_image = jnp.exp(-1j * jnp.dot(images, kpts))
        gauss = gauss * phases_per_image[jnp.newaxis, :, jnp.newaxis]
    
    all_prod: jax.Array = coeffs * jnp.sum(
        gauss * xyz_ijk, axis=1
    )  # (N,M)   sum over images (with per-image phases if kpts provided)

    result = jnp.sum(all_prod, axis=1)  # (N)

    return result  # (N) - real if kpts=None, complex if kpts provided


def _cartesian_gto_grad(
    centers: jax.Array,
    ijk: jax.Array,
    expts: jax.Array,
    coeffs: jax.Array,
    images: jax.Array,
    xyz: jax.Array,
    kpts: jax.Array = None,
) -> jax.Array:
    """Evaluate a Cartesian Gaussian-type orbital with gradient, with optional k-point.

      This evaluates a potentially large collection of basis functions, each of
      which is a mixture of Gaussians.  For JAX reasons we assume that all the
      mixtures have the same number of Gaussians.  We take there to be N basis
      functions, each with M Gaussians.

      This function is based on code originally written by Ryan Adams, with modification by Lucas Wagner

    Args:
      centers: The centers of each Gaussian mixture. (N, 3)

      ijk: The angular momentum of each Gaussian mixture. (N, 3)

      expts: The exponents of each Gaussian mixture. (N, M)

      coeffs: The coefficients of each Gaussian mixture. (N, M)
               It's assumed these are chose such that x^i y^j z^k exp(-alpha r^2)
               is normalized to whatever standard you want (we don't do any normalization of the functions).

      xyz: The point at which to evaluate the basis functions. (3,)

      kpts: Optional k-point for Bloch phase. (3,) or None.

    Returns:
      The value and gradient [value, grad_x, grad_y, grad_z] of each basis function. (N, 4)
      Real if kpts is None, complex if kpts is provided.
    """
    # Distances
    centers2d: jax.Array = jnp.atleast_2d(centers)
    ctr_xyz_first: jax.Array = xyz[jnp.newaxis, :] - centers2d  # (N, 3)
    ctr_xyz = ctr_xyz_first[:, jnp.newaxis, :] + images  # (N, nimages, 3)
    ctr_r = jnp.linalg.norm(ctr_xyz, axis=-1)  # (N,nimages, 1)
    # value
    xyz_ijk: jax.Array = jnp.prod(
        ctr_xyz ** ijk[:, jnp.newaxis, :], axis=-1
    )  # (N, nimages)
    gauss: jax.Array = jnp.exp(
        -expts[:, jnp.newaxis, :] * ctr_r[:, :, jnp.newaxis] ** 2
    )  # (N,nimages, M)
    
    # The image phase is coordinate-independent, so it weights ∇G directly.
    if kpts is not None:
        phases_per_image = jnp.exp(-1j * jnp.dot(images, kpts))
        gauss = gauss * phases_per_image[jnp.newaxis, :, jnp.newaxis]
    
    value: jax.Array = (
        coeffs[:, jnp.newaxis, :] * gauss * xyz_ijk[:, :, jnp.newaxis]
    )  # (N, nimages, M)

    # Differentiate the Cartesian monomial directly. The ratio form
    # ``value * ijk / xyz`` is algebraically equivalent away from the center
    # but produces 0/0 for s orbitals at electron-ion coalescence.
    eye = jnp.eye(3, dtype=ijk.dtype)
    grad_powers = jnp.maximum(ijk[:, jnp.newaxis, :] - eye[jnp.newaxis], 0)
    grad_monomial = (
        ijk[:, jnp.newaxis, :]
        * jnp.prod(
            ctr_xyz[:, :, jnp.newaxis, :] ** grad_powers[:, jnp.newaxis, :, :],
            axis=-1,
        )
    )  # (N, nimages, 3)
    primitive = coeffs[:, jnp.newaxis, :] * gauss
    grad_gauss = primitive[:, :, :, jnp.newaxis] * (
        grad_monomial[:, :, jnp.newaxis, :]
        - 2 * expts[:, jnp.newaxis, :, jnp.newaxis]
        * ctr_xyz[:, :, jnp.newaxis, :]
        * xyz_ijk[:, :, jnp.newaxis, jnp.newaxis]
    )  # (N, nimages, M, 3)
    
    # Sum over images
    value = jnp.sum(value, axis=1)  # (N,M)
    grad = jnp.sum(grad_gauss, axis=1)  # (N,M,3)
    
    # Sum over Gaussian mixtures
    value_final = jnp.sum(value, axis=1)  # (N,)
    grad_final = jnp.sum(grad, axis=1)    # (N,3)
    
    return jnp.concatenate(
        [value_final[:, jnp.newaxis], grad_final], axis=1
    )  # (N,4)


def _cartesian_gto_vgl(
    centers: jax.Array,
    ijk: jax.Array,
    expts: jax.Array,
    coeffs: jax.Array,
    images: jax.Array,
    xyz: jax.Array,
    kpts: jax.Array = None,
) -> jax.Array:
    """Evaluate a Cartesian Gaussian-type orbital with value, gradient, and Laplacian.

      This evaluates a potentially large collection of basis functions, each of
      which is a mixture of Gaussians.  For JAX reasons we assume that all the
      mixtures have the same number of Gaussians.  We take there to be N basis
      functions, each with M Gaussians.

      This function is based on code originally written by Ryan Adams, with modification by Lucas Wagner

    Args:
      centers: The centers of each Gaussian mixture. (N, 3)

      ijk: The angular momentum of each Gaussian mixture. (N, 3)

      expts: The exponents of each Gaussian mixture. (N, M)

      coeffs: The coefficients of each Gaussian mixture. (N, M)
               It's assumed these are chose such that x^i y^j z^k exp(-alpha r^2)
               is normalized to whatever standard you want (we don't do any normalization of the functions).

      xyz: The point at which to evaluate the basis functions. (3,)

      kpts: Optional k-point for Bloch phase. (3,) or None.

    Returns:
      The value, gradient, and Laplacian [value, grad_x, grad_y, grad_z, laplacian] of each basis function. (N, 5)
      Real if kpts is None, complex if kpts is provided.
    """
    # Distances
    centers2d: jax.Array = jnp.atleast_2d(centers)
    ctr_xyz_first: jax.Array = xyz[jnp.newaxis, :] - centers2d  # (N, 3)
    ctr_xyz = ctr_xyz_first[:, jnp.newaxis, :] + images  # (N, nimages, 3)
    ctr_r = jnp.linalg.norm(ctr_xyz, axis=-1)  # (N,nimages, 1)
    # value
    xyz_ijk: jax.Array = jnp.prod(
        ctr_xyz ** ijk[:, jnp.newaxis, :], axis=-1
    )  # (N, nimages)
    gauss: jax.Array = jnp.exp(
        -expts[:, jnp.newaxis, :] * ctr_r[:, :, jnp.newaxis] ** 2
    )  # (N,nimages, M)
    
    # The image phase is coordinate-independent, so derivatives act on G only.
    if kpts is not None:
        phases_per_image = jnp.exp(-1j * jnp.dot(images, kpts))
        gauss = gauss * phases_per_image[jnp.newaxis, :, jnp.newaxis]
    
    value: jax.Array = (
        coeffs[:, jnp.newaxis, :] * gauss * xyz_ijk[:, :, jnp.newaxis]
    )  #  (N, images, M)

    eye = jnp.eye(3, dtype=ijk.dtype)
    grad_powers = jnp.maximum(ijk[:, jnp.newaxis, :] - eye[jnp.newaxis], 0)
    grad_monomial = (
        ijk[:, jnp.newaxis, :]
        * jnp.prod(
            ctr_xyz[:, :, jnp.newaxis, :] ** grad_powers[:, jnp.newaxis, :, :],
            axis=-1,
        )
    )
    lap_powers = jnp.maximum(
        ijk[:, jnp.newaxis, :] - 2 * eye[jnp.newaxis], 0)
    lap_monomial = (
        (ijk * (ijk - 1))[:, jnp.newaxis, :]
        * jnp.prod(
            ctr_xyz[:, :, jnp.newaxis, :] ** lap_powers[:, jnp.newaxis, :, :],
            axis=-1,
        )
    )
    primitive = coeffs[:, jnp.newaxis, :] * gauss
    alpha = expts[:, jnp.newaxis, :, jnp.newaxis]
    coords = ctr_xyz[:, :, jnp.newaxis, :]
    polynomial = xyz_ijk[:, :, jnp.newaxis, jnp.newaxis]
    grad = primitive[:, :, :, jnp.newaxis] * (
        grad_monomial[:, :, jnp.newaxis, :] - 2 * alpha * coords * polynomial)
    lap_terms = (
        lap_monomial[:, :, jnp.newaxis, :]
        - 4 * alpha * coords * grad_monomial[:, :, jnp.newaxis, :]
        + (4 * alpha ** 2 * coords ** 2 - 2 * alpha) * polynomial
    )
    laplacian = primitive * jnp.sum(lap_terms, axis=-1)
    
    # Sum over images
    value = jnp.sum(value, axis=1)  # (N,M)
    grad = jnp.sum(grad, axis=1)  # (N,M,3)
    laplacian = jnp.sum(laplacian, axis=1)  # (N,M)
    
    # Sum over Gaussian mixtures
    value_final = jnp.sum(value, axis=1)  # (N,)
    grad_final = jnp.sum(grad, axis=1)    # (N,3)
    lap_final = jnp.sum(laplacian, axis=1)  # (N,)
    
    return jnp.concatenate(
        [
            value_final[:, jnp.newaxis],
            grad_final,
            lap_final[:, jnp.newaxis],
        ],
        axis=1,
    )  # (N,5)


def _build_basis_arrays(mol, nimages):
    """Shared basis-construction logic for create_gto_evaluator and
    create_gto_evaluator_multi_k. Returns the static (mol/basis-dependent,
    k-independent) arrays: centers_aos, ijks, expts, coeffs, images.

    Extracted 2026-08-08 (K-point architecture refactor) so the multi-k
    variant does not duplicate this ~50-line block. No behavior change vs
    the inline version previously in create_gto_evaluator.
    """
    if mol.cart is False:
        raise ValueError("Only cartesian basis functions are supported.")
    centers = mol.atom_coords()
    centers = jnp.array(centers)
    natom = mol.natm
    atom_names = [mol.atom_pure_symbol(i) for i in range(natom)]
    centers_aos = []
    ijks = []
    expts = []
    coeffs = []
    norms = [
        np.sqrt(1.0 / (4 * np.pi)),
        np.sqrt(1.0 / (4.0 * np.pi)),
        np.sqrt(1.0 / 15),
        np.sqrt(1.0 / 105),
        np.sqrt(1.0 / 945),
    ]
    for nm, atom in zip(atom_names, centers):
        basis = mol._basis[nm]
        for b in basis:
            ell = b[0]
            exp_coeffs = np.asarray(b[1:])
            for ijk in angular_momentum_xyz(ell):
                centers_aos.append(atom)
                ijks.append(ijk)
                expts.append(exp_coeffs[:, 0])
                ijk_sum = sum(ijk)  # (1,)
                norm = jnp.sqrt(
                    2
                    * (4 * exp_coeffs[:, 0]) ** (ijk_sum + 1)
                    * jnp.sqrt(2 * exp_coeffs[:, 0] / jnp.pi)
                )  # (N,1)

                coeffs.append(exp_coeffs[:, 1] * norms[ell] * norm)

    max_len: int = max(len(e) for e in expts)
    for ii in range(len(expts)):
        expts[ii] = jnp.pad(expts[ii], (0, max_len - len(expts[ii])))
        coeffs[ii] = jnp.pad(coeffs[ii], (0, max_len - len(coeffs[ii])))

    centers_aos = jnp.array(centers_aos)
    ijks = jnp.array(ijks)
    expts = jnp.array(expts)
    coeffs = jnp.array(coeffs)
    if hasattr(mol, "lattice_vectors"):
        if expts.shape[1] > 1:
            raise ValueError(
                "Only unc basis is supported for PBC systems, at least for now. unc is faster with current implementation anyway."
            )

        nlat = []
        for i, j, k in itertools.product(range(-nimages, nimages + 1), repeat=3):
            nlat.append([i, j, k])
        images = jnp.array(nlat) @ jnp.array(mol.lattice_vectors())
    else:
        images = jnp.array([[0, 0, 0]])
    return centers_aos, ijks, expts, coeffs, images


def create_gto_evaluator(mol, nimages=1, kpts=None):
    """
    Create a JAX evaluator for a Gaussian type orbital with optional k-point support.
    
    Args:
        mol: pyscf molecule
        nimages: number of images to evaluate the basis functions at (relevant for PBC)
        kpts: Optional k-point for Bloch phase. Shape (3,) or None.
              If None, returns real-valued GTOs (Γ-point, k=0).
              If provided, returns complex-valued GTOs with Bloch phase exp(ik·R).
    
    Returns:
        evaluator: function that evaluates the basis functions
        gradient: function that evaluates the gradient of the basis functions
        vgl: function that evaluates the value, gradient and laplacian of the basis functions
        
        All returned functions accept xyz coordinates and return:
        - Real values if kpts is None
        - Complex values if kpts is provided

    Note that the PBC implementation only works for uncontracted basis functions for now.

    NOTE (2026-08-08): this function bakes `kpts` in via functools.partial at
    BUILD time -- calling it once per k-point (as wf.jax.backflow's
    build_log_psi_backflow does) produces a DIFFERENT Python function object
    per k-point, which defeats JAX's JIT cache (make_local_kinetic/make_loss
    re-trace/re-compile on every call, ~10-14s each -- see
    CODE_REVIEW_REPORT_20260807.md "编译开销根因调研"). For multi-k-point
    training where kpts must change at RUNTIME without retracing, use
    create_gto_evaluator_multi_k below instead. This function is UNCHANGED
    and remains the correct choice for single-k (including Gamma) use.
    """
    centers_aos, ijks, expts, coeffs, images = _build_basis_arrays(mol, nimages)

    # Convert kpts to JAX array if provided
    kpts_jax = jnp.array(kpts) if kpts is not None else None

    evaluator = partial(
        _cartesian_gto,
        centers_aos,
        ijks,
        expts,
        coeffs,
        images,
        kpts=kpts_jax,
    )

    gradient = partial(
        _cartesian_gto_grad,
        centers_aos,
        ijks,
        expts,
        coeffs,
        images,
        kpts=kpts_jax,
    )

    vgl = partial(
        _cartesian_gto_vgl,
        centers_aos,
        ijks,
        expts,
        coeffs,
        images,
        kpts=kpts_jax,
    )
    return evaluator, gradient, vgl


def create_gto_evaluator_multi_k(mol, nimages=1):
    """K-point-parametric GTO evaluator: kpts is a RUNTIME argument, not a
    build-time closure value, so a SINGLE compiled evaluator serves ALL
    k-points -- switching k-points never triggers JIT recompilation.

    Added 2026-08-08 for the K-point training architecture refactor (see
    CODE_REVIEW_REPORT_20260807.md). Root cause this fixes: the original
    create_gto_evaluator bakes `kpts` in via `functools.partial` at build
    time, so `build_log_psi_backflow(mol, mf, kpts=k)` called once per
    k-point produces N DIFFERENT Python closures. Each closure is a
    different object to JAX's JIT cache, so make_local_kinetic/make_loss
    (which wrap log_psi in jax.jit) recompile from scratch (~10-14s) every
    time training switches to a different k-point's log_psi. Verified this
    was NOT merely a performance issue: multi-k-point round-robin training
    on the OLD architecture (independent log_psi per k, only nn/jastrow
    params shared) diverged for n_kpts>=4 even after fixing every training-
    loop-level issue found (det swap, walker/opt_state continuity, freeze
    interaction) -- see Oracle diagnostic experiments A/B/C. Making kpts a
    traced runtime array is the DeepErwin-verified architecture (their
    `optimize_shared_wavefunction` passes per-geometry periodic data as
    JAX arrays, not closure values -- confirmed by reading
    mdsunivie/deeperwin source, 2026-08-08).

    Args:
        mol: pyscf Cell (periodic; this function is PBC-only, matching the
            k-point use case -- for open/molecular systems use
            create_gto_evaluator with kpts=None).
        nimages: number of periodic images per axis (same meaning as
            create_gto_evaluator).

    Returns:
        (evaluator, gradient, vgl): each has signature
        ``fn(xyz, kpt) -> array`` (xyz: (3,), kpt: (3,) jnp.ndarray -- a
        TRACED runtime value, e.g. ``kvecs_table[k_idx]`` where
        ``kvecs_table`` is a (n_kpts, 3) constant and ``k_idx`` is a scalar
        int32 carried in the trainable params pytree). Always returns
        COMPLEX values (kpts is never None here, matching the k-point-only
        use case); for Gamma-point-only training keep using
        create_gto_evaluator(kpts=None) which returns real values and has
        zero overhead from complex arithmetic.

    Note: `mol` must be the SAME uncontracted+cartesian cell used to build
    every k-point's KRHF calculation (basis functions -- centers, exponents,
    coefficients -- are k-independent; only the Bloch phase depends on kpt).
    """
    if not hasattr(mol, "lattice_vectors"):
        raise ValueError(
            "create_gto_evaluator_multi_k requires a periodic (PBC) cell "
            "with lattice_vectors(); for open/molecular systems there is "
            "no k-point to parametrize -- use create_gto_evaluator(kpts=None).")
    centers_aos, ijks, expts, coeffs, images = _build_basis_arrays(mol, nimages)

    def evaluator(xyz, kpt):
        return _cartesian_gto(centers_aos, ijks, expts, coeffs, images, xyz, kpts=kpt)

    def gradient(xyz, kpt):
        return _cartesian_gto_grad(centers_aos, ijks, expts, coeffs, images, xyz, kpts=kpt)

    def vgl(xyz, kpt):
        return _cartesian_gto_vgl(centers_aos, ijks, expts, coeffs, images, xyz, kpts=kpt)

    return evaluator, gradient, vgl


def test_laplacian():
    cpu = True
    if cpu:
        jax.config.update("jax_platform_name", "cpu")
        jax.config.update("jax_enable_x64", True)
    else:
        pass

    import pyscf

    mol = pyscf.gto.Mole(
        atom="""O 0 0 0; H  0 2.0 0; H 0 0 2.0""",
        basis="unc-ccecp-ccpvdz",
        # basis='sto-3g',
        ecp="ccecp",
        cart=True,
    )
    mol.build()

    import time

    evaluator, gradient, vgl = create_gto_evaluator(mol)
    evaluator_val = jax.vmap(evaluator, in_axes=(0))
    evaluator_gradient = jax.jacfwd(evaluator)
    ad_laplacian = jax.jacfwd(evaluator_gradient)
    evaluator_gradient = jax.vmap(evaluator_gradient, in_axes=(0))
    evaluator_gradient = jax.jit(evaluator_gradient)

    ad_laplacian = jax.vmap(ad_laplacian, in_axes=(0))
    ad_laplacian = jax.jit(ad_laplacian)

    analytic_gradient = jax.vmap(gradient, in_axes=(0))
    analytic_gradient = jax.jit(analytic_gradient)

    vgl = jax.vmap(vgl, in_axes=(0))
    vgl = jax.jit(vgl)

    nconfig = 200
    seed = 32123
    key = jax.random.key(seed)
    coords = jax.random.normal(key, (nconfig, 3))

    res = evaluator_val(coords)
    jax.block_until_ready(res)

    start = time.perf_counter()
    res_val = evaluator_val(coords)
    jax.block_until_ready(res_val)
    end = time.perf_counter()
    val_time = end - start
    print("Time taken for value: ", end - start)

    res = evaluator_gradient(coords)
    jax.block_until_ready(res)
    start = time.perf_counter()
    res_grad = evaluator_gradient(coords)
    jax.block_until_ready(res_grad)
    end = time.perf_counter()
    grad_time = end - start
    print("Time taken for gradient: ", end - start)

    analytic_res = analytic_gradient(coords)
    jax.block_until_ready(analytic_res)
    start = time.perf_counter()
    analytic_res = analytic_gradient(coords)
    jax.block_until_ready(analytic_res)
    end = time.perf_counter()
    analytic_grad_time = end - start
    print(
        "gradient squared err",
        jnp.mean(jnp.linalg.norm(res_grad - analytic_res[:, :, 1:])),
    )
    print("Time taken for analytic gradient: ", end - start)

    print(
        "rms errors for value from gradient",
        jnp.mean(jnp.linalg.norm(res_val - analytic_res[:, :, 0])),
    )
    print("grad ratio for AD", grad_time / val_time)
    print("grad ratio for analytic", analytic_grad_time / val_time)

    res = ad_laplacian(coords)
    jax.block_until_ready(res)
    start = time.perf_counter()
    res = ad_laplacian(coords)
    res = jnp.trace(res, axis1=2, axis2=3)
    jax.block_until_ready(res)
    print("laplacian ", res.shape)
    end = time.perf_counter()
    grad_time = end - start
    print("Time taken for AD laplacian: ", end - start)

    analytic_res = vgl(coords)
    jax.block_until_ready(analytic_res)
    start = time.perf_counter()
    analytic_res = vgl(coords)
    jax.block_until_ready(analytic_res)
    end = time.perf_counter()
    analytic_grad_time = end - start
    print("Time taken for analytic laplacian: ", end - start)
    # print('AD laplacian', res)
    # print('analytic laplacian', analytic_res[:,:, 4])

    print(
        "rms errors for value from laplacian",
        jnp.mean(jnp.linalg.norm(res_val - analytic_res[:, :, 0])),
    )

    print(
        "gradient squared err (from laplacian)",
        jnp.mean(jnp.linalg.norm(res_grad - analytic_res[:, :, 1:4])),
    )

    print(
        "laplacian squared err", jnp.mean(jnp.linalg.norm(res - analytic_res[:, :, 4]))
    )


def test_pbc():
    """
    Test the periodic boundary conditions
    """
    import pyqmc.api as pyq

    cpu = True
    if cpu:
        jax.config.update("jax_platform_name", "cpu")
        jax.config.update("jax_enable_x64", True)
    else:
        pass
    import time
    import pyscf.pbc.gto

    cell = pyscf.pbc.gto.Cell()

    cell.verbose = 0
    cell.atom = [
        ["C", np.array([0.0, 0.0, 0.0])],
        ["C", np.array([0.8917, 0.8917, 0.8917])],
    ]
    cell.a = [[0.0, 1.7834, 1.7834], [1.7834, 0.0, 1.7834], [1.7834, 1.7834, 0.0]]
    cell.basis = "unc-ccecp-ccpvtz"
    cell.ecp = "ccecp"
    cell.exp_to_discard = 0.3
    cell.cart = True
    cell.build()

    evaluator, gradient, vgl = create_gto_evaluator(cell, nimages=2)
    evaluator_val = jax.jit(jax.vmap(evaluator, in_axes=(0)))
    gradient = jax.jit(jax.vmap(gradient, in_axes=(0)))
    vgl = jax.jit(jax.vmap(vgl, in_axes=(0)))

    ad_gradient = jax.jacfwd(evaluator)
    ad_laplacian = jax.jacfwd(ad_gradient)

    ad_laplacian = jax.vmap(ad_laplacian, in_axes=(0))
    ad_laplacian = jax.jit(ad_laplacian)

    ad_gradient = jax.vmap(ad_gradient, in_axes=(0))
    ad_gradient = jax.jit(ad_gradient)

    nconfig = 100
    coords = pyq.initial_guess(cell, nconfig)
    xyz = coords.configs[:, 0, :]
    # coords = np.array([[0.0, 0.0, 0.0]])
    # coords = np.array([[0.8917, 0.8917, 0.8917]])

    jax_val = evaluator_val(jnp.array(xyz))
    jax.block_until_ready(jax_val)

    jax_start = time.perf_counter()
    jax_val = evaluator_val(jnp.array(xyz))
    jax.block_until_ready(jax_val)
    jax_end = time.perf_counter()
    print("jax values time", jax_end - jax_start)

    pyscf_start = time.perf_counter()
    pyscf_val = cell.eval_gto("PBCGTOval_cart", xyz)
    pyscf_end = time.perf_counter()
    print("pyscf values time", pyscf_end - pyscf_start)
    print("MAD", jnp.mean(jnp.abs(jax_val - pyscf_val)))

    jax_grad = gradient(jnp.array(xyz))
    jax.block_until_ready(jax_grad)

    jax_start = time.perf_counter()
    jax_grad = gradient(jnp.array(xyz))
    jax.block_until_ready(jax_grad)
    jax_end = time.perf_counter()
    print("jax gradient time", jax_end - jax_start)

    ad_grad = ad_gradient(jnp.array(xyz))
    jax.block_until_ready(ad_grad)

    jax_start = time.perf_counter()
    ad_grad = ad_gradient(jnp.array(xyz))
    jax.block_until_ready(ad_grad)
    jax_end = time.perf_counter()
    print("jax AD gradient time", jax_end - jax_start)

    pyscf_start = time.perf_counter()
    pyscf_grad = cell.eval_gto("PBCGTOval_cart_deriv1", xyz)
    pyscf_end = time.perf_counter()
    pyscf_grad = pyscf_grad.transpose(1, 2, 0)
    print(pyscf_grad.shape, jax_grad.shape)
    print("pyscf gradient time", pyscf_end - pyscf_start)
    print(
        "MAD pyscf vs analytic",
        jnp.mean(jnp.abs(jax_grad[:, :, 1:] - pyscf_grad[:, :, 1:])),
    )
    print("MAD AD vs analytic", jnp.mean(jnp.abs(jax_grad[:, :, 1:] - ad_grad)))
    print("MAD AD vs pyscf", jnp.mean(jnp.abs(pyscf_grad[:, :, 1:] - ad_grad)))

    jax_vgl = vgl(jnp.array(xyz))
    jax.block_until_ready(jax_vgl)

    jax_start = time.perf_counter()
    jax_vgl = vgl(jnp.array(xyz))
    jax.block_until_ready(jax_vgl)
    jax_end = time.perf_counter()
    print("jax vgl time", jax_end - jax_start)

    ad_lap = ad_laplacian(jnp.array(xyz))
    jax.block_until_ready(ad_lap)

    jax_start = time.perf_counter()
    ad_lap = ad_laplacian(jnp.array(xyz))
    jax.block_until_ready(ad_lap)
    jax_end = time.perf_counter()
    print("jax AD laplacian time", jax_end - jax_start)
    ad_lap = jnp.trace(ad_lap, axis1=2, axis2=3)

    pyscf_start = time.perf_counter()
    pyscf_vgl = cell.eval_gto("PBCGTOval_cart_deriv2", xyz)
    pyscf_end = time.perf_counter()
    pyscf_vgl = pyscf_vgl.transpose(1, 2, 0)
    print(pyscf_grad.shape, jax_grad.shape)
    print("pyscf vgl time", pyscf_end - pyscf_start)
    print(
        "MAD vgl gradient pyscf vs analytic",
        jnp.mean(jnp.abs(jax_vgl[:, :, 1:4] - pyscf_grad[:, :, 1:4])),
    )
    pyscf_lap = pyscf_vgl[:, :, 4] + pyscf_vgl[:, :, 7] + pyscf_vgl[:, :, 9]
    print(
        "MAD vgl laplacian pyscf vs analytic",
        jnp.mean(jnp.abs(jax_vgl[:, :, 4] - pyscf_lap)),
    )
    print("MAD AD vs analytic", jnp.mean(jnp.abs(jax_vgl[:, :, 4] - ad_lap)))
    print("MAD AD vs pyscf", jnp.mean(jnp.abs(pyscf_lap - ad_lap)))


if __name__ == "__main__":
    test_laplacian()
    test_pbc()
