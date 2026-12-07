import numpy as np
import jax
import jax.numpy as jnp


def laplacian_product_rule(phi, grad_phi, lap_phi, g, grad_g, lap_g):
    """Product rule: ∇²(φ·g) = g·∇²φ + 2(∇φ·∇g) + φ·∇²g"""
    g_ = g[:, None]
    lap_g_ = lap_g[:, None]

    term1 = g_ * lap_phi
    term2 = 2 * np.einsum('ci,cim->cm', grad_g, grad_phi)
    term3 = phi * lap_g_
    return term1 + term2 + term3


def fnn_val_grad_lap(apply_fnn_fn, params, r_single, lattice):
    """Compute f_NN value, gradient, and Laplacian at a single electron position."""
    val = apply_fnn_fn(params, r_single, lattice)
    grad = jax.grad(lambda r: apply_fnn_fn(params, r, lattice))(r_single)
    hess = jax.hessian(lambda r: apply_fnn_fn(params, r, lattice))(r_single)
    lap = jnp.trace(hess)
    return val, grad, lap


