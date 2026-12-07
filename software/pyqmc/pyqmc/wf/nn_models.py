"""Flax neural network for one-body orbital correction factor f_NN(r)."""

import jax
import jax.numpy as jnp
import flax.linen as nn
from pyqmc.wf.periodic_features import periodic_features, reciprocal_lattice_shells


class FNNModel(nn.Module):
    """Feed-forward network for PBC orbital correction."""

    hidden_dims: tuple = (32, 32, 32)
    activation: str = 'gelu'

    @nn.compact
    def __call__(self, x):
        _ACT = {'gelu': nn.gelu, 'tanh': jnp.tanh, 'elu': nn.elu}
        act = _ACT[self.activation]
        for dim in self.hidden_dims:
            x = nn.Dense(dim)(x)
            x = act(x)
        # Final layer: scalar output, near-zero init (f_NN ≈ 0 at start)
        x = nn.Dense(1, kernel_init=nn.initializers.normal(stddev=0.001),
                      bias_init=nn.initializers.zeros)(x)
        return x.squeeze(-1)  # scalar


def init_fnn(model, sample_feat, rng_key):
    """Initialize FNN model parameters with a sample input feature vector.

    Args:
        model: FNNModel instance.
        sample_feat: (n_features,) sample feature vector.
        rng_key: JAX PRNGKey.

    Returns:
        params: Flax PyTree of initialized parameters.
    """
    return model.init(rng_key, sample_feat[None, :])['params']


def apply_fnn(params, r, lattice, model, n_shells=2, G_vecs=None):
    """Apply FNN correction to a single electron position.

    Args:
        params: Flax params dict from init_fnn.
        r: (3,) real-space position.
        lattice: (3,3) lattice vectors (rows).
        model: FNNModel instance.
        n_shells: Number of reciprocal shells (ignored if G_vecs provided).
        G_vecs: (nG, 3) precomputed reciprocal vectors.

    Returns:
        Scalar correction value f_NN(r).
    """
    feat = periodic_features(r, lattice, n_shells, G_vecs)
    return model.apply({'params': params}, feat)


def apply_fnn_batch(params, coords, lattice, model, n_shells=2, G_vecs=None):
    """Apply FNN correction to a batch of electron positions.

    Args:
        params: Flax params dict from init_fnn.
        coords: (n_elec, 3) real-space positions.
        lattice: (3,3) lattice vectors (rows).
        model: FNNModel instance.
        n_shells: Number of reciprocal shells (ignored if G_vecs provided).
        G_vecs: (nG, 3) precomputed reciprocal vectors.

    Returns:
        (n_elec,) array of correction values.
    """
    if G_vecs is None:
        G_vecs = reciprocal_lattice_shells(lattice, n_shells)

    # P4-A: hoist r-independent lattice constants out of the per-electron vmap.
    # inv(lattice.T) and the (2π)²·(L@Lᵀ) metric do not depend on r; precomputing
    # them once is numerically identical to computing them inside periodic_features.
    inv_lattice_T = jnp.linalg.inv(lattice.T)
    lattice_metric = (2.0 * jnp.pi) ** 2 * (lattice @ lattice.T)

    def _single(r_i, gv):
        feat = periodic_features(
            r_i, lattice, n_shells, gv,
            inv_lattice_T=inv_lattice_T, lattice_metric=lattice_metric,
        )
        return model.apply({'params': params}, feat)

    return jax.vmap(_single, in_axes=(0, None))(coords, G_vecs)