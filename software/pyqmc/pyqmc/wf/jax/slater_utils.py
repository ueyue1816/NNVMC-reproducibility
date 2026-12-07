"""K-point utilities for Slater determinant"""
import jax.numpy as jnp
import numpy as np


def _find_kpt_index(kpts_list, target_kpt):
    """Find the index of closest k-point in kpts_list to target_kpt.
    
    Args:
        kpts_list: array-like, shape (nkpts, 3)
        target_kpt: array-like, shape (3,)
    
    Returns:
        int: index of closest k-point
    """
    if target_kpt is None:
        return 0
    
    target = np.array(target_kpt)
    kpts_arr = np.array(kpts_list)
    
    # Compute distances
    dists = np.linalg.norm(kpts_arr - target[None, :], axis=1)
    
    return int(np.argmin(dists))
