from unittest.mock import MagicMock

import pytest

from pyqmc.wf.jax import backflow, unified


@pytest.mark.parametrize(
    "builder,args",
    [
        (unified.build_log_psi, (MagicMock(),)),
        (unified.build_log_psi_slater_only, (MagicMock(),)),
        (unified.build_log_psi_slater_only_multi_k, (MagicMock(), [[0, 0, 0]])),
        (backflow.build_log_psi_backflow, (MagicMock(),)),
    ],
)
def test_jax_builders_reject_noncartesian_basis_with_explicit_error(builder, args):
    mol = MagicMock()
    mol.cart = False
    with pytest.raises(ValueError, match="cart=True"):
        builder(mol, *args)
