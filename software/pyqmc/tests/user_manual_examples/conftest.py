"""Shared fixtures for user manual example tests.

Provides periodic DFT reference calculations (RHF/KRHF) on simple test cells
used across the user_manual_examples test modules.
"""

import os
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import pytest
import numpy as np
from pyscf.pbc import gto, scf
import pyscf.gto as pyscf_gto


@pytest.fixture(scope="module")
def basic_cell():
    """Single H atom in a 20 Bohr cubic box (minimal PBC cell).

    Returns:
        cell: pyscf.pbc.gto.Cell instance.
    """
    cell = gto.Cell()
    cell.atom = "H 0 0 0"
    cell.a = np.eye(3) * 20.0
    cell.basis = {"H": pyscf_gto.uncontract(pyscf_gto.basis.load("sto-3g", "H"))}
    cell.cart = True
    cell.verbose = 0
    cell.build()
    return cell


@pytest.fixture(scope="module")
def li_cell():
    """Single Li atom in a 20 Bohr cubic box (used by rhf_mf / krhf_mf).

    Returns:
        cell: pyscf.pbc.gto.Cell instance.
    """
    cell = gto.Cell()
    cell.atom = "Li 5 5 5"
    cell.a = np.eye(3) * 20.0
    # Uncontracted STO-3G for reproducibility across PySCF versions
    cell.basis = {"Li": pyscf_gto.uncontract(pyscf_gto.basis.load("sto-3g", "Li"))}
    cell.cart = True
    cell.verbose = 0
    cell.build()
    return cell


@pytest.fixture(scope="module")
def si_cell():
    """Diamond-structure Si primitive cell (lattice constant 5.43 Å).

    Returns:
        cell: pyscf.pbc.gto.Cell instance.
    """
    a = 5.43  # Angstrom
    cell = gto.Cell()
    cell.atom = """
        Si  0.00          0.00          0.00
        Si  0.1357692*a   0.1357692*a   0.1357692*a
    """
    cell.a = np.array([
        [0.0, a / 2, a / 2],
        [a / 2, 0.0, a / 2],
        [a / 2, a / 2, 0.0],
    ])
    cell.basis = "sto-3g"
    cell.verbose = 0
    cell.build()
    return cell


@pytest.fixture(scope="module")
def rhf_mf(li_cell):
    """Gamma-point RHF calculation on the Li cell.

    Returns:
        (cell, mf): pyscf Cell and converged RHF mean-field object.
    """
    cell = li_cell
    mf = scf.RHF(cell)
    mf.kernel()
    return cell, mf


@pytest.fixture(scope="module")
def krhf_mf(li_cell):
    """KRHF calculation on the Li cell with a 2x2x2 k-point grid.

    Returns:
        (cell, mf): pyscf Cell and converged KRHF mean-field object.
    """
    cell = li_cell
    kpts = cell.make_kpts((2, 2, 2))
    mf = scf.KRHF(cell, kpts)
    mf.kernel()
    return cell, mf