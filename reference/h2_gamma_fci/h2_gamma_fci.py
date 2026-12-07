#!/usr/bin/env python3
"""Repeat the cc-pVQZ row of fci_ladder2.py (H2, one Gamma point)."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pyscf
from pyscf import ao2mo, fci, lib
from pyscf import gto as molecular_gto
from pyscf.pbc import gto, scf

PYSCF_VERSION = "2.11.0"
BASIS = "cc-pvqz"
SIDE_BOHR = 8.0
BOND_BOHR = 1.4
KPTS = np.zeros((1, 3))
ORBITAL_ENERGY_MAX_HA = 100.0
ORBITAL_CAP = 72
NELEC = (1, 1)  # one alpha and one beta electron
FCI_TOL_HA = 1e-12
FCI_MAX_CYCLE = 300


def prepare():
    cell = gto.Cell()
    cell.atom = [["H", [0., 0., 0.]], ["H", [0., 0., BOND_BOHR]]]
    cell.a = np.eye(3) * SIDE_BOHR
    cell.unit = "B"  # the input coordinates and lattice are in bohr
    cell.dimension, cell.charge, cell.spin = 3, 0, 0
    cell.pseudo, cell.exp_to_discard, cell.cart, cell.verbose = None, None, True, 0
    cell.basis = {"H": molecular_gto.uncontract(molecular_gto.basis.load(BASIS, "H"))}
    cell.build()
    hf = scf.KRHF(cell, kpts=KPTS, exxdiv="ewald").density_fit(auxbasis="weigend")
    ci = fci.solver(cell, singlet=True)
    ci.conv_tol, ci.max_cycle = FCI_TOL_HA, FCI_MAX_CYCLE
    return cell, hf, ci


def settings(cell, hf, ci):
    return {
        "pyscf_version": pyscf.__version__, "pyscf_module": str(Path(pyscf.__file__).resolve()),
        "python_version": platform.python_version(), "pyscf_threads": lib.num_threads(),
        "periodic_dimensions": cell.dimension, "lattice_rows_bohr": cell.lattice_vectors().tolist(),
        "H_positions_bohr": [[0., 0., 0.], [0., 0., BOND_BOHR]], "electrons": cell.nelectron,
        "basis": BASIS, "uncontracted": True, "cartesian": cell.cart, "ao_count": cell.nao,
        "exp_to_discard": cell.exp_to_discard, "cell_precision": cell.precision,
        "kpoints_inv_bohr": KPTS.tolist(), "exxdiv": hf.exxdiv,
        "density_fitting": type(hf.with_df).__name__, "auxbasis": hf.with_df.auxbasis,
        "krhf_conv_tol_Ha": hf.conv_tol, "krhf_conv_tol_grad": hf.conv_tol_grad,
        "krhf_max_cycle": hf.max_cycle, "pyscf_memory_hint_MB": cell.max_memory,
        "fci_solver": type(ci).__module__, "fci_electrons_alpha_beta": list(NELEC),
        "fci_conv_tol_Ha": ci.conv_tol, "fci_max_cycle": ci.max_cycle,
        "orbital_energy_max_Ha": ORBITAL_ENERGY_MAX_HA, "orbital_cap": ORBITAL_CAP,
    }


def calculate(cell, hf, ci):
    # 1. Obtain the periodic Gamma-point Hartree--Fock orbitals.
    start = perf_counter()
    hf.kernel()
    if not hf.converged:
        raise RuntimeError("KRHF did not converge; not starting FCI.")
    e_hf = float(hf.e_tot)
    energies = np.asarray(hf.mo_energy[0])
    candidates = np.flatnonzero(energies <= ORBITAL_ENERGY_MAX_HA)
    keep = candidates[np.argsort(energies[candidates])[:ORBITAL_CAP]]
    occ = np.flatnonzero(np.asarray(hf.mo_occ[0]) != 0)
    if (energies.size, candidates.size, keep.size) != (74, 72, 72) or not np.array_equal(occ, keep[:1]):
        raise RuntimeError("Orbital space or doubly occupied orbital differs from the archived cc-pVQZ row.")

    # 2. Transform the periodic integrals; use real, chemist-ordered (pq|rs) integrals.
    mo = np.real_if_close(np.asarray(hf.mo_coeff[0])[:, keep])
    hcore = np.real_if_close(np.asarray(hf.get_hcore()[0]))
    if np.iscomplexobj(mo) or np.iscomplexobj(hcore):
        raise RuntimeError("This singlet solver requires real Gamma-point integrals.")
    h1 = mo.T @ hcore @ mo
    eri_packed = np.real_if_close(np.asarray(hf.with_df.ao2mo(mo)))
    if np.iscomplexobj(eri_packed):
        raise RuntimeError("The density-fitted two-electron integrals are not real.")
    eri = ao2mo.restore(1, eri_packed, keep.size)

    # 3. Solve the finite Hamiltonian, then align the energy zero to the periodic KRHF total.
    e_el, _ = ci.kernel(h1, eri, keep.size, NELEC)
    if not ci.converged:
        raise RuntimeError("The singlet FCI solver did not converge.")
    e_el = float(e_el)
    e_nuc = float(cell.energy_nuc())
    hf_det_el = float(2 * h1[0, 0] + eri[0, 0, 0, 0])
    delta = (e_hf - e_nuc) - hf_det_el
    return {
        "krhf_converged": bool(hf.converged), "fci_converged": bool(ci.converged),
        "orbitals_before_screening": int(energies.size),
        "orbitals_after_energy_screening": int(candidates.size), "orbitals_in_fci": int(keep.size),
        "excluded_orbitals_0based": np.flatnonzero(energies > ORBITAL_ENERGY_MAX_HA).tolist(),
        "selected_orbitals_0based": keep.tolist(),
        "energy_unit": "Ha per periodic cell", "krhf_total_Ha_per_cell": e_hf,
        "fci_electronic_Ha_per_cell": e_el, "nuclear_Ha_per_cell": e_nuc,
        "hf_determinant_electronic_Ha_per_cell": hf_det_el, "ewald_offset_Ha_per_cell": delta,
        "krhf_energy_closure_abs_Ha_per_cell": abs((e_hf - e_nuc) - (hf_det_el + delta)),
        "fci_minus_hf_same_integrals_Ha_per_cell": e_el - hf_det_el,
        "fci_total_Ha_per_cell": e_el + delta + e_nuc,
        "wall_seconds": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("h2_gamma_fci.json"))
    parser.add_argument("--inspect", action="store_true", help="Show inputs without solving HF or FCI; write no JSON file.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if pyscf.__version__ != PYSCF_VERSION:
        parser.error(f"requires PySCF {PYSCF_VERSION}; found {pyscf.__version__} at {pyscf.__file__}")
    if not args.inspect and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("--output must be a new file in an existing directory")
    lib.num_threads(args.threads)
    cell, hf, ci = prepare()
    if (cell.nao, cell.nelectron) != (74, 2):
        raise RuntimeError("Unexpected H2 basis or electron count.")
    result = {"mode": "inspect" if args.inspect else "run", "inputs": settings(cell, hf, ci)}
    if not args.inspect:
        result["results"] = calculate(cell, hf, ci)
    text = json.dumps(result, indent=2, allow_nan=False)
    if not args.inspect:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
