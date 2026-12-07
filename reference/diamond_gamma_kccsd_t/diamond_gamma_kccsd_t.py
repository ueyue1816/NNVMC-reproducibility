#!/usr/bin/env python3
"""Repeat Slurm job 74918's all-electron diamond Gamma-point calculation."""

import argparse
import json
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pyscf
from pyscf import lib
from pyscf import gto as molecular_gto
from pyscf.pbc import cc, gto, scf
from pyscf.pbc.cc import kccsd_t_rhf, kccsd_t_rhf_slow

PYSCF_VERSION = "2.11.0"
A0_ANGSTROM = 3.567
BASIS = "cc-pvdz"
EXP_TO_DISCARD = 0.3
KPTS = np.zeros((1, 3))
SCF_MAX_CYCLE = 60
CC_MAX_CYCLE = 60
TRIPLES_MAX_MEMORY_KW_MB = 16000  # archived launcher; kernels use cc.max_memory instead


def prepare(memory_mb):
    # Face-centred cubic primitive lattice (one vector per row), not the conventional cubic cell.
    a = A0_ANGSTROM / 2 * np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
    d = A0_ANGSTROM / 4
    cell = gto.Cell()
    cell.atom = [["C", (0., 0., 0.)], ["C", (d, d, d)]]
    cell.a, cell.unit = a, "A"
    cell.dimension, cell.charge, cell.spin = 3, 0, 0
    cell.pseudo, cell.exp_to_discard, cell.cart, cell.verbose = None, EXP_TO_DISCARD, True, 0
    cell.max_memory = memory_mb
    cell.basis = {"C": molecular_gto.uncontract(molecular_gto.basis.load(BASIS, "C"))}
    cell.build()
    # None lets this PySCF version generate the auxiliary basis from the explicit orbital basis.
    hf = scf.KRHF(cell, kpts=KPTS, exxdiv="ewald").density_fit()
    hf.max_cycle = SCF_MAX_CYCLE
    return cell, hf


def settings(cell, hf, slow_check):
    d = A0_ANGSTROM / 4
    return {
        "pyscf_version": pyscf.__version__, "pyscf_module": str(Path(pyscf.__file__).resolve()),
        "python_version": platform.python_version(), "pyscf_threads": lib.num_threads(),
        "periodic_dimensions": cell.dimension, "lattice_constant_angstrom": A0_ANGSTROM,
        "lattice_rows_input_angstrom": np.asarray(cell.a).tolist(),
        "C_positions_angstrom": [[0., 0., 0.], [d, d, d]], "electrons": cell.nelectron,
        "basis": BASIS, "uncontracted": True, "cartesian": cell.cart, "ao_count": cell.nao,
        "exp_to_discard": cell.exp_to_discard, "cell_precision": cell.precision,
        "kpoints_inv_bohr": KPTS.tolist(), "exxdiv": hf.exxdiv,
        "density_fitting": type(hf.with_df).__name__, "auxbasis_argument": hf.with_df.auxbasis,
        "gdf_exp_to_discard": hf.with_df.exp_to_discard, "krhf_max_cycle": hf.max_cycle,
        "krhf_conv_tol_Ha": hf.conv_tol, "krhf_conv_tol_grad": hf.conv_tol_grad,
        "kccsd_max_cycle": CC_MAX_CYCLE, "frozen_occupied": 0, "truncate_virtuals": False,
        "pyscf_memory_hint_MB": cell.max_memory, "triples_memory_argument_MB": TRIPLES_MAX_MEMORY_KW_MB,
        "run_reference_triples_implementation": slow_check,
    }


def calculate(hf, slow_check):
    # 1. Self-consistent periodic mean field.
    timers = {}
    start = perf_counter()
    e_hf = float(hf.kernel())
    timers["krhf"] = perf_counter() - start
    if not hf.converged:
        raise RuntimeError("KRHF did not converge; not starting KCCSD.")

    # 2. Restricted periodic coupled cluster, retaining all occupied and virtual orbitals.
    start = perf_counter()
    mycc = cc.KRCCSD(hf)
    mycc.max_cycle = CC_MAX_CYCLE
    if (mycc.nocc, mycc.nmo) != (6, 46):
        raise RuntimeError("Expected six occupied and forty virtual spatial orbitals.")
    e_corr, t1, t2 = mycc.kernel()
    timers["kccsd"] = perf_counter() - start
    if not mycc.converged:
        raise RuntimeError("KCCSD did not converge; not starting the triples correction.")
    e_corr = float(e_corr)
    e_ccsd = e_hf + e_corr

    # 3. Rebuild the same integral blocks from the converged orbitals, as in job 74918.
    start = perf_counter()
    eris = mycc.ao2mo()
    timers["rebuild_eris"] = perf_counter() - start
    start = perf_counter()
    e_t = float(kccsd_t_rhf.kernel(mycc, eris, t1, t2, max_memory=TRIPLES_MAX_MEMORY_KW_MB))
    timers["triples_fast"] = perf_counter() - start
    result = {
        "krhf_converged": bool(hf.converged), "kccsd_converged": bool(mycc.converged),
        "occupied_count": int(mycc.nocc), "virtual_count": int(mycc.nmo - mycc.nocc),
        "kccsd_solver": type(mycc).__module__, "kccsd_conv_tol_Ha": mycc.conv_tol,
        "kccsd_conv_tol_normt": mycc.conv_tol_normt, "kccsd_keep_exxdiv": mycc.keep_exxdiv,
        "kccsd_effective_memory_hint_MB": mycc.max_memory,
        "auxiliary_basis_function_count": int(hf.with_df.auxcell.nao_nr()),
        "triples_eris_source": "mycc.ao2mo()", "triples_solver": kccsd_t_rhf.__name__,
        "energy_unit": "Ha per primitive cell", "krhf_total_Ha_per_cell": e_hf,
        "kccsd_correlation_Ha_per_cell": e_corr, "kccsd_total_Ha_per_cell": e_ccsd,
        "triples_correction_Ha_per_cell": e_t, "kccsd_t_total_Ha_per_cell": e_ccsd + e_t,
        "wall_seconds": timers,
    }
    if slow_check:  # optional implementation cross-check, not a different physical approximation
        start = perf_counter()
        e_slow = float(kccsd_t_rhf_slow.kernel(mycc, eris, t1, t2, max_memory=TRIPLES_MAX_MEMORY_KW_MB))
        timers["triples_slow"] = perf_counter() - start
        result["triples_slow_correction_Ha_per_cell"] = e_slow
        result["triples_fast_slow_abs_diff_Ha_per_cell"] = abs(e_t - e_slow)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--memory-mb", type=int, default=32000, help="PySCF scheduling hint, not a process memory limit.")
    parser.add_argument("--output", type=Path, default=Path("diamond_gamma_kccsd_t.json"))
    parser.add_argument("--slow-check", action="store_true", help="Also run the reference triples implementation, as job 74918 did.")
    parser.add_argument("--inspect", action="store_true", help="Show inputs without solving HF or CC; write no JSON file.")
    args = parser.parse_args()
    if args.threads < 1 or args.memory_mb < 1:
        parser.error("--threads and --memory-mb must be positive")
    if pyscf.__version__ != PYSCF_VERSION:
        parser.error(f"requires PySCF {PYSCF_VERSION}; found {pyscf.__version__} at {pyscf.__file__}")
    if not args.inspect and (args.output.exists() or not args.output.parent.is_dir()):
        parser.error("--output must be a new file in an existing directory")
    lib.num_threads(args.threads)
    cell, hf = prepare(args.memory_mb)
    if (cell.nao, cell.nelectron) != (46, 12):
        raise RuntimeError("Unexpected diamond basis or electron count.")
    result = {"mode": "inspect" if args.inspect else "run", "inputs": settings(cell, hf, args.slow_check)}
    if not args.inspect:
        # PySCF 2.11.0 can reuse ./tmp_t3_eris.h5 based on its completion flag.
        # Isolate each run so a cache from a different calculation cannot be reused.
        output = args.output.absolute()
        previous = Path.cwd()
        with TemporaryDirectory(prefix=".diamond-pyscf-", dir=output.parent) as scratch:
            os.chdir(scratch)
            try:
                result["results"] = calculate(hf, args.slow_check)
            finally:
                os.chdir(previous)
    text = json.dumps(result, indent=2, allow_nan=False)
    if not args.inspect:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
