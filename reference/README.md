# PySCF reference calculations

This directory contains the two portable reference entry points used to document the comparison values in the manuscript:

- `h2_gamma_fci/h2_gamma_fci.py`: H₂ at the Γ point in a finite cc-pVQZ orbital space, using periodic-cell integrals and the PySCF FCI solver.
- `diamond_gamma_kccsd_t/diamond_gamma_kccsd_t.py`: diamond at the Γ point in the stated cc-pVDZ orbital space, using KRHF, KCCSD and the non-iterative perturbative triples correction.
- `requirements.txt`: exact reference requirement, currently `pyscf==2.11.0`.
- `results/`: sanitized historical records used for comparison and provenance. They are not new calculations. `diamond_job_74918.txt` is an archived accounting excerpt. The historical diamond JSON is retained as a record, including its legacy `a0_angstrom` field; for the actual lattice input use the portable script's geometry and `--inspect` output.

## Environment and inspection

The following commands create an isolated Python environment and inspect the settings without solving either electronic-structure problem:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r reference/requirements.txt
mkdir -p runs/scratch
export PYSCF_TMPDIR="$PWD/runs/scratch"
export PYSCF_CONFIG_FILE="$PWD/runs/empty_pyscf_config.py"
touch "$PYSCF_CONFIG_FILE"

python reference/h2_gamma_fci/h2_gamma_fci.py --inspect
python reference/diamond_gamma_kccsd_t/diamond_gamma_kccsd_t.py --inspect --slow-check
```

The inspection mode checks the PySCF version and writes no result JSON. A full run can be requested explicitly with a new output path:

```bash
OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 \
  python reference/h2_gamma_fci/h2_gamma_fci.py --threads 6 \
  --output runs/h2_gamma_fci.json

OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 \
  python reference/diamond_gamma_kccsd_t/diamond_gamma_kccsd_t.py \
  --threads 16 --memory-mb 32000 --slow-check \
  --output runs/diamond_gamma_kccsd_t.json
```

The full runs can require substantial memory and time. Thread counts may be adjusted for available hardware, but a changed environment can change runtimes and the last reported digits. The scripts refuse to overwrite an existing output file and isolate the diamond integral cache in a temporary directory.

## Scope and interpretation

These scripts preserve the calculation model and parameter choices needed to inspect the manuscript comparison values. They do not reproduce the complete historical training workflow. The H₂ result is a finite-basis, finite-orbital-space FCI value; it is not a complete-basis or continuous-space bound. The diamond `(T)` result is a non-iterative perturbative triples correction and is not an iterative CCSDT calculation. Coupled-cluster total energies are comparison references, not variational upper bounds.

The historical JSON and text records under `results/` are sanitized excerpts. They are included to connect the reference scripts to the reported values, not as an assertion that the original machine, scheduler environment, or all dependency build details can be reconstructed.
