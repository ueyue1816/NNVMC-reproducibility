# Reproducibility materials for Cost-Effective Hybrid Hartree–Fock and Neural Network Wavefunctions for Periodic Quantum Monte Carlo

This companion is an NN-VMC extension snapshot of the third-party PyQMC package. The software tree derives from the dated `pyqmc-best-20260817-v1.zip` snapshot of WagnerGroup/PyQMC (MIT licence, upstream author and maintainer credits retained; see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)), and both the distribution name and the import name stay `pyqmc` so that the package metadata, the licence notices and the manuscript statement that this work *extends PyQMC* remain consistent. The published release is the tag `v1.0.1` of <https://github.com/ueyue1816/NNVMC-reproducibility>; the earlier tag `v1.0.0` is kept as a frozen checkpoint of the same materials before the naming clarification. Contents: a dated PyQMC-derived software snapshot, two PySCF reference scripts, 31 byte-preserved variational Monte Carlo (VMC) trajectory tables, selected run metadata, and two processed diagnostic tables.

This release contains the materials listed below; it does not claim that the full historical training code or environment is included. The bilingual manuscript, third-party LaTeX styles, figure images, and historical plotting scripts are not part of this release; see [EXCLUDED.md](EXCLUDED.md). The repository URL, fixed tag, and manuscript availability statements are authoritative only after the maintainer has verified the remote commit and tag.

## Start here

From the repository root, Python 3.10 or newer is sufficient for the data checks (no third-party packages):

```bash
python -B scripts/verify_checksums.py
python -B scripts/summarize_results.py
```

The first command checks the 31 indexed raw tables. The second counts finite and non-finite values in the original, unclipped `energy` column; it does not reproduce the paper's energy estimates or plots. On Linux, `sha256sum -c checksums/SHA256SUMS` verifies the complete distributed file list. See [data/README.md](data/README.md) for file and run mappings, units, and coverage gaps.

## Install the software snapshot

Use a clean Python environment on a platform supported by PySCF, such as Linux or WSL2. From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-reference.txt
python -m pip install ./software/pyqmc
python -c "import pyqmc; print(pyqmc.__version__, pyqmc.__file__)"
```

`software/pyqmc/pyproject.toml` defines the Flit build and includes the MIT license, Apache-2.0 license and PySCF notice in the installation package. The original `software/pyqmc/setup.py` is retained as a legacy entry point; do not run `setup.py install` or install a different PyQMC from the package index for this snapshot. The commands use the package's declared base dependencies. Optional JAX, accelerator, and training dependencies are not locked or validated by this recipe. The import check alone is not a calculation or a training reproduction. Inspect [the software's README](software/pyqmc/README.md) and [the snapshot notices](THIRD-PARTY-NOTICES.md) before reuse.

## Inspect the reference inputs

With PySCF 2.11.0 installed, run:

```bash
python -B reference/h2_gamma_fci/h2_gamma_fci.py --inspect --threads 1
python -B reference/diamond_gamma_kccsd_t/diamond_gamma_kccsd_t.py --inspect --slow-check --threads 1
```

These commands inspect inputs only. The second does not run the slow triples calculation in inspect mode. See [reference/README.md](reference/README.md) for isolated setups, actual calculation commands, and the distinction between the finite-space reference values and variational bounds.

## Materials and provenance

| Directory | Contents |
|---|---|
| `software/pyqmc/` | Dated PyQMC-derived snapshot: source, build configuration, tests and documentation, with the changes listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). |
| `reference/` | Hydrogen Γ-point (zero wave vector) full configuration interaction and diamond Γ-point coupled-cluster calculations with singles, doubles and perturbative triples, plus sanitized historical records. |
| `data/raw-trajectories/` | 31 archived CSV paths under five groups; the manifest maps them to the original ZIP members without machine paths. Two paths describe the same diamond run. |
| `data/metadata/` | Selected structured and sanitized run records, not scripts, scheduler launchers, or checkpoints. |
| `data/figure-source/` | Two historical processed diagnostic tables; not a complete set of sources for the manuscript figures. |
| `scripts/` | Standard-library tools for raw-table integrity and coverage summaries. |
| `checksums/` | Source archive hashes and the SHA-256 manifest of the distributed candidate files. |

The source archives are listed for provenance only; they are not nested in this distribution:

| Source archive | SHA-256 |
|---|---|
| `pyqmc-best-20260817-v1.zip` | `8fd7ac486509d8b643fc5fe95615561d733b235784802a3e41a047c9d10f3604` |
| `NNVMC_PySCF_reference_20261128.zip` | `c7135bd6f007109b2f911a2facf62bb9435bb04c62d44c577c7c0421bf9227ff` |
| `source-data-20261113.zip` | `1c726433347d580b6874101faacd32f4b5c3b718874930df85a105ca7b448ca5` |

## Licenses and citation

- The PyQMC snapshot retains the upstream MIT license. The PySCF-derived routine already present in two snapshot modules retains its Apache-2.0 attribution and terms; see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). No separate copy of the PySCF package is distributed.
- The covered research data are identified in [LICENSE-DATA-CC-BY-4.0](LICENSE-DATA-CC-BY-4.0). This data license does not apply to code or third-party components. No additional reuse license for the author-supplied reference scripts is stated in this candidate.
- [CITATION.cff](CITATION.cff) records the companion's citation metadata. Cite the associated manuscript once a bibliographic record exists, and credit PyQMC and PySCF separately where applicable.
