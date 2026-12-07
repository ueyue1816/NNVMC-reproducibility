# Third-party notices and software snapshot changes

## PyQMC

`software/pyqmc/` is derived from the dated `pyqmc-best-20260817-v1.zip` snapshot, not the complete historical training tree. Its [original MIT notice](software/pyqmc/LICENSE) is retained. For provenance, see the source archive SHA-256 in `checksums/SOURCE_ARCHIVES.sha256` and the file hashes in `checksums/SHA256SUMS`.

The candidate excludes the source archive's local delivery manifests and two cluster-specific project notes. In six test files it replaces the private import path with the path to the bundled snapshot relative to the test file. Notebook outputs were cleared. The benchmark configuration's comments and trailing comma were removed for strict JSON parsing, and host details were redacted from the historical repair log. The missing source attribution next to the duplicate `_estimate_rcut` was restored without changing its implementation. The Flit build now explicitly includes both license files and the PySCF notice; the legacy `setup.py` is unchanged. These packaging changes do not establish that this snapshot reproduces historical training.

## PySCF-derived code already in the PyQMC snapshot

The `_estimate_rcut` definitions in `software/pyqmc/pyqmc/wf/numba/pbcgto.py` and `software/pyqmc/pyqmc/wf/orbitals.py` contain the same adapted routine. The notice in the source snapshot credits the PySCF Developers (Copyright 2014–2020) and Qiming Sun and records the adaptation to accept an explicit precision argument. The notice is retained in the first file and reproduced beside the matching function in the second file. Those portions are subject to Apache License 2.0, not the data license.

- [Full Apache License 2.0 text](software/pyqmc/LICENSE-PYSCF-APACHE-2.0), matching the license in the source-data archive and the PySCF 2.11.0 distribution.
- [PySCF 2.11.0 NOTICE](software/pyqmc/NOTICE-PYSCF-2.11.0), supplied for attribution. Version 2.11.0 is the dependency for the reference scripts; it is not evidence that the original cutoff-routine adaptation came from that exact release.

The PySCF package itself is installed separately from its upstream distribution. No standalone PySCF source tree or template/font license is included here.
