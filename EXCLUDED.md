# Excluded materials

This candidate deliberately omits:

- Credentials, full internal paths, cluster addresses, node names, environment files, scheduler launchers, private run scripts, and raw source cards with host paths.
- Checkpoints, caches, integral intermediates, internal run databases and the complete historical training tree.
- The standalone PySCF source package (the adapted routine already in the PyQMC snapshot is identified in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)).
- The original companion ZIPs as nested archives. The 31 raw CSV paths are individually preserved and indexed.
- Historical analysis scripts that depended on undistributed paths or inputs, instead of presenting them as runnable public workflows.
- The bilingual manuscript source, LaTeX template, and standalone manuscript/figure images or PDFs, pending separate review of redistribution permissions. Only the two listed processed tables are included as figure-related source data.

The preserved archive files and reference scripts do not establish complete historical training or figure reproducibility. A later release may expand the scope after a separate provenance and permissions review.
