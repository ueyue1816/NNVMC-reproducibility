# Data notes

`raw-trajectories/` contains 31 CSV archive entries, each copied byte for byte. In [manifest.csv](manifest.csv), `source_archive_path` is a member name relative to the root of `source-data-20261113.zip`, **not** a filesystem path from the original run. `bytes`, `rows` (header excluded), and `sha256` refer to the public CSV. The [source archive hash](../checksums/SOURCE_ARCHIVES.sha256) identifies the original ZIP; that ZIP is not included here.

## Coverage and pointers

Use the named group and run ID in `manifest.csv` to find the CSV and its associated metadata.

| Group | Run IDs or roles | Coverage |
|---|---|---|
| `h2_gamma` | `job74288` (Jastrow only), `job74310` (network only), `job74311` (joint), `job74402` (staged) | Hydrogen Γ-point component diagnostics. These four entries share seed 7, as recorded in `metadata/h2_gamma/*/meta.json`; they are not the two separately seeded hydrogen runs in the manuscript. |
| `h2_kmesh` | `job78588-k000-g2` through `job78595-k111-g2`, plus `job78596-multik-ref-g2` | Eight single-wave-vector trajectories and one grouped multi-wave-vector comparison. The slots are indexed by wave vector, not independent repetitions of one state. |
| `diamond_gamma` | `T1`–`T5`, `D1`–`D2`, and `F1`–`F2` in the file names | Five seeds, two additional runs at the same seed, and two fixed-parameter evaluations. The seven training entries and the first fixed evaluation correspond to the comparison set described in the manuscript. |
| `diamond_ablation` | `A1`–`A4`, `S1`–`S2` in the file names | All frozen, Jastrow only, network only, joint optimization, and two staged-release controls. `A4_job75824` and `T1_job75824` are two archive paths with the same bytes and describe the same run, not independent evidence. |
| `diamond_homolog` | `H1_job79467`, `H2_job79469`, `H3_job79475` | Short diagnostics for corresponding implementations, not full production trajectories or verification of an energy ordering. |

The original per-iteration CSVs for the hydrogen Γ-point runs with seeds 56 and 55 (the two bars labelled H1 and H2 and the two values in Supplementary Information S2) were not identified in the source archive. This release cannot reconstruct those two runs from raw trajectories; the four seed-7 diagnostics above are not substitutes. The lengths in `manifest.csv` are recorded CSV row counts, not a revision to the manuscript's declared statistical windows or training schedules.

The two historical tables in `figure-source/` are derived data. `读数-Gamma认证总览.csv` indexes diamond runs by `job` and records historical tail and full-series diagnostics; it is not the source of every value in the manuscript's tail-2,000 comparison. `g2-八槽-20261022/读数-八槽-g2.csv` indexes the hydrogen wave-vector diagnostics by `slot`; the archive provenance card documents the last 200 `energy` rows per single-wave-vector trajectory and the last 200 rows of the same slot in the grouped reference, with 39-row blocks. The `*_Ha` fields are in hartree, `*_mHa` in millihartree, and `z` is dimensionless. These are retained records, not newly recomputed statistics.

## Raw columns

The schemas differ by run group. All tables include `iter`, `energy`, `energy_clip`, `error`, `accept`, `ekin_min`, `ekin_max`, `dtheta_max`, and `tstep`. The wave-vector tables additionally include `k_idx`; the longer single-wave-vector schema instead records the energy components and additional optimizer diagnostics listed below.

| Field | Meaning |
|---|---|
| `iter` | Recorded iteration index. |
| `energy`, `energy_clip` | Unclipped and clipped estimates of the per-iteration mean local energy, respectively (hartree for the simulated cell). Use `energy` to audit the unclipped trajectory. |
| `error`, `accept` | Recorded per-iteration energy-error estimate (hartree; not the paper's tail-window block standard error) and acceptance fraction. |
| `ekin_min`, `ekin_max` | Recorded minimum and maximum of finite local kinetic energies at the iteration (hartree). |
| `ke_mean`, `ee_mean`, `ei_mean`, `ii_mean`, `ecp_mean` | Recorded mean kinetic, electron–electron, electron–ion, ion–ion, and effective-core-potential energy components (hartree). |
| `lr`, `tstep` | Recorded learning rate and Monte Carlo proposal time-step setting. |
| `n_frozen`, `unfreeze_step`, `revert_alarm`, `det_frozen` | Recorded frozen-component count and release, rollback, or determinant-freeze diagnostics; use the metadata for the associated configuration. |
| `dtheta_max`, `dtheta_max_det` | Recorded maximum parameter-update diagnostics, the latter for the determinant component. |
| `frac_finite` | Recorded fraction of walkers with finite values; not the fraction of CSV rows reported by the summary script. |
| `k_idx` | Recorded active wave-vector slot index. See the matching group metadata; do not treat all single- and multi-wave-vector indices as interchangeable without checking the configuration. |

`metadata/` contains selected JSON records. Hosts and full internal paths are redacted, and reported settings, values and hashes describe the historical runs, not the published software tree or a reconstructed local environment. To check the published data, run `python -B scripts/verify_checksums.py` from the repository root.
