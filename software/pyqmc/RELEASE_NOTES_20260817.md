# AI4S PyQMC Software Release Notes - 2026-08-17

## Scope

This source release contains the repaired PyQMC software package, tests,
documentation, and project metadata. It does not include run directories,
SLURM scripts, logs, checkpoints, HDF5 results, caches, or Git metadata.

## Main changes

- Explicit multi-k sampler policy: legacy shared state remains the default;
  independent per-k walkers/RNG/timestep state is opt-in.
- Version 3 pickle-free multi-k checkpoints with complete optimizer and sampler
  continuation, model fingerprint validation, atomic no-clobber publication,
  overwrite protection, and final checkpoint support.
- Deterministic random and round-robin resume tests, including adaptation-window
  and schedule boundaries.
- Division-free Cartesian GTO derivatives that remain finite at exact
  electron-ion coalescence and match autodiff away from centers.
- Nonfinite-safe, log-space Metropolis acceptance.
- Analytic complex-kinetic regression for both normal and runtime-k paths.
- One FOLX kinetic evaluation per multi-k optimizer update instead of a duplicate
  diagnostics pass.
- Runtime-k backflow now attaches the required `exp(i*k.r)` Bloch phase to the
  periodic NN orbital correction. A deterministic lattice-translation audit
  caught the previous non-Gamma amplitude-covariance failure and verifies the
  corrected twist sector.
- Test discovery, optional HCI dependency, Ewald2D scalar, complex test ratio,
  multiprocessing, and sample-many scalar-accumulator fixes.

## Validation evidence

- Focused latest-source gate: 72 passed.
- Checkpoint validation suite: 46 passed with one intentional legacy-state
  deprecation warning.
- Fast CPU SLURM gate Job 71689: 143 passed, 2 skipped, 1 deselected.
- Sample-many integration regression Job 71686: 2 passed.
- Real non-mocked multi-k GPU smoke Job 71691: completed on gpu2, finite energy,
  checkpoint written at iteration 2 and resumed to iteration 3.
- Final latest-source fast Job 71694: 144 passed, 2 skipped, 1 deselected.
- Full integration Job 71688: 27 passed, 1 skipped.
- Latest-source real multi-k GPU smoke Job 71695: completed with finite energies,
  checkpoint iteration 2, and successful resume to iteration 3.
- Twist-covariance failure/pass Jobs 71784/71785 and phase-fixed retraining/
  screening Jobs 71787-71789 and 71821-71823 are recorded in the campaign report.
- Staged Jastrow warm-up plus low-LR NN training produced gaps `1.145/1.342/1.127`
  Ha for seeds 41/42/43. Seeds 41/42 pass the current long-chain gate; seed 43
  has adequate ESS/Rhat/drift after extension but one conservative reblocking
  plateau remains unresolved.

## Known limitations

- Runtime multi-k ECP/pseudopotential training is unsupported. Use separately
  validated single-k jobs with `FolxECP`; do not treat the legacy twist wrapper
  as a validated production substitute.
- The per-k sampler policy is supported as infrastructure and showed a strong
  late-training stability signal in one paired A/B seed. Two additional paired
  seeds and long fixed-k IAT/reblocking evaluation are still required before
  claiming it resolves the diamond k0/k3 physics anomaly.
- Checkpoints guarantee continuation only when the caller supplies an accurate
  fingerprint and rebuilds the same physics model, dependency environment,
  backend, and precision policy.
- HDF5 readers assume trusted research inputs; maliciously oversized files can
  cause local resource exhaustion.
- A wheel was not built in the current environment because the optional build
  frontend/backend (`build`, `flit_core`) is unavailable. The verified artifact
  is a source delivery.

See `REPAIR_LOG_20260817.md` and `doc/multi_k_checkpoint.md` for details.
