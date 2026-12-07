# PyQMC Repair Log - 2026-08-17

This log records software changes and their executable evidence. Test completion
does not by itself prove physical correctness or publication-level convergence.

## Multi-k sampler diagnosis

- Jobs 71607/71608 are excluded: a diagnostic-script bug zeroed every gradient,
  and all parameter snapshots were identical.
- Corrected jobs 71662/71663 completed 500 updates per k point on separate H100
  nodes. The shared-state arm diverged late while the per-k arm did not show the
  same failure. One paired seed is evidence of risk, not proof of a physics fix.
- Per-k state remains explicit and opt-in through `state_policy="per_k"`.

## Checkpoint/resume repair

- Added versioned, atomic, pickle-free NPZ checkpoints for multi-k training.
- Saved state includes parameters, Optax state, per-k walkers and PRNG keys,
  timesteps, adaptation windows, global iteration, schedule RNG, and normalized
  schedule weights.
- Random and round-robin schedules resume deterministically in focused tests.
- Added a caller-owned, JSON-safe model fingerprint to prevent same-shape
  checkpoints from resuming under a different cell, k mesh, ansatz, code identity,
  or Ewald frame.
- Checkpoint files reject silent overwrite by default and save a final state when
  the last iteration does not land on a periodic checkpoint boundary.
- No-overwrite publication uses an atomic hard-link operation, so concurrent
  jobs cannot race an `exists()` check and replace the same checkpoint. Parent
  directory metadata is fsynced after publication.
- `state_policy="shared"` remains the default legacy algorithm. Persistence APIs
  require explicit `state_policy="per_k"`, so enabling I/O cannot silently change
  the sampler policy.
- Extracted the pure v3 checkpoint codec and continuation-config helpers into
  `pyqmc/train/multi_k_checkpoint.py`. Runtime state construction remains in
  `folx_vmc.py`, and `save_multi_k_checkpoint` / `load_multi_k_checkpoint` are
  explicitly re-exported there to preserve the existing public import path.

## Reliability repairs

- Pytest discovery is limited to `tests/`; historical `testing/run_*` artifacts
  are no longer collected as software tests.
- Optional SHCI tests and their shared fixture skip when `pyscf.hci` is
  unavailable instead of aborting collection.
- Ewald2D ion-ion scalar extraction uses `.item()` with a one-value shape guard,
  avoiding NumPy array-to-scalar behavior that will become an error.
- Cartesian-basis and real-ECP-energy contracts use explicit exceptions instead
  of `assert`, so `python -O` cannot disable scientific input validation.
- Added an independent analytic complex-kinetic oracle using
  `psi=exp(c*x + q*x^2/2)`. Both the normal and runtime-`k_idx` folx paths match
  `-0.5*Re((d2 psi)/psi)`, including the phase-gradient contribution. The
  production kinetic formula therefore remains unchanged.
- Replaced ratio-based Cartesian GTO derivatives with division-free polynomial
  derivatives. Exact s/p/d electron-ion coalescence tests are finite and the
  value/gradient/Laplacian agree with JAX autodiff away from the center.
- Metropolis now fails loudly on non-finite current walker probabilities,
  rejects non-finite proposals without poisoning state, and compares acceptance
  in log space to avoid exponential overflow.
- Multi-k training reuses the per-walker kinetic values already computed by the
  loss for extrema diagnostics, eliminating a second full FOLX Laplacian pass
  per optimizer update. A call-count regression locks one kinetic evaluation
  per update.
- `sample_many.rolling_average` now accepts Python and NumPy scalar accumulator
  fields as well as arrays; Job 71684 exposed the prior `.shape` assumption in
  both overlap-sampling integration tests.

## Security review

- Checkpoint loading uses `allow_pickle=False`; malformed JSON/schema/type/shape
  PoCs were rejected.
- No eval/exec, shell-command injection, or pickle loading path was found in the
  software package.
- HDF5 readers assume trusted local files. Malicious HDF5 inputs can consume large
  memory, but this is a local denial-of-service precondition, not an RCE path.

## Test evidence

- Checkpoint focused gate: 12 passed.
- Latest checkpoint/JAX/backflow/kinetic focused gate: 28 passed, one intentional
  legacy-state deprecation warning.
- Analytic complex kinetic gate: 2 passed.
- Fast SLURM gate Job 71685: 133 passed, 2 skipped, 1 deselected.
- Integration Job 71684: 25 passed, 1 skipped, 2 sample-many failures; the
  shared scalar-accumulator root cause is fixed and selective rerun is Job 71686.
- Selective sample-many Job 71686: 2 passed.
- Real non-mocked multi-k GPU smoke Job 71691: production KRHF/backflow/FOLX/
  Metropolis/Ewald/Optax/checkpoint/resume chain completed three finite updates
  on gpu2 and resumed from iteration 2 to 3.
- Final full integration Job 71688: 27 passed, 1 skipped on <compute-node-redacted>.
- Latest-source real multi-k GPU smoke Job 71695: exit 0 on gpu2; finite
  `[k0, k1, k0]` updates and checkpoint/resume result exactly matched Job 71691.
- Deterministic twist-covariance Job 71784 initially found the trained k3
  backflow violated Bloch amplitude covariance (`max |ratio|-1=0.674`) while
  zero-readout controls passed. Applying the same `exp(i*k.r)` phase to the
  periodic backflow correction fixed it; Job 71785 passed all k0/k3/lattice-axis
  checks at x64. Existing trained checkpoints must be retrained after this fix.
- Phase-fixed x64 per-k retraining Jobs 71787-71789 completed for seeds 41/42/43.
  Their dependent fixed evaluations Jobs 71821-71823 reduced the old systematic
  positive 10-19 Ha k0-k3 gap to -3.45, +1.08, and -1.05 Ha. Seed 42 matches
  the frozen-HF gap magnitude, but all chains remain below the ESS>=200 screening
  target, so no checkpoint is yet a publication-grade result.
- Staged Jastrow warm-up followed by low-LR NN training Jobs 71902/71904/71906
  produced k0-k3 gaps near frozen-HF: `1.145`, `1.342`, and `1.127 Ha`.
  Qualification Jobs 71927/71928 passed ESS/Rhat/plateau for seeds 41/42; seed
  43 had adequate ESS/Rhat/drift but one conservative reblocking plateau failure.
  Job 71960 extended seed 43 to 3000 blocks, reaching ESS above 600 and gap
  `1.1335 Ha`, but the mechanical plateau rule still marked one chain false.
  Staged optimization is the strongest current candidate, not yet an automatic
  publication claim for all seeds.
- Final latest-source fast CPU gate Job 71694: 144 passed, 2 skipped,
  1 deselected on <compute-node-redacted>.
- Clean collection: 129 of 137 tests collected, 8 deselected, no collection errors.
- Job 71680 reached 100 passing tests but exposed two optional-HCI fixture setup
  errors; both now skip correctly. Latest fast gate is Job 71683. Full
  integration/non-slow Job 71679 remains tracked separately.

## Release completion

- Goal/constraint, QA, code-quality, security, and context review lanes reached
  PASS after the blocking findings were fixed.
- Final fast, integration, selective regression, and real GPU multi-k gates are
  recorded above.
- Software-only delivery created at
  `my_code/DLpyqmc/releases/pyqmc-best-20260817-v1` with a verified SHA-256
  manifest.
