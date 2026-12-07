# Final Validation Campaign Report

## Executive verdict

- Software integration, checkpoint v3, and real random/round-robin resume pass.
- x64 eliminates the strict nonfinite kinetic failures seen in the A1-A6
  float32 fixed evaluations.
- No trained multi-k checkpoint qualifies for final publication long chains.
  The k0/k3 gap remains large under shared and per-k sampler policies and varies
  substantially with training seed.
- A8 2D completes but does not meet the ESS gate; it is paused as requested.
- Runtime multi-k ECP (A9) was not run.
- Deterministic twist covariance initially failed only for the trained
  non-Gamma backflow readout (`max |ratio|-1=0.674` at k3), while zero-readout
  controls passed. Applying the same Bloch phase to the periodic backflow
  correction fixed the test; Job 71785 passed at x64.

## Job disposition

| Branch | Jobs | Contract status | Statistical/physics status |
|---|---|---|---|
| A1-A6 float32 | 71712-71717 | training completed; strict evaluator captured nonfinite kinetic | fail; retained evidence |
| A1-A6 x64 rerun | 71757-71762 | completed, no strict nonfinite | R-hat good; none passed all ESS/plateau/drift gates |
| A7 CPU/GPU x64 | 71718/71719 and 71765/71766 | both probes completed | strict max parity fails; shared-MO max kinetic delta 0.007324 Ha |
| A8 isolated 2D | 71721 | completed, finite, R-hat 1.0054 | ESS 179.1 < 200; paused |
| B1/B2 training | 71722-71728 | all completed | large seed-dependent k0/k3 gaps remain |
| B6 resume | 71763/71764 reruns | exact trace and parameter checksum match | pass |
| C1 frozen HF | 71731 | all 8 k complete | only 2/8 k passed full screening gate |
| C2 fresh per-k | 71732-71734 | all 8 k complete for 3 seeds | 1/8, 2/8, 2/8 k passed; no checkpoint promoted |
| C3 policy controls | 71735-71738 | k0/k3 complete | 0/2, 0/2, 1/2, 0/2 passed |
| C4 float32/x64 | 71739/71740 and 71768/71769 | probes completed | shared-MO max kinetic delta 1.545 Ha; fail |

## x64 A long-chain summaries

| Case | k | Energy (Ha) | IAT-corrected SE (Ha) | min ESS | R-hat | Gate |
|---|---:|---:|---:|---:|---:|---|
| A1 AE RHF Gamma | 0 | -62.8230 | 1.0268 | 190.3 | 1.0100 | fail ESS/plateau |
| A2 AE UHF Gamma | 0 | -57.9588 | 1.6695 | 90.3 | 1.0056 | fail ESS/plateau |
| A3 ccECP RHF Gamma | 0 | -10.13016 | 0.00385 | 395.8 | 1.0005 | fail plateau only |
| A4 shared random | 0 / 3 | -71.3832 / -79.9900 | 0.0876 / 0.0948 | 133.9 / 95.2 | 1.0065 / 1.0024 | fail |
| A5 per-k random | 0 / 3 | -70.3955 / -80.0855 | 0.1199 / 0.0870 | 50.0 / 169.8 | 1.0067 / 1.0029 | fail; one k0 drift z>2 |
| A6 per-k round-robin | 0 / 3 | -71.0278 / -80.2354 | 0.1082 / 0.0875 | 115.8 / 152.5 | 1.0081 / 1.0007 | fail |

All x64 chains are finite. Failure here means statistical qualification, not a
software crash.

## Multi-k gap result

Current-code frozen HF C1 gives k0-k3 approximately 1.063 Ha. Trained
checkpoints remain much larger:

- A4 shared/random: 8.607 Ha
- A5 per-k/random: 9.690 Ha
- A6 per-k/round-robin: 9.208 Ha
- C2 fresh per-k seeds 41/42/43: 10.639 / 19.393 / 16.693 Ha
- C3 policy controls: 9.781 to 22.937 Ha

The repaired per-k sampler state is necessary infrastructure but is not a
sufficient physics fix. The systematic k0 training imbalance persists across
sampler policy, schedule, fresh initialization, and training seed.

## Seed interpretation

- Model seed changes the initial neural/Jastrow parameters.
- Walker seed changes starting configurations.
- Training seed drives MCMC and random-k scheduling.
- Evaluation chain seeds measure fixed-parameter MCMC uncertainty.

Paired shared/per-k seeds isolate sampler policy. The broad spread among fresh
seeds shows optimization-path uncertainty well beyond long-chain statistical
error, so reporting a single trained checkpoint would be selection-biased.

## Numerical precision result

- Float32 A long chains encountered strict kinetic nonfinite values while all
  potential components remained finite.
- x64 A reruns remained finite.
- C4 shared-MO float32/x64 comparison still differs by up to 1.545 Ha in
  kinetic energy on fixed coordinates.

Production training may remain float32 for throughput, but final evaluation must
be x64. The C4 result also motivates examining float32 training gradients near
nodes before treating trained parameters as physically reliable.

## Promotion decision

No B1/B2 checkpoint is promoted to the final D publication chain. Extending
these same chains would reduce MCMC error but would not resolve the 9-23 Ha
training-seed/policy gap. The next discriminating work must target the k0
optimization objective or ansatz/phase behavior, not merely add samples.

## Twist-covariance diagnosis and fix

The original assembly `phi_k = mos_k + bf_periodic` was not generally Bloch
covariant: the HF orbital transformed as `exp(i*k.L)` while the periodic NN
correction did not. The fix in `pyqmc/wf/jax/backflow.py` multiplies the
backflow correction by `exp(i*k.r)` before orbital addition. The deterministic
audit covers k0/k3, all three lattice vectors, initial zero-readout, full
checkpoint, and zero-readout checkpoint ablations. Job 71784 records the
failure and Job 71785 records the pass.

## Optimization-group ablation

Jastrow-only phase-fixed gaps for seeds 41/42/43 are `1.045`, `1.522`, and
`1.183 Ha`, close to the frozen-HF `~1.063 Ha` scale. NN-only gaps are `0.452`,
`0.607`, and `0.243 Ha`, but absolute energies remain high. Previous joint gaps
were `-3.45`, `+1.08`, and `-1.05 Ha`. All rows remain below the ESS gate, so
this is diagnostic ablation evidence, not final statistics. Joint NN/Jastrow
competition is now the leading remaining optimization issue.

## Phase-fixed retraining and fixed evaluation

Fresh x64 per-k/random training after the Bloch-covariant backflow fix completed
for seeds 41/42/43 (Jobs 71787-71789). The training-tail k0-k3 gaps changed from
the pre-fix `+10` to `+19 Ha` range to `-2.80`, `+0.71`, and `-2.11 Ha`.

The dependent x64 fixed-parameter evaluations (Jobs 71821-71823) gave:

| Seed | k0 (Ha) | k3 (Ha) | k0-k3 gap (Ha) | corrected gap SE (Ha) |
|---:|---:|---:|---:|---:|
| 41 | -80.7243 | -77.2790 | -3.4453 | 0.2073 |
| 42 | -75.7529 | -76.8287 | +1.0758 | 0.1584 |
| 43 | -77.9471 | -76.8934 | -1.0537 | 0.2344 |

Seed 42 now agrees with the current frozen-HF twist gap magnitude (~1.06 Ha).
Seeds 41 and 43 no longer show the old systematic positive 10-19 Ha gap, but
remain seed-dependent and one reverses sign. All R-hat values are near one, yet
minimum chain ESS is below 200 for every k; no row passes the full statistical
screening gate. The phase fix removes the dominant systematic twist violation,
but additional optimization ablations and longer chains are required before a
seed-independent physics result can be claimed.
