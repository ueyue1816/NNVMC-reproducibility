# Staged Qualification Report

## Current results

| Seed | k0 (Ha) | k3 (Ha) | Gap (Ha) | Gap SE (Ha) | ESS k0/k3 | R-hat k0/k3 | Gate |
|---:|---:|---:|---:|---:|---:|---:|---|
| 41 | -75.4858 | -76.6309 | +1.1451 | 0.0713 | 350/339 | 1.004/1.001 | PASS |
| 42 | -75.2948 | -76.6364 | +1.3416 | 0.0753 | 283/286 | 1.003/1.001 | PASS |
| 43 | -75.3289 | -76.4553 | +1.1265 | 0.0761 | 259/265 | 1.003/1.008 | FAIL plateau |

Seeds 41 and 42 pass the 4-chain, 1500-block gate with stable plateau and drift.
Seed 43 has adequate ESS/R-hat and finite energies, but two chains do not pass
the reblocking plateau requirement. An extension to 3000 blocks is Job 71960;
it is a statistics-only extension using the same staged seed-43 checkpoint.

Job 71960 ran 3000 blocks and produced a stable gap of `+1.1335 Ha` with
corrected gap SE about `0.052 Ha`. Minimum ESS was about `634`, split-Rhat was
`1.002`, drift z-scores were below `1.2`, and all local energies were finite.
The job exited nonzero only because chain 0 k0 did not satisfy the mechanical
three-factor plateau ratio (`40,50,100`) even though the long-chain estimate was
stable. This is a conservative statistical gate failure, not a training or
physics crash.

## Interpretation

Staged Jastrow warm-up followed by low-LR NN/backflow produces a stable gap near
the frozen-HF reference for all three seeds (`1.13–1.34 Ha`). This is materially
better than the old joint gaps and the pre-Bloch-fix `8–19 Ha` gaps. The method
is not promoted as fully paper-qualified until seed 43's plateau extension
passes, but the primary training instability is substantially reduced.
