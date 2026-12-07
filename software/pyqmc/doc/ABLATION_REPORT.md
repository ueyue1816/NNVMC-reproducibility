# Optimization-group Ablation Report

## Result

The phase-covariant runtime-k ansatz was trained with identical x64, per-k,
random-schedule controls for seeds 41/42/43. Only the frozen parameter group
changed.

| Mode | Seed | k0 (Ha) | k3 (Ha) | Gap (Ha) | Corrected gap SE (Ha) | ESS k0/k3 |
|---|---:|---:|---:|---:|---:|---:|
| Jastrow-only | 41 | -75.2149 | -76.2603 | +1.0453 | 0.1638 | 145/94 |
| Jastrow-only | 42 | -74.9870 | -76.5093 | +1.5223 | 0.1595 | 125/129 |
| Jastrow-only | 43 | -75.1186 | -76.3017 | +1.1831 | 0.1841 | 116/89 |
| NN-only | 41 | -73.3973 | -73.8497 | +0.4523 | 0.3491 | 93/91 |
| NN-only | 42 | -73.3806 | -73.9880 | +0.6074 | 0.2975 | 128/113 |
| NN-only | 43 | -74.4880 | -74.7311 | +0.2432 | 0.2479 | 101/113 |

Previous phase-fixed joint NN+Jastrow results were gaps `-3.45`, `+1.08`, and
`-1.05 Ha` for seeds 41/42/43.

## Interpretation

- Jastrow-only reproduces the frozen-HF gap scale (`~1.06 Ha`) with the smallest
  seed spread. This is the stable baseline for the current phase-covariant ansatz.
- NN-only has a relatively stable small gap but its absolute energies are high;
  the NN does not independently recover the full correlation energy.
- Joint NN+Jastrow obtains lower energies in some runs but has strong seed
  dependence and sign-changing k0/k3 gap. This supports parameter-group
  competition/optimization-path instability as the remaining training issue.
- Every row still has ESS below the 200 screening target. These numbers are
  diagnostic evidence, not publication-grade final uncertainties.

## Decision

Do not promote the joint checkpoint to final physics. Use Jastrow-only as the
stable reference and next test staged joint optimization: first stabilize the
Jastrow, then enable NN/backflow with a smaller learning rate and compare against
the fixed Jastrow-only checkpoint. Keep NN-only as an expressivity control.
