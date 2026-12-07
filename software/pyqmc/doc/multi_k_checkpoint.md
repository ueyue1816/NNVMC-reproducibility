# Multi-k sampler state and checkpointing

`folx_vmc_train_multi_k` keeps the historical shared-walker algorithm by
default. Per-k walker state and persistence are explicit because changing the
sampler state policy changes the optimization trajectory.

## Fresh per-k run with checkpoints

```python
fingerprint = {
    "system": "diamond-all-electron",
    "atoms": [["C", [0.0, 0.0, 0.0]], ...],
    "lattice_bohr": lattice.tolist(),
    "kpts_bohr_inv": kpts.tolist(),
    "ansatz": "runtime-kidx-backflow-v1",
    "ewald": {"kind": "3d", "nlatvec": 1},
    "code": "your-release-or-commit-id",
}

params, history, state = folx_vmc_train_multi_k(
    log_psi,
    params,
    ewald_list,
    coords0,
    n_kpts=len(kpts),
    n_iter=500,
    state_policy="per_k",
    return_state=True,
    checkpoint_dir="checkpoints",
    checkpoint_every=100,
    model_fingerprint=fingerprint,
)
```

The fingerprint is caller-owned and must contain enough canonical, JSON-safe
information to distinguish the physical problem and wavefunction closure. At a
minimum include atoms/electron treatment, lattice, ordered k-points, ansatz and
code identity, precision policy, and Ewald/Hamiltonian frame.

## Resume

```python
params, history, state = folx_vmc_train_multi_k(
    rebuilt_log_psi,
    parameter_template,
    rebuilt_ewald_list,
    coords0,  # validated only for fresh runs; walkers come from the checkpoint
    n_kpts=len(kpts),
    n_iter=200,  # additional iterations
    state_policy="per_k",
    return_state=True,
    resume_from="checkpoints/multi_k_checkpoint_00000500.npz",
    model_fingerprint=fingerprint,
)
```

Resume requires the same optimizer/training configuration and exact model
fingerprint. Parameters and Optax state are reconstructed against caller-built
templates, so incompatible pytree paths, shapes, or dtypes fail before training.

## Saved state

The versioned NPZ contains only numeric arrays and JSON metadata and is loaded
with `allow_pickle=False`. It stores:

- wavefunction parameters and Optax state;
- per-k walker coordinates and JAX PRNG keys;
- per-k timestep and adaptation-window state;
- completed global iteration;
- k-schedule kind, weights, and NumPy RNG state;
- normalized training configuration and model fingerprint.

Files are written through a same-directory temporary file and atomically
replaced. Existing checkpoint names are not overwritten unless
`overwrite_checkpoints=True` is explicitly passed. A final checkpoint is saved
when the run ends between regular checkpoint intervals.

## Guarantees and limits

- Focused tests prove exact random and round-robin continuation in the same
  software environment.
- Bitwise continuation across JAX/Optax/FOLX or backend changes is not promised.
- A checkpoint proves optimization-state continuity, not physical correctness,
  equilibration, or publication-level uncertainty.
- Runtime multi-k ECP/pseudopotential training remains unsupported.
