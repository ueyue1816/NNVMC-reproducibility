"""Fast infrastructure tests for multi-k checkpoint and resume."""

import copy

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
optax = pytest.importorskip("optax")

from pyqmc.train import folx_vmc
from pyqmc.wf.jax import unified


MODEL_FINGERPRINT = {
    "cell": "mock-cubic-cell",
    "atoms": [["H", 0.0, 0.0, 0.0]],
    "lattice": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "kpts": [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]],
    "ansatz": "mock-multi-k",
    "code": "test-v1",
    "ewald_frame": "mock-3d",
}


class FakeEwald:
    jinvvec = None
    jlatvec = None

    @staticmethod
    def energy(coords):
        return (float(np.sum(coords) * 0.01),)


def _assert_tree_equal(left, right):
    left_leaves, left_def = jax.tree_util.tree_flatten(left)
    right_leaves, right_def = jax.tree_util.tree_flatten(right)
    assert left_def == right_def
    assert len(left_leaves) == len(right_leaves)
    for left_leaf, right_leaf in zip(left_leaves, right_leaves):
        np.testing.assert_array_equal(np.asarray(left_leaf), np.asarray(right_leaf))


def _training_config(**overrides):
    config = {
        "lr": 1e-2,
        "grad_clip": None,
        "adapt_tstep": True,
        "target_accept": 0.5,
        "adapt_every": 2,
        "adapt_damping": 0.5,
        "tstep_bounds": [1e-3, 5.0],
        "mcmc_steps": 1,
        "freeze": [],
        "state_policy": "per_k",
        "model_fingerprint": None,
    }
    config.update(overrides)
    return config


def _sample_state(params, opt_state):
    rng = np.random.default_rng(19)
    return {
        "version": np.int64(1),
        "n_kpts": np.int64(2),
        "coords": jnp.asarray(rng.normal(size=(2, 3, 1, 3)), dtype=jnp.float32),
        "keys": jax.random.split(jax.random.PRNGKey(7), 2),
        "tsteps": jnp.asarray([0.2, 0.3], dtype=jnp.float32),
        "adapt_window_sum": jnp.asarray([0.25, 0.5], dtype=jnp.float32),
        "adapt_window_count": jnp.asarray([1, 2], dtype=jnp.int32),
        "opt_state": opt_state,
        "iteration": np.int64(11),
        "config": _training_config(),
        "schedule": {
            "kind": "random",
            "weights": np.asarray([0.25, 0.75], dtype=np.float64),
            "rng_state": rng.bit_generator.state,
        },
    }


def _assert_split_history_equal(full_hist, first_hist, resumed_hist):
    for key, values in full_hist.items():
        if key == "per_k":
            continue
        np.testing.assert_array_equal(first_hist[key] + resumed_hist[key], values)


def test_checkpoint_roundtrip_uses_templates_and_no_pickle(tmp_path):
    params = {
        "det": {},
        "nn": {"weight": jnp.arange(6, dtype=jnp.float32).reshape(2, 3)},
        "jastrow": {"scale": jnp.asarray(0.5, dtype=jnp.float32)},
    }
    opt_state = optax.adam(1e-2).init(params)
    state = _sample_state(params, opt_state)
    state["config"] = _training_config(model_fingerprint=MODEL_FINGERPRINT)
    path = tmp_path / "checkpoint.npz"

    folx_vmc.save_multi_k_checkpoint(path, params, state)
    loaded_params, loaded_state = folx_vmc.load_multi_k_checkpoint(
        path, params_template=params, opt_state_template=opt_state,
        expected_config=_training_config(model_fingerprint=MODEL_FINGERPRINT))

    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype != object for key in archive.files)
        assert archive["caveat"].dtype.kind == "U"
    _assert_tree_equal(loaded_params, params)
    _assert_tree_equal(loaded_state["opt_state"], opt_state)
    for key in ("coords", "keys", "tsteps", "adapt_window_sum",
                "adapt_window_count"):
        np.testing.assert_array_equal(np.asarray(loaded_state[key]), np.asarray(state[key]))
    assert int(loaded_state["iteration"]) == 11
    assert loaded_state["schedule"]["rng_state"] == state["schedule"]["rng_state"]

    incompatible = copy.deepcopy(params)
    incompatible["nn"]["weight"] = jnp.zeros((3, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="metadata does not match template"):
        folx_vmc.load_multi_k_checkpoint(
            path, params_template=incompatible,
            opt_state_template=optax.adam(1e-2).init(incompatible),
            expected_config=_training_config(model_fingerprint=MODEL_FINGERPRINT))


def test_checkpoint_rejects_changed_config_and_invalid_state_dtypes(tmp_path):
    params = {"nn": {"weight": jnp.asarray(0.5, dtype=jnp.float32)}}
    opt_state = optax.adam(1e-2).init(params)
    state = _sample_state(params, opt_state)
    state["config"] = _training_config(model_fingerprint=MODEL_FINGERPRINT)
    path = tmp_path / "checkpoint.npz"
    folx_vmc.save_multi_k_checkpoint(path, params, state)

    with pytest.raises(ValueError, match="training config does not match"):
        folx_vmc.load_multi_k_checkpoint(
            path, params_template=params, opt_state_template=opt_state,
            expected_config=_training_config(
                lr=2e-2, model_fingerprint=MODEL_FINGERPRINT))

    bad_keys = copy.deepcopy(state)
    bad_keys["keys"] = np.asarray(state["keys"], dtype=np.int64)
    with pytest.raises(ValueError, match="keys.*uint32"):
        folx_vmc.save_multi_k_checkpoint(
            tmp_path / "bad-keys.npz", params, bad_keys)

    bad_counts = copy.deepcopy(state)
    bad_counts["adapt_window_count"] = np.asarray([1.0, 2.0], dtype=np.float32)
    with pytest.raises(ValueError, match="adapt_window_count.*integer"):
        folx_vmc.save_multi_k_checkpoint(
            tmp_path / "bad-counts.npz", params, bad_counts)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("coords", np.zeros((2, 0, 1, 3), dtype=np.float32), "coords.*non-empty"),
        ("coords", np.zeros((2, 3, 0, 3), dtype=np.float32), "coords.*non-empty"),
        ("coords", np.full((2, 3, 1, 3), np.nan, dtype=np.float32), "coords.*finite"),
        ("keys", np.zeros((2, 3), dtype=np.uint32), "keys.*shape"),
        ("tsteps", np.asarray([0.2, np.nan]), "tsteps.*finite"),
        ("adapt_window_sum", np.asarray([0.0, np.nan]), "adapt_window_sum.*finite"),
        ("adapt_window_count", np.asarray([0, -1]), "adapt_window_count.*non-negative"),
    ],
)
def test_checkpoint_writer_rejects_loader_invalid_arrays(
        tmp_path, field, value, match):
    params = {"nn": {"weight": jnp.asarray(0.5, dtype=jnp.float32)}}
    state = _sample_state(params, optax.adam(1e-2).init(params))
    state["config"] = _training_config(model_fingerprint=MODEL_FINGERPRINT)
    state[field] = value

    with pytest.raises(ValueError, match=match):
        folx_vmc.save_multi_k_checkpoint(
            tmp_path / f"bad-{field}.npz", params, state)


@pytest.mark.parametrize(
    "schedule",
    [
        {"kind": "random", "weights": np.asarray([0.5, 0.5])},
        {
            "kind": "invalid",
            "weights": np.asarray([0.5, 0.5]),
            "rng_state": np.random.default_rng(1).bit_generator.state,
        },
        {
            "kind": "random",
            "weights": np.asarray([0.2, 0.2]),
            "rng_state": np.random.default_rng(1).bit_generator.state,
        },
        {
            "kind": "random",
            "weights": np.asarray([0.5, np.nan]),
            "rng_state": np.random.default_rng(1).bit_generator.state,
        },
    ],
)
def test_checkpoint_writer_rejects_invalid_schedule(tmp_path, schedule):
    params = {"nn": {"weight": jnp.asarray(0.5, dtype=jnp.float32)}}
    state = _sample_state(params, optax.adam(1e-2).init(params))
    state["config"] = _training_config(model_fingerprint=MODEL_FINGERPRINT)
    state["schedule"] = schedule

    with pytest.raises(ValueError, match="schedule"):
        folx_vmc.save_multi_k_checkpoint(
            tmp_path / "bad-schedule.npz", params, state)


@pytest.fixture
def mocked_training(monkeypatch):
    def fake_local_kinetic(log_psi, has_extra_arg=False):
        assert has_extra_arg

        def local_kinetic(params, coords, k_idx):
            return jnp.sum(coords, axis=(1, 2)) + params["nn"]["weight"] + k_idx

        return local_kinetic

    def fake_loss(log_psi, local_kinetic, has_extra_arg=False,
                  return_local_kinetic=False):
        assert has_extra_arg

        def grad_fn(params, coords, e_pot, k_idx):
            e_kin = local_kinetic(params, coords, k_idx)
            energy = jnp.mean(e_kin + e_pot)
            grads = jax.tree_util.tree_map(
                lambda value: jnp.ones_like(value) * (k_idx + 1), params)
            stats = (energy, jnp.asarray(0.0), energy, jnp.asarray(1.0))
            if return_local_kinetic:
                stats = stats + (e_kin,)
            return (energy, stats), grads

        return grad_fn

    def fake_metropolis(log_psi_batched, params, coords, key, tstep, nsteps,
                        invvec=None, latvec=None, extra_args=()):
        k_idx = extra_args[0]
        key, subkey = jax.random.split(key)
        delta = jax.random.uniform(
            subkey, coords.shape, dtype=coords.dtype, minval=-0.02, maxval=0.02)
        return coords + delta + jnp.asarray(k_idx, dtype=coords.dtype) * 0.001, key, 0.5

    monkeypatch.setattr(unified, "make_local_kinetic", fake_local_kinetic)
    monkeypatch.setattr(unified, "make_loss", fake_loss)
    monkeypatch.setattr(folx_vmc, "metropolis_sweep", fake_metropolis)

    def log_psi(params, coords, k_idx):
        return jnp.sum(coords) * params["nn"]["weight"] + k_idx * 0.0

    log_psi.n_kpts = 3
    params = {"det": {}, "nn": {"weight": jnp.asarray(0.25, dtype=jnp.float32)}}
    coords = np.arange(18, dtype=np.float32).reshape(6, 1, 3) * 0.01
    kwargs = {
        "log_psi": log_psi,
        "params": params,
        "ewald_list": [FakeEwald()] * 3,
        "coords0": coords,
        "n_kpts": 3,
        "mcmc_steps": 1,
        "lr": 1e-2,
        "log_every": 100,
        "rng_seed": 23,
        "k_weights": [0.2, 0.3, 0.5],
        "adapt_tstep": True,
        "adapt_every": 2,
    }
    return kwargs


def test_default_return_and_in_memory_state_remain_backward_compatible(mocked_training):
    params, hist = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=2)
    assert set(params) == {"det", "nn"}
    assert hist["iter"] == [0, 1]

    params, hist, state = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=2, return_state=True,
        state_policy="per_k")
    assert int(state["version"]) == 1
    assert state["config"] == _training_config()
    resumed_params, resumed_hist, resumed_state = folx_vmc.folx_vmc_train_multi_k(
        **{**mocked_training, "params": params}, n_iter=1, state=state,
        return_state=True, state_policy="per_k")
    assert resumed_hist["iter"] == [2]
    assert int(resumed_state["iteration"]) == 3
    assert set(resumed_params) == {"det", "nn"}

    legacy_state = dict(state)
    legacy_state.pop("config")
    _, legacy_hist, legacy_final_state = folx_vmc.folx_vmc_train_multi_k(
        **{**mocked_training, "params": params}, n_iter=1,
        state=legacy_state, return_state=True, state_policy="per_k")
    assert legacy_hist["iter"] == [2]
    assert legacy_final_state["config"] == _training_config()

    fingerprinted_params, _, fingerprinted_state = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=1, return_state=True,
        state_policy="per_k", model_fingerprint=MODEL_FINGERPRINT)
    with pytest.raises(ValueError, match="training config does not match"):
        folx_vmc.folx_vmc_train_multi_k(
            **{**mocked_training, "params": fingerprinted_params}, n_iter=0,
            state=fingerprinted_state, state_policy="per_k",
            model_fingerprint={**MODEL_FINGERPRINT, "code": "changed"})


def test_multi_k_reuses_loss_kinetic_for_diagnostics(mocked_training, monkeypatch):
    original_factory = unified.make_local_kinetic
    calls = {"count": 0}

    def counting_factory(*args, **kwargs):
        kinetic = original_factory(*args, **kwargs)

        def counted(*kinetic_args):
            calls["count"] += 1
            return kinetic(*kinetic_args)

        return counted

    monkeypatch.setattr(unified, "make_local_kinetic", counting_factory)
    folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=3)

    assert calls["count"] == 3

@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("n_iter", -1, "n_iter.*non-negative integer"),
        ("n_iter", 1.5, "n_iter.*non-negative integer"),
        ("mcmc_steps", 0, "mcmc_steps.*positive integer"),
        ("log_every", 0, "log_every.*positive integer"),
        ("tstep", np.nan, "tstep.*finite positive"),
        ("lr", -1e-3, "lr.*finite non-negative"),
        ("grad_clip", 0.0, "grad_clip.*finite positive"),
        ("target_accept", 0.0, r"target_accept.*\(0, 1\]"),
        ("target_accept", 1.1, r"target_accept.*\(0, 1\]"),
        ("adapt_every", 0, "adapt_every.*positive integer"),
        ("adapt_damping", np.inf, "adapt_damping.*finite positive"),
        ("tstep_bounds", (0.1,), "tstep_bounds.*exactly two"),
        ("tstep_bounds", (0.2, 0.1), "tstep_bounds.*min <= max"),
        ("tstep_bounds", (0.1, np.nan), "tstep_bounds.*finite positive"),
    ],
)
def test_multi_k_rejects_invalid_training_inputs_before_iteration(
        mocked_training, name, value, match):
    kwargs = {**mocked_training, name: value}
    kwargs.setdefault("n_iter", 0)
    with pytest.raises(ValueError, match=match):
        folx_vmc.folx_vmc_train_multi_k(**kwargs)


def test_multi_k_rejects_unknown_freeze_but_allows_empty_det(mocked_training):
    _, hist = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=0, freeze=("det",))
    assert hist["iter"] == []

    with pytest.raises(ValueError, match="freeze.*unknown"):
        folx_vmc.folx_vmc_train_multi_k(
            **mocked_training, n_iter=0, freeze=("missing",))


@pytest.mark.parametrize(
    "coords",
    [
        np.zeros((0, 1, 3), dtype=np.float32),
        np.zeros((3, 0, 3), dtype=np.float32),
        np.full((3, 1, 3), np.nan, dtype=np.float32),
    ],
)
def test_multi_k_rejects_empty_or_nonfinite_fresh_coords(mocked_training, coords):
    with pytest.raises(ValueError, match="coords0.*(non-empty|finite)"):
        folx_vmc.folx_vmc_train_multi_k(
            **{**mocked_training, "coords0": coords}, n_iter=0)


def test_negative_n_iter_cannot_roll_back_continuation_iteration(mocked_training):
    params, _, state = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=2, return_state=True, state_policy="per_k")
    assert int(state["iteration"]) == 2

    with pytest.raises(ValueError, match="n_iter.*non-negative integer"):
        folx_vmc.folx_vmc_train_multi_k(
            **{**mocked_training, "params": params}, n_iter=-1, state=state,
            return_state=True, state_policy="per_k")
    assert int(state["iteration"]) == 2


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("coords", np.full((3, 6, 1, 3), np.nan, dtype=np.float32), "coords.*finite"),
        ("adapt_window_sum", np.asarray([0.0, np.nan, 0.0]), "adapt_window_sum.*finite"),
    ],
)
def test_multi_k_rejects_invalid_in_memory_state_arrays(
        mocked_training, field, value, match):
    params, _, state = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=0, return_state=True, state_policy="per_k")
    state[field] = value

    with pytest.raises(ValueError, match=match):
        folx_vmc.folx_vmc_train_multi_k(
            **{**mocked_training, "params": params}, n_iter=0, state=state,
            state_policy="per_k")


def test_multi_k_rejects_opt_state_not_matching_opt_init(mocked_training):
    params, _, state = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=0, return_state=True, state_policy="per_k")
    leaves, treedef = jax.tree_util.tree_flatten(state["opt_state"])
    bad_leaves = list(leaves)
    bad_leaves[-1] = jnp.zeros((2,), dtype=np.asarray(bad_leaves[-1]).dtype)
    state["opt_state"] = jax.tree_util.tree_unflatten(treedef, bad_leaves)

    with pytest.raises(ValueError, match="opt_state.*(shape|template)"):
        folx_vmc.folx_vmc_train_multi_k(
            **{**mocked_training, "params": params}, n_iter=0, state=state,
            state_policy="per_k")


def test_shared_policy_rejects_continuation_features(mocked_training, tmp_path):
    with pytest.raises(ValueError, match="state_policy='per_k'"):
        folx_vmc.folx_vmc_train_multi_k(
            **mocked_training, n_iter=0, return_state=True)
    with pytest.raises(ValueError, match="state_policy='per_k'"):
        folx_vmc.folx_vmc_train_multi_k(
            **mocked_training, n_iter=0, checkpoint_dir=tmp_path,
            checkpoint_every=1)


def test_disk_checkpoint_requires_matching_model_fingerprint(
        mocked_training, tmp_path):
    with pytest.raises(ValueError, match="model_fingerprint is required"):
        folx_vmc.folx_vmc_train_multi_k(
            **mocked_training, n_iter=1, checkpoint_dir=tmp_path,
            checkpoint_every=1, state_policy="per_k")

    folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=1, checkpoint_dir=tmp_path,
        checkpoint_every=1, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)
    changed = {**MODEL_FINGERPRINT, "code": "different-code"}
    with pytest.raises(ValueError, match="training config does not match"):
        folx_vmc.folx_vmc_train_multi_k(
            **mocked_training, n_iter=0,
            resume_from=tmp_path / "multi_k_checkpoint_00000001.npz",
            state_policy="per_k", model_fingerprint=changed)


def test_explicit_per_k_policy_runs_without_return_or_checkpoint(mocked_training):
    params, hist = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=2, state_policy="per_k")
    assert set(params) == {"det", "nn"}
    assert hist["iter"] == [0, 1]


def test_final_checkpoint_and_overwrite_protection(mocked_training, tmp_path):
    checkpoint_dir = tmp_path / "final"
    folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=3, checkpoint_dir=checkpoint_dir,
        checkpoint_every=2, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)
    interval_checkpoint = checkpoint_dir / "multi_k_checkpoint_00000002.npz"
    final_checkpoint = checkpoint_dir / "multi_k_checkpoint_00000003.npz"
    assert interval_checkpoint.is_file()
    assert final_checkpoint.is_file()

    with pytest.raises(FileExistsError, match="overwrite=False"):
        folx_vmc.folx_vmc_train_multi_k(
            **mocked_training, n_iter=2, checkpoint_dir=checkpoint_dir,
            checkpoint_every=2, state_policy="per_k",
            model_fingerprint=MODEL_FINGERPRINT,
            save_final_checkpoint=False)
    folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=2, checkpoint_dir=checkpoint_dir,
        checkpoint_every=2, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT, overwrite_checkpoints=True,
        save_final_checkpoint=False)


def test_resumed_write_rejects_existing_future_iteration(
        mocked_training, tmp_path):
    checkpoint_dir = tmp_path / "resume-collision"
    folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=4, checkpoint_dir=checkpoint_dir,
        checkpoint_every=2, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)

    with pytest.raises(FileExistsError, match="00000004"):
        folx_vmc.folx_vmc_train_multi_k(
            **mocked_training, n_iter=2,
            resume_from=checkpoint_dir / "multi_k_checkpoint_00000002.npz",
            checkpoint_dir=checkpoint_dir, checkpoint_every=2,
            state_policy="per_k", model_fingerprint=MODEL_FINGERPRINT)


def test_adaptation_window_survives_split_boundary(mocked_training, tmp_path):
    kwargs = {**mocked_training, "adapt_every": 3}
    full_params, full_hist, full_state = folx_vmc.folx_vmc_train_multi_k(
        **kwargs, n_iter=7, return_state=True, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)
    checkpoint_dir = tmp_path / "adaptation"
    _, first_hist = folx_vmc.folx_vmc_train_multi_k(
        **kwargs, n_iter=2, checkpoint_dir=checkpoint_dir,
        checkpoint_every=2, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)
    resumed_params, resumed_hist, resumed_state = folx_vmc.folx_vmc_train_multi_k(
        **kwargs, n_iter=5,
        resume_from=checkpoint_dir / "multi_k_checkpoint_00000002.npz",
        return_state=True, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)

    _assert_split_history_equal(full_hist, first_hist, resumed_hist)
    _assert_tree_equal(resumed_params, full_params)
    np.testing.assert_array_equal(
        resumed_state["adapt_window_count"], full_state["adapt_window_count"])
    np.testing.assert_array_equal(
        resumed_state["adapt_window_sum"], full_state["adapt_window_sum"])
    np.testing.assert_array_equal(resumed_state["tsteps"], full_state["tsteps"])


def test_disk_resume_matches_uninterrupted_per_k_trajectory(mocked_training, tmp_path):
    full_params, full_hist, full_state = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=7, return_state=True,
        state_policy="per_k", model_fingerprint=MODEL_FINGERPRINT)

    checkpoint_dir = tmp_path / "checkpoints"
    first_params, first_hist = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=3, checkpoint_dir=checkpoint_dir,
        checkpoint_every=3, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)
    checkpoint = checkpoint_dir / "multi_k_checkpoint_00000003.npz"
    assert checkpoint.is_file()
    resumed_params, resumed_hist, resumed_state = folx_vmc.folx_vmc_train_multi_k(
        **{**mocked_training, "params": mocked_training["params"]}, n_iter=4,
        resume_from=checkpoint, return_state=True, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)

    _assert_split_history_equal(full_hist, first_hist, resumed_hist)
    assert resumed_hist["iter"] == [3, 4, 5, 6]
    _assert_tree_equal(resumed_params, full_params)
    _assert_tree_equal(resumed_state["opt_state"], full_state["opt_state"])
    for key in ("coords", "keys", "tsteps", "adapt_window_sum",
                "adapt_window_count"):
        np.testing.assert_array_equal(
            np.asarray(resumed_state[key]), np.asarray(full_state[key]))
    assert resumed_state["schedule"]["kind"] == full_state["schedule"]["kind"]
    np.testing.assert_array_equal(
        resumed_state["schedule"]["weights"], full_state["schedule"]["weights"])
    assert (resumed_state["schedule"]["rng_state"]
            == full_state["schedule"]["rng_state"])
    assert not list(checkpoint_dir.glob("*.tmp"))
    assert set(first_params) == {"det", "nn"}


def test_round_robin_disk_resume_matches_uninterrupted_trajectory(
        mocked_training, tmp_path):
    kwargs = {**mocked_training, "k_schedule": "round_robin"}
    full_params, full_hist, full_state = folx_vmc.folx_vmc_train_multi_k(
        **kwargs, n_iter=8, return_state=True, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)

    checkpoint_dir = tmp_path / "round-robin"
    _, first_hist = folx_vmc.folx_vmc_train_multi_k(
        **kwargs, n_iter=5, checkpoint_dir=checkpoint_dir,
        checkpoint_every=5, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)
    resumed_params, resumed_hist, resumed_state = folx_vmc.folx_vmc_train_multi_k(
        **kwargs, n_iter=3,
        resume_from=checkpoint_dir / "multi_k_checkpoint_00000005.npz",
        return_state=True, state_policy="per_k",
        model_fingerprint=MODEL_FINGERPRINT)

    _assert_split_history_equal(full_hist, first_hist, resumed_hist)
    assert full_hist["k_idx"] == [0, 1, 2, 0, 1, 2, 0, 1]
    assert resumed_hist["iter"] == [5, 6, 7]
    _assert_tree_equal(resumed_params, full_params)
    _assert_tree_equal(resumed_state["opt_state"], full_state["opt_state"])
    for key in ("coords", "keys", "tsteps", "adapt_window_sum",
                "adapt_window_count"):
        np.testing.assert_array_equal(
            np.asarray(resumed_state[key]), np.asarray(full_state[key]))
    assert resumed_state["config"] == full_state["config"]


def test_resume_rejects_conflicting_state_and_checkpoint_options(
        mocked_training, tmp_path):
    _, _, state = folx_vmc.folx_vmc_train_multi_k(
        **mocked_training, n_iter=0, return_state=True,
        state_policy="per_k")
    with pytest.raises(ValueError, match="mutually exclusive"):
        folx_vmc.folx_vmc_train_multi_k(
            **mocked_training, n_iter=0, state=state,
            resume_from=tmp_path / "unused.npz", state_policy="per_k",
            model_fingerprint=MODEL_FINGERPRINT)
    with pytest.raises(ValueError, match="requires checkpoint_dir"):
        folx_vmc.folx_vmc_train_multi_k(
            **mocked_training, n_iter=0, checkpoint_every=1)
