"""Versioned, pickle-free checkpoint codec for multi-k VMC training."""

import json
import os
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np


_MULTI_K_CHECKPOINT_VERSION = 3


def _json_scalar(value, name):
    """Encode JSON metadata as a scalar Unicode array, never an object array."""
    try:
        text = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not JSON serializable.") from exc
    return np.asarray(text)


def _canonical_json_value(value, name):
    """Validate and normalize caller-owned JSON data without guessing its schema."""
    try:
        text = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{name} must be JSON-safe with finite numeric values.") from exc


def _tree_paths_and_leaves(tree):
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(tree)
    paths = [jax.tree_util.keystr(path) for path, _ in path_leaves]
    leaves = [leaf for _, leaf in path_leaves]
    return paths, leaves, treedef


def _finite_numeric_array(value, name):
    array = np.asarray(value)
    if array.dtype == object:
        raise ValueError(f"{name} must not have object dtype.")
    if array.dtype.kind not in "biufc":
        raise ValueError(f"{name} must have a numeric dtype; got {array.dtype}.")
    if array.dtype.kind in "fc" and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _validate_tree_against_template(tree, template, name):
    """Require identical pytree paths and numeric leaf shape/dtype metadata."""
    paths, leaves, treedef = _tree_paths_and_leaves(tree)
    template_paths, template_leaves, template_treedef = _tree_paths_and_leaves(
        template)
    if treedef != template_treedef or paths != template_paths:
        raise ValueError(f"{name} pytree paths do not match the expected template.")
    for index, (path, leaf, template_leaf) in enumerate(
            zip(paths, leaves, template_leaves)):
        array = _finite_numeric_array(leaf, f"{name} leaf {index} ({path})")
        template_array = np.asarray(template_leaf)
        if array.shape != template_array.shape or array.dtype != template_array.dtype:
            raise ValueError(
                f"{name} leaf {index} ({path}) shape/dtype does not match template: "
                f"{array.shape}/{array.dtype} != "
                f"{template_array.shape}/{template_array.dtype}.")


def _validate_schedule(schedule, n_kpts, source):
    """Validate the exact schedule schema shared by memory and disk state."""
    if not isinstance(schedule, dict) or set(schedule) != {
            "kind", "weights", "rng_state"}:
        raise ValueError(f"{source} schedule has an invalid schema.")
    if schedule["kind"] not in ("random", "round_robin"):
        raise ValueError(f"{source} schedule kind is invalid.")
    weights = _finite_numeric_array(
        schedule["weights"], f"{source} schedule weights")
    if (weights.dtype.kind == "b" or weights.shape != (n_kpts,)
            or np.any(weights < 0.0)
            or weights.sum() <= 0.0):
        raise ValueError(f"{source} schedule weights are invalid.")
    weights = np.asarray(weights, dtype=np.float64)
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError(f"{source} schedule weights must be normalized.")
    rng_state = schedule["rng_state"]
    if not isinstance(rng_state, dict):
        raise ValueError(f"{source} schedule RNG state must be a JSON object.")
    try:
        rng = np.random.default_rng()
        rng.bit_generator.state = rng_state
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} schedule RNG state is invalid.") from exc
    return {
        "kind": schedule["kind"],
        "weights": weights,
        "rng_state": rng_state,
    }


def _validate_state_arrays(state, n_kpts, source="state"):
    """Validate and normalize the numerical continuation-state arrays."""
    coords = _finite_numeric_array(state["coords"], f"{source} coords")
    keys = _finite_numeric_array(state["keys"], f"{source} keys")
    tsteps = _finite_numeric_array(state["tsteps"], f"{source} tsteps")
    window_sum = _finite_numeric_array(
        state["adapt_window_sum"], f"{source} adapt_window_sum")
    window_count = _finite_numeric_array(
        state["adapt_window_count"], f"{source} adapt_window_count")
    for name, value in (("coords", coords), ("tsteps", tsteps),
                        ("adapt_window_sum", window_sum)):
        if value.dtype.kind == "b":
            raise ValueError(f"{source} {name} must have a numeric dtype.")
    if (coords.ndim != 4 or coords.shape[0] != n_kpts
            or coords.shape[-1] != 3):
        raise ValueError(
            f"{source} coords must have shape (n_kpts, nconf, nelec, 3).")
    if coords.shape[1] <= 0 or coords.shape[2] <= 0:
        raise ValueError(f"{source} coords must have non-empty nconf and nelec axes.")
    if keys.shape != (n_kpts, 2) or keys.dtype != np.dtype(np.uint32):
        raise ValueError(
            f"{source} keys must have shape ({n_kpts}, 2) and uint32 dtype.")
    for name, value in (("tsteps", tsteps),
                        ("adapt_window_sum", window_sum),
                        ("adapt_window_count", window_count)):
        if value.shape != (n_kpts,):
            raise ValueError(f"{source} {name} must have shape ({n_kpts},).")
    if np.any(tsteps <= 0.0):
        raise ValueError(f"{source} tsteps must contain finite positive values.")
    if window_count.dtype.kind not in "iu":
        raise ValueError(f"{source} adapt_window_count must have integer dtype.")
    if np.any(window_count < 0):
        raise ValueError(f"{source} adapt_window_count must be non-negative.")
    return coords, keys, tsteps, window_sum, window_count


def _multi_k_training_config(lr, grad_clip, adapt_tstep, target_accept,
                             adapt_every, adapt_damping, tstep_bounds,
                             mcmc_steps, freeze, state_policy,
                             model_fingerprint):
    """Return the JSON-only configuration that determines continuation."""
    return {
        "lr": float(lr),
        "grad_clip": None if grad_clip is None else float(grad_clip),
        "adapt_tstep": bool(adapt_tstep),
        "target_accept": float(target_accept),
        "adapt_every": int(adapt_every),
        "adapt_damping": float(adapt_damping),
        "tstep_bounds": [float(bound) for bound in tstep_bounds],
        "mcmc_steps": int(mcmc_steps),
        "freeze": sorted({str(key) for key in freeze}),
        "state_policy": state_policy,
        "model_fingerprint": model_fingerprint,
    }


def _validate_training_config(saved_config, expected_config, source):
    if not isinstance(saved_config, dict):
        raise ValueError(f"{source} training config must be a plain Python dict.")
    if saved_config != expected_config:
        raise ValueError(
            f"{source} training config does not match the current call: "
            f"{saved_config!r} != {expected_config!r}.")


def _serialize_tree(payload, prefix, tree):
    paths, leaves, _ = _tree_paths_and_leaves(tree)
    metadata = []
    for index, (path, leaf) in enumerate(zip(paths, leaves)):
        name = f"{prefix} leaf {index} ({path})"
        array = _finite_numeric_array(leaf, name)
        payload[f"{prefix}_{index:06d}"] = array
        metadata.append({
            "path": path,
            "shape": list(array.shape),
            "dtype": array.dtype.str,
        })
    payload[f"{prefix}_metadata_json"] = _json_scalar(metadata, f"{prefix} metadata")


def _load_json_scalar(archive, key):
    if key not in archive:
        raise ValueError(f"checkpoint is missing required key {key!r}.")
    value = archive[key]
    if value.shape != () or value.dtype.kind != "U":
        raise ValueError(f"checkpoint key {key!r} must be a scalar Unicode array.")
    try:
        return json.loads(value.item())
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"checkpoint key {key!r} contains invalid JSON.") from exc


def _restore_tree(archive, prefix, template):
    metadata = _load_json_scalar(archive, f"{prefix}_metadata_json")
    if not isinstance(metadata, list):
        raise ValueError(f"checkpoint {prefix} metadata must be a JSON list.")
    paths, template_leaves, treedef = _tree_paths_and_leaves(template)
    if len(metadata) != len(template_leaves):
        raise ValueError(
            f"checkpoint {prefix} leaf count {len(metadata)} does not match "
            f"template leaf count {len(template_leaves)}.")
    restored = []
    for index, (path, template_leaf, leaf_metadata) in enumerate(
            zip(paths, template_leaves, metadata)):
        if not isinstance(leaf_metadata, dict):
            raise ValueError(f"checkpoint {prefix} leaf metadata {index} is invalid.")
        template_array = np.asarray(template_leaf)
        expected = {
            "path": path,
            "shape": list(template_array.shape),
            "dtype": template_array.dtype.str,
        }
        if leaf_metadata != expected:
            raise ValueError(
                f"checkpoint {prefix} leaf {index} metadata does not match template: "
                f"{leaf_metadata!r} != {expected!r}.")
        key = f"{prefix}_{index:06d}"
        if key not in archive:
            raise ValueError(f"checkpoint is missing required key {key!r}.")
        array = _finite_numeric_array(archive[key], f"checkpoint {prefix} leaf {index}")
        if array.shape != template_array.shape or array.dtype != template_array.dtype:
            raise ValueError(
                f"checkpoint {prefix} leaf {index} array does not match template "
                f"shape/dtype {template_array.shape}/{template_array.dtype}.")
        restored.append(jnp.asarray(array) if isinstance(template_leaf, jax.Array) else array)
    return jax.tree_util.tree_unflatten(treedef, restored)


def save_multi_k_checkpoint(path, params, state, overwrite=False):
    """Atomically save multi-k continuation state; this is not physics proof."""
    if not isinstance(state, dict):
        raise ValueError("state must be a plain Python dict.")
    required = {
        "version", "n_kpts", "coords", "keys", "tsteps",
        "adapt_window_sum", "adapt_window_count", "opt_state", "iteration",
        "schedule", "config",
    }
    missing = sorted(required.difference(state))
    if missing:
        raise ValueError(f"state is missing required keys: {missing}.")
    for name in ("version", "n_kpts", "iteration"):
        value = np.asarray(state[name])
        if value.shape != () or value.dtype.kind not in "iu":
            raise ValueError(f"state[{name!r}] must be an integer scalar.")
    state_version = int(state["version"])
    n_kpts = int(state["n_kpts"])
    iteration = int(state["iteration"])
    if state_version != 1:
        raise ValueError(f"unsupported multi-k state version {state_version}.")
    if n_kpts <= 0 or iteration < 0:
        raise ValueError("state n_kpts must be positive and iteration non-negative.")
    coords, keys, tsteps, window_sum, window_count = _validate_state_arrays(
        state, n_kpts, "state")
    schedule = _validate_schedule(state["schedule"], n_kpts, "state")
    state_config = state["config"]
    if not isinstance(state_config, dict) or state_config.get("model_fingerprint") is None:
        raise ValueError(
            "state['config'] must contain a non-None model_fingerprint for disk save.")
    payload = {
        "checkpoint_version": np.asarray(_MULTI_K_CHECKPOINT_VERSION, dtype=np.int64),
        "state_version": np.asarray(state_version, dtype=np.int64),
        "n_kpts": np.asarray(n_kpts, dtype=np.int64),
        "iteration": np.asarray(iteration, dtype=np.int64),
        "coords": coords,
        "keys": keys,
        "tsteps": tsteps,
        "adapt_window_sum": window_sum,
        "adapt_window_count": window_count,
        "schedule_json": _json_scalar({
            "kind": schedule["kind"],
            "weights": schedule["weights"].tolist(),
            "rng_state": schedule["rng_state"],
        }, "state schedule"),
        "training_config_json": _json_scalar(
            state_config, "state training config"),
        "caveat": np.asarray(
            "Optimization infrastructure checkpoint; not physics proof."),
    }
    _serialize_tree(payload, "params", params)
    _serialize_tree(payload, "opt_state", state["opt_state"])

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        with open(temp_name, "wb") as checkpoint_file:
            np.savez_compressed(checkpoint_file, **payload)
            checkpoint_file.flush()
            os.fsync(checkpoint_file.fileno())
        if overwrite:
            os.replace(temp_name, destination)
        else:
            # Atomic no-clobber publication. Unlike an exists()+replace()
            # sequence, link() cannot overwrite a destination created by a
            # concurrent job between the check and publication.
            try:
                os.link(temp_name, destination)
            except FileExistsError as exc:
                raise FileExistsError(
                    "checkpoint already exists and overwrite=False: "
                    f"{destination}") from exc
            os.unlink(temp_name)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def load_multi_k_checkpoint(path, params_template, opt_state_template,
                            expected_config):
    """Load and validate a checkpoint against caller-provided pytree templates."""
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "checkpoint_version", "state_version", "n_kpts", "iteration",
            "coords", "keys", "tsteps", "adapt_window_sum",
            "adapt_window_count", "schedule_json", "params_metadata_json",
            "opt_state_metadata_json", "training_config_json", "caveat",
        }
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"checkpoint is missing required keys: {missing}.")
        for key in ("checkpoint_version", "state_version", "n_kpts", "iteration"):
            if archive[key].shape != () or archive[key].dtype != np.dtype(np.int64):
                raise ValueError(f"checkpoint key {key!r} must be an int64 scalar.")
        version = int(archive["checkpoint_version"])
        if version != _MULTI_K_CHECKPOINT_VERSION:
            raise ValueError(
                f"unsupported checkpoint version {version}; "
                f"expected {_MULTI_K_CHECKPOINT_VERSION}.")
        state_version = int(archive["state_version"])
        if state_version != 1:
            raise ValueError(f"unsupported multi-k state version {state_version}.")
        n_kpts = int(archive["n_kpts"])
        iteration = int(archive["iteration"])
        if n_kpts <= 0 or iteration < 0:
            raise ValueError("checkpoint n_kpts must be positive and iteration non-negative.")

        params = _restore_tree(archive, "params", params_template)
        opt_state = _restore_tree(archive, "opt_state", opt_state_template)
        training_config = _load_json_scalar(archive, "training_config_json")
        _validate_training_config(training_config, expected_config, "checkpoint")
        schedule = _validate_schedule(
            _load_json_scalar(archive, "schedule_json"), n_kpts, "checkpoint")
        array_state = {
            "coords": archive["coords"],
            "keys": archive["keys"],
            "tsteps": archive["tsteps"],
            "adapt_window_sum": archive["adapt_window_sum"],
            "adapt_window_count": archive["adapt_window_count"],
        }
        coords, keys, tsteps, window_sum, window_count = _validate_state_arrays(
            array_state, n_kpts, "checkpoint")

        state = {
            "version": np.int64(state_version),
            "n_kpts": np.int64(n_kpts),
            "coords": jnp.asarray(coords),
            "keys": jnp.asarray(keys),
            "tsteps": np.asarray(tsteps, dtype=np.float64).copy(),
            "adapt_window_sum": np.asarray(window_sum, dtype=np.float64).copy(),
            "adapt_window_count": np.asarray(window_count, dtype=np.int64).copy(),
            "opt_state": opt_state,
            "iteration": np.int64(iteration),
            "config": training_config,
            "schedule": {
                "kind": schedule["kind"],
                "weights": schedule["weights"],
                "rng_state": schedule["rng_state"],
            },
        }
    return params, state
