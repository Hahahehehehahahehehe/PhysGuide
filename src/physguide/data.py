"""Portable readers for native probe windows and expert commands."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import frames
from .observations import dense_flow, marker_observations, sealed_observations
from .tasks import OBS_KEYS, TASKS, protocol


def file_sha256(path):
    with Path(path).open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def checked_path(root, entry, *, verify=True):
    base = Path(root).resolve()
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative dataset path: {relative}")
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"Dataset path escapes root: {relative}")
    if verify and file_sha256(path) != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {relative}")
    return path


def read_index(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    seen = set()
    groups = {}
    for row in rows:
        key = (row["task"], row["group_id"])
        if row["task"] not in TASKS or row["split"] not in ("train", "validation"):
            raise ValueError(f"Unknown task or split for {row['id']}")
        if row["id"] in seen or groups.setdefault(key, row["split"]) != row["split"]:
            raise ValueError(f"Duplicate ID or group crosses split: {row['id']}")
        seen.add(row["id"])
    return rows


def native_recipe(path, task, atom, expected=None):
    with np.load(path, allow_pickle=False) as source:
        phases = source["phase"].astype(str).tolist()
        times = source["time_s"].astype(np.float64).tolist()
    route = protocol(task, atom)
    if task not in TASKS or atom not in TASKS[task]["atoms"]:
        raise ValueError(f"Unknown probe route: {route}")
    selected = frames.select(phases, times, route)
    if expected is not None and selected != expected:
        raise ValueError(f"Selected frames disagree with the release index: {route}")
    return {
        "protocol": route,
        "input_policy": frames.VERSION,
        "policy_sha256": frames.policy_sha256(),
        "selected_indices": selected,
        "selected_phases": [phases[i] for i in selected],
        "relative_times_s": [times[i] - times[selected[0]] for i in selected],
    }


def compact_observations(path, *, markers_only=False):
    output = {}
    with np.load(path, allow_pickle=False) as source:
        for key in ("marker_displacement", "marker_reference", "time_s", "frame_mask"):
            output[key] = source[key]
        if markers_only:
            return output
        for family in ("vision", "tactile"):
            rgb = source[f"{family}_rgb"]
            if rgb.shape != (24, 2, 3, 128, 128) or rgb.dtype != np.uint8:
                raise ValueError(f"Invalid {family} compact sample")
            output[f"{family}_rgb"] = rgb.astype(np.float32) / 255.0
            output[f"{family}_flow"] = np.stack(
                [dense_flow(rgb[:, i].transpose(0, 2, 3, 1)) for i in range(2)], axis=1
            )
    return output


def load_probes(row, root, *, markers_only=False, verify=True):
    task = row["task"]
    if set(row["inputs"]) != set(TASKS[task]["atoms"]):
        raise ValueError(f"Incomplete task-specific probe set: {task}")
    result = {}
    for atom, entry in row["inputs"].items():
        path = checked_path(root, entry, verify=verify)
        if entry["format"] == "compact":
            recipe = entry["recipe"]
            if (
                recipe["protocol"] != protocol(task, atom)
                or recipe["input_policy"] != frames.VERSION
                or recipe["policy_sha256"] != frames.policy_sha256()
            ):
                raise ValueError("Incompatible compact input recipe")
            values = compact_observations(path, markers_only=markers_only)
        elif entry["format"] == "native":
            recipe = native_recipe(path, task, atom, entry.get("selected_indices"))
            if markers_only:
                with np.load(path, allow_pickle=False) as source:
                    values = marker_observations(source, recipe, atom)
            else:
                values = sealed_observations(path, recipe, atom)
        else:
            raise ValueError(f"Unknown probe format: {entry['format']}")
        if not markers_only and set(values) != OBS_KEYS:
            raise ValueError("Missing probe observation fields")
        result[atom] = values
    return result


def expert_actions(path):
    """Read commands in their native coordinate system, retaining observation boundaries."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            keys = (
                "actions",
                "dimension_masks",
                "observed_ticks",
                "target_ticks",
                "proprioception",
                "center",
                "scale",
            )
            result = {key: archive[key] for key in keys}
        actions = result["actions"]
        n = len(actions)
        if (
            not n
            or actions.shape != (n, 32)
            or result["dimension_masks"].shape != actions.shape
            or result["observed_ticks"].shape != (n,)
            or result["target_ticks"].shape != (n,)
            or len(result["proprioception"]) != n
            or result["center"].shape != (32,)
            or result["scale"].shape != (32,)
        ):
            raise ValueError("Invalid shared13 command arrays")
        result["action_bounds"] = np.arange(n + 1)
        result["action_hz"] = 30
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            chunks = [
                np.asarray(json.loads(line)["actions"], dtype=np.float32)
                for line in stream
                if line.strip()
            ]
        if (
            not chunks
            or any(chunk.shape != (4, 32) for chunk in chunks[:-1])
            or chunks[-1].ndim != 2
            or chunks[-1].shape[1] != 32
            or not 1 <= len(chunks[-1]) <= 4
        ):
            raise ValueError("Expected four 120 Hz inertia commands per observation, with a possibly shorter final chunk")
        result = {
            "actions": np.concatenate(chunks),
            "action_bounds": np.cumsum([0] + [len(chunk) for chunk in chunks]),
            "action_hz": 120,
        }
    else:
        raise ValueError("Expected an expert NPZ or JSONL file")
    if not np.isfinite(result["actions"]).all():
        raise ValueError("Nonfinite expert actions")
    result["observation_hz"] = 30
    return result
