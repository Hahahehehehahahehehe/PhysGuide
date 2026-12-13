"""Bind an indexed test condition to the corresponding native worker and contract."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "benchmarks/physvarbench/evaluation-cases.jsonl"
INDEX_SHA256 = "3a04c943df4df4bd6bb0499fbdafe749c80647f5dd953ad7a00827239abf3e06"
TASKS = ("friction", "mass", "com", "inertia", "youngs", "industrial", "payload", "inhand")


def load_cases():
    data = INDEX.read_bytes()
    if hashlib.sha256(data).hexdigest() != INDEX_SHA256:
        raise ValueError("Unexpected PhysVarBench test split. Restore the released JSONL file with LF endings.")
    rows = [json.loads(line) for line in data.splitlines()]
    if (Counter(r["task"] for r in rows) != {task: 100 for task in TASKS}
            or len({r["id"] for r in rows}) != 800 or len({r["source_condition_id"] for r in rows}) != 800):
        raise ValueError("Expected 100 distinct conditions for each of eight tasks")
    return {r["id"]: r for r in rows}


def bind_profile(template, row):
    """Keep the fixture's immutable code and scene, replace every trial-dependent input."""
    profile = deepcopy(template)
    case = profile["case_parameters"]
    if (profile["task"] != row["task"] or profile["native_code_id"] != row["native_code_id"]
            or case["controller_source_id"] != row["controller_source_id"]
            or case["execution_native_code_id"] != row["native_code_id"]):
        raise ValueError(f"Wrong fixture for {row['id']}")
    profile["fixture_id"] = template["case_id"]
    profile["case_id"] = row["id"]
    profile["policy_id"] = row["policy_id"]
    case.update(row["condition"], id=row["id"], policy_id=row["policy_id"])
    if row["task"] == "youngs":
        parameters = {"youngs_pa": case["youngs_pa"]}
    else:
        parameters = case["worker_parameters"]
        profile["contract_sha256"] = row["contract_sha256"]
    args = profile["arguments"]
    for name, value in dict(seed=case["seed"], **parameters).items():
        flag = "--" + name.replace("_", "-")
        if args.count(flag) != 1:
            raise ValueError(f"Expected exactly one {flag} in {row['profile']}")
        i = args.index(flag)
        # The archived worker uses a single token for negative offsets, including exponents.
        args[i:i + 2] = [f"{flag}={value}"] if value < 0 else [flag, str(value)]
    return profile


def contract_bytes(profile, assets):
    """Produce a per-run read-only contract without changing the shared installation."""
    path = assets / profile["input_mounts"]["/live-contract.json"]
    contract = json.loads(path.read_bytes())
    if contract["task"] != profile["task"] or contract["case_id"] != profile.get("fixture_id", profile["case_id"]):
        raise ValueError("Native contract identifies a different fixture")
    if "fixture_id" not in profile:
        return path.read_bytes()
    case = profile["case_parameters"]
    contract.update(case_id=case["id"], expected_GT_parameters=case["parameters"],
                    policy_script_sha256=case["policy_id"])
    raw = json.dumps(contract, indent=2, allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != profile["contract_sha256"]:
        raise ValueError(f"Unexpected native contract for {case['id']}")
    return raw
