"""Plan or launch a pinned native simulation fixture with portable host paths."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

BASE = Path(__file__).resolve().parent
PROFILES = BASE / "profiles"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_mounts(profile, assets):
    mounts = profile["input_mounts"].copy()
    bootstrap = "/inertia-bootstrap.py"
    if bootstrap not in mounts:
        return mounts

    # A recorded entry script invokes its bootstrap by absolute container path.
    entry = assets / mounts["/gt-entry.sh"]
    if entry.is_file():
        commands = [
            shlex.split(line, comments=True)
            for line in entry.read_text(encoding="utf-8").splitlines()
            if line.lstrip().startswith("exec ")
        ]
        if len(commands) != 1 or len(commands[0]) < 3 or commands[0][-1] != "$@":
            raise ValueError("Cannot identify the inertia bootstrap in the fixture entry script")
        target = commands[0][-2]
        if not re.fullmatch(r"/inertia(?:-[a-zA-Z0-9_]+)*-bootstrap\.py", target):
            raise ValueError("Unrecognized inertia bootstrap path in the fixture entry script")
        role = mounts.pop(bootstrap)
        mounts[target] = role if (assets / role).is_file() else target[1:]
    return mounts


def check_inputs(profile, assets):
    mounts = input_mounts(profile, assets)
    for target, role in mounts.items():
        if not (assets / role).exists():
            raise FileNotFoundError(f"Missing fixture input {role} for {target}")
    identity = json.loads((BASE / "native/profiles.json").read_text(encoding="utf-8"))[
        profile["native_code_id"]
    ]
    code_target = "/workspace/friction" if profile["task"] == "youngs" else "/harness-code"
    tree = assets / mounts[code_target]
    for name, module in identity["modules"].items():
        path = tree / name
        expected = module.get("fixture_sha256", module["sha256"])
        if not path.is_file() and "fixture_pattern" in module:
            matches = [
                p for p in path.parent.glob(module["fixture_pattern"])
                if p.is_file() and digest(p) == expected
            ]
            if len(matches) != 1:
                raise ValueError(f"Cannot identify the recorded native module for {name}")
            path = matches[0]
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Native code differs from the recorded task revision: {name}")
    if "/live-contract.json" in mounts:
        contract = json.loads((assets / mounts["/live-contract.json"]).read_bytes())
        if contract["task"] != profile["task"] or contract["case_id"] != profile["case_id"]:
            raise ValueError("Native contract identifies a different fixture")


def docker_command(profile, assets, out, gpu, cpu_list, uid):
    result = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--gpus",
        f"device={gpu}",
        *profile["docker_limits"],
        "--entrypoint",
        profile["entrypoint"],
    ]
    if profile["workdir"]:
        result.extend(["--workdir", profile["workdir"]])
    env = dict(profile["environment"], JOINT8_CPU_LIST=cpu_list)
    if profile["task"] != "youngs":
        env.update(MAIN8_COLLECTION_OWNER_UID=str(uid), MAIN8_COLLECTION_GPU=str(gpu))
    for key, value in sorted(env.items()):
        result.extend(["--env", f"{key}={value}"])
    for target, role in input_mounts(profile, assets).items():
        result.extend(["--volume", f"{assets / role}:{target}:ro"])
    for target, rel in profile["output_mounts"].items():
        result.extend(["--volume", f"{out / rel}:{target}"])
    result.extend([profile["image"], *profile["arguments"]])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["plan", "check", "run"])
    cli.add_argument("profile", choices=sorted(p.stem for p in PROFILES.glob("*.json")))
    cli.add_argument(
        "--assets", type=Path, required=True, help="this particular fixture's input directory"
    )
    cli.add_argument("--out", type=Path, required=True, help="a fresh native output directory")
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--cpus", help="comma-separated available CPU numbers")
    cli.add_argument("--uid", type=int, default=os.getuid() if hasattr(os, "getuid") else 0)
    args = cli.parse_args()
    if args.gpu < 0 or args.uid < 0:
        cli.error("GPU and UID must be nonnegative")
    available = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else list(range(os.cpu_count() or 1))
    )
    cpus = args.cpus or ",".join(map(str, available[:4]))
    if not re.fullmatch(r"\d+(,\d+)*", cpus):
        cli.error("--cpus expects a comma-separated list of CPU numbers")
    profile = json.loads((PROFILES / (args.profile + ".json")).read_text(encoding="utf-8"))
    assets, out = args.assets.resolve(), args.out.resolve()
    command = docker_command(profile, assets, out, args.gpu, cpus, args.uid)
    if args.mode == "plan":
        print(shlex.join(command))
        return
    check_inputs(profile, assets)
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", profile["image"]], text=True
    ).strip()
    if image_id != profile["image"]:
        raise ValueError("Simulator image does not match the recorded digest")
    if args.mode == "check":
        print(f"Verified {args.profile} inputs and image {image_id}")
        return
    out.mkdir(parents=True, exist_ok=False)
    for relative in set(profile["output_mounts"].values()) - {"."}:
        (out / relative).mkdir()
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
