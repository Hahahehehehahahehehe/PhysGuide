"""Plan or launch a pinned native simulation fixture with portable host paths."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

if __package__:
    from .cases import bind_profile, contract_bytes, load_cases
else:
    from cases import bind_profile, contract_bytes, load_cases

BASE = Path(__file__).resolve().parent
PROFILES = BASE / "profiles"
IMAGE_CONFIGS = {
    # OCI index -> linux/amd64 image config, the ID used by Docker's local store.
    "sha256:6ce8aad5dbf06d3c27c950a7dd88b96070da8295c5c48668e0aec759e9d5dc09":
        "sha256:4e875faa38b8b6dcb22094ea004ab98979b04039804e7baa3f1b4f816d541bff",
}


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
            raise FileNotFoundError(f"Missing fixture input {role} for {target}. See docs/environment.md for sources.")
    if "/workspace/friction" in mounts:
        arguments = profile["arguments"]
        # The sliding worker reads its default configuration relative to its source.
        config = "configs/task.json" if profile["task"] == "friction" else arguments[arguments.index("--config") + 1]
        relative = config.removeprefix("/workspace/friction/")
        supplied = assets / mounts["/workspace/friction"] / relative
        released = BASE / "scenes" / (profile["task"] + ".json")
        if digest(supplied) != digest(released):
            raise ValueError(f"Scene configuration differs from the released {profile['task']} task: {relative}")
    identity = json.loads((BASE / "native/profiles.json").read_text(encoding="utf-8"))[
        profile["native_code_id"]
    ]
    code_target = "/workspace/friction" if profile["task"] == "youngs" else "/harness-code"
    tree = assets / mounts[code_target]
    portable = profile.get("portable_fixture", {})
    manifest = tree / portable.get("manifest", "full-probe-handoff-manifest.json")
    replacements = {}
    if portable:
        checksum = digest(manifest)
        if checksum == portable["handoff_manifest_sha256"]:
            replacements = portable["module_sha256"]
        elif checksum != portable.get("original_manifest_sha256", profile.get("handoff_manifest_sha256")):
            raise ValueError("Unrecognized native fixture manifest")
    for name, module in identity["modules"].items():
        path = tree / name
        expected = replacements.get(name, module.get("fixture_sha256", module["sha256"]))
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
        if name == "agent_harness/gt_worker.py":
            if digest(BASE / "native" / module["source"]) != module["sha256"]:
                raise ValueError("Evaluation host adapter differs from its manifest")
    if "/live-contract.json" in mounts:
        contract_bytes(profile, assets)
    if "handoff_manifest_sha256" in profile:
        prepare_handoff(profile, assets)


def prepare_handoff(profile, assets):
    original = assets / profile["input_mounts"]["/harness-code"] / "full-probe-handoff-manifest.json"
    allowed = {profile["handoff_manifest_sha256"]}
    if "portable_fixture" in profile:
        allowed.add(profile["portable_fixture"]["handoff_manifest_sha256"])
    if digest(original) not in allowed:
        raise ValueError("Unexpected source manifest for the probe-to-action handoff")
    manifest = json.loads(original.read_bytes())
    name = "agent_harness/gt_worker.py"
    if manifest["probe_files"][name] != digest(original.parent / name):
        raise ValueError("The archived host adapter differs from its handoff manifest")
    # The probe worker runs the new host adapter. The archived main-runtime copy
    # and its independently checked hash stay paired in the original main_files list.
    manifest["probe_files"][name] = digest(BASE / "native/common" / name)
    return manifest


def docker_command(profile, assets, out, gpu, cpu_list, uid, hopper=False, image=None):
    limits = profile["docker_limits"]
    if hopper:
        # The worker materializes its sensor archive after publishing the score.
        limits = [arg.split("=", 1)[0] + "=32g" if arg.startswith(("--memory=", "--memory-swap="))
                  else arg for arg in limits]
    result = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--gpus",
        f"device={gpu}",
        *limits,
        "--entrypoint",
        profile["entrypoint"],
    ]
    if profile["workdir"]:
        result.extend(["--workdir", profile["workdir"]])
    env = dict(profile["environment"], JOINT8_CPU_LIST=cpu_list)
    for name in ("ACCEPT_EULA", "OMNI_KIT_ACCEPT_EULA"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    if profile["task"] != "youngs":
        env.update(MAIN8_COLLECTION_OWNER_UID=str(uid), MAIN8_COLLECTION_GPU=str(gpu))
    for key, value in sorted(env.items()):
        result.extend(["--env", f"{key}={value}"])
    for target, role in input_mounts(profile, assets).items():
        source = assets / role
        if target == "/live-contract.json" and "fixture_id" in profile:
            source = out / "live-contract.json"
        result.extend(["--volume", f"{source}:{target}:ro"])
    for target, rel in profile["output_mounts"].items():
        result.extend(["--volume", f"{out / rel}:{target}"])
    if "/live-contract.json" in profile["input_mounts"]:
        worker = BASE / "native/common/agent_harness/gt_worker.py"
        result.extend(["--volume", f"{worker}:/harness-code/agent_harness/gt_worker.py:ro"])
        result.extend(["--volume", f"{out / 'execution-host.json'}:/physguide-execution.json:ro"])
        if "handoff_manifest_sha256" in profile:
            result.extend(["--volume", f"{out / 'handoff-manifest.json'}:/harness-code/full-probe-handoff-manifest.json:ro"])
    arguments = [cpu_list if arg == "{cpus}" else arg for arg in profile["arguments"]]
    result.extend([image or IMAGE_CONFIGS[profile["image"]], *arguments])
    return result


def completed_score(task, exit_code, case):
    if exit_code and (task != "youngs" or exit_code != 2):
        raise RuntimeError(f"Native container exited with code {exit_code}. See {case.parent / 'container-exit.json'}")
    if __package__:
        from .score import read_case_score
    else:
        from score import read_case_score
    # Some workers return zero on a startup error. Load Selection can return 2 on a scored miss.
    score = read_case_score(case)
    if exit_code == 2 and score["success"]:
        raise RuntimeError("Load Selection returned exit code 2 with a successful native score")
    return score


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["plan", "check", "run"])
    cli.add_argument("profile", choices=sorted(p.stem for p in PROFILES.glob("*.json")))
    cli.add_argument("--case", help="bind a formal PhysVarBench case ID to this fixture")
    cli.add_argument(
        "--assets", type=Path, required=True, help="this particular fixture's input directory"
    )
    cli.add_argument("--out", type=Path, required=True, help="a fresh native output directory")
    cli.add_argument("--checkpoint", type=Path, help="mount the PhysVarBench closed-loop predictor from Hugging Face")
    cli.add_argument("--sm90-backend", type=Path, help="output directory from cuda/build.py for a Hopper GPU")
    cli.add_argument("--recorded-memory", action="store_true",
                     help="keep the original container memory limits on Hopper")
    cli.add_argument("--image", help="use a locally built runtime image, resolved to its immutable Docker ID")
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--cpus", help="comma-separated available CPU numbers")
    cli.add_argument("--offline", action="store_true", help="disable the container network for cached assets")
    cli.add_argument("--uid", type=int, default=os.getuid() if hasattr(os, "getuid") else 0)
    args = cli.parse_args()
    if args.gpu < 0 or args.uid < 0:
        cli.error("GPU and UID must be nonnegative")
    available = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else list(range(os.cpu_count() or 1))
    )
    profile = json.loads((PROFILES / (args.profile + ".json")).read_text(encoding="utf-8"))
    if args.case:
        row = load_cases().get(args.case)
        if not row or row["profile"] != args.profile:
            cli.error("Case ID does not match the selected launch profile")
        profile = bind_profile(profile, row)
    cpu_count = 8 if profile["task"] == "youngs" else 3
    cpus = args.cpus or ",".join(map(str, available[:cpu_count]))
    if not re.fullmatch(r"\d+(,\d+)*", cpus):
        cli.error("--cpus expects a comma-separated list of CPU numbers")
    selected = [int(cpu) for cpu in cpus.split(",")]
    if len(selected) > cpu_count or len(set(selected)) != len(selected) or not set(selected) <= set(available):
        cli.error(f"--cpus must select one to {cpu_count} distinct CPUs from the available affinity mask")
    assets, out = args.assets.resolve(), args.out.resolve()
    recorded_id = IMAGE_CONFIGS[profile["image"]]
    image_id = args.image or recorded_id
    if args.mode != "plan":
        check_inputs(profile, assets)
        image_id = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image_id], text=True
        ).strip()
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
            raise ValueError("Docker did not return an immutable image ID")
        if args.image is None and image_id != recorded_id:
            raise ValueError("Simulator image does not match the recorded digest")
    command = docker_command(profile, assets, out, args.gpu, cpus, args.uid,
                             hopper=bool(args.sm90_backend) and not args.recorded_memory, image=image_id)
    checkpoint_sha = None
    backend = None
    if args.sm90_backend:
        folder = args.sm90_backend.resolve(strict=True)
        solver = folder
        if profile["task"] == "youngs" and (folder / "youngs").is_dir():
            solver = folder / "youngs"
        backend = json.loads((solver / "build.json").read_bytes())
        library = "libuipc_backend_cuda.so"
        original = assets / profile["input_mounts"]["/phase-native/bin"] / library
        if (backend["architecture"] != "sm_90"
            or backend["source_lock_sha256"] != digest(BASE / "cuda" / ("youngs-lock.json" if profile["task"] == "youngs" else "source-lock.json"))
            or backend["original_backend_sha256"] != digest(original)
            or backend["library_sha256"] != digest(solver / library)):
            cli.error("Hopper backend receipt does not match the library, source lock and recorded fixture")
        command[2:2] = ["--volume", f"{solver / library}:/phase-native/bin/{library}:ro"]
        modules = backend["planner_modules"]
        expected = {"geom_cu", "kinematics_fused_cu", "lbfgs_step_cu", "line_search_cu", "tensor_step_cu"}
        suffix = ".cpython-310-x86_64-linux-gnu.so"
        if set(modules) != {name + suffix for name in expected}:
            cli.error("Hopper backend receipt must include the five cuRobo extensions")
        for name, checksum in modules.items():
            path = folder / "planner/curobo/curobolib" / name
            if digest(path) != checksum:
                cli.error(f"Hopper planner module differs from its build receipt: {name}")
            command[2:2] = ["--volume", f"{path}:/opt/curobo/src/curobo/curobolib/{name}:ro"]
        configs = backend["planner_configs"]
        expected_configs = {"gradient_ik", "gradient_ik_autotune", "gradient_mpc", "gradient_trajopt",
                            "finetune_trajopt", "finetune_trajopt_slow"}
        if set(configs) != {name + ".yml" for name in expected_configs}:
            cli.error("Hopper backend receipt must identify the cuRobo optimizer settings")
        for name, checksum in configs.items():
            path = folder / "planner-configs" / name
            if digest(path) != checksum:
                cli.error(f"Hopper planner configuration differs from its receipt: {name}")
            command[2:2] = ["--volume", f"{path}:/opt/curobo/src/curobo/content/configs/task/{name}:ro"]
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve(strict=True)
        manifest = BASE.parent / "benchmarks/physvarbench/checkpoints.json"
        checkpoint_sha = digest(checkpoint)
        if checkpoint_sha != json.loads(manifest.read_bytes())["closed_loop_evaluation"]["checkpoint_sha256"]:
            cli.error("--checkpoint must be the released closed-loop predictor")
        command[2:2] = ["--volume", f"{checkpoint}:/predictor/seed-20261028/best-checkpoint.pt:ro"]
    if args.offline and "--network=none" not in command:
        command.insert(2, "--network=none")
    if args.mode == "plan":
        print(shlex.join(command))
        return
    if args.mode == "check":
        print(f"Verified {args.profile} inputs and image {image_id}")
        return
    if args.uid != os.getuid():
        cli.error("--uid must match the user launching the simulation")
    out.mkdir(parents=True, exist_ok=False)
    if "contract_sha256" in profile:
        (out / "live-contract.json").write_bytes(contract_bytes(profile, assets))
    if "handoff_manifest_sha256" in profile:
        (out / "handoff-manifest.json").write_text(
            json.dumps(prepare_handoff(profile, assets), indent=2) + "\n", encoding="utf-8"
        )
    (out / "execution-host.json").write_text(json.dumps({
        "case_id": profile["case_id"], "task": profile["task"], "host_uid": args.uid,
        "profile": args.profile, "policy_id": profile["case_parameters"]["policy_id"],
        "seed": profile["case_parameters"]["seed"], "live_contract_sha256": profile.get("contract_sha256"),
        "host_gpu": args.gpu, "host_cpus": selected, "source": "physguide-reproduction",
        "original_handoff_sha256": profile.get("handoff_manifest_sha256"),
        "input_handoff_sha256": digest(assets / "native/full-probe-handoff-manifest.json")
                                if "handoff_manifest_sha256" in profile else None,
        "mounted_checkpoint_sha256": checkpoint_sha,
        "container_memory": next((arg.split("=", 1)[1] if "=" in arg else command[i + 1]
                                  for i, arg in enumerate(command) if arg == "--memory" or arg.startswith("--memory=")), None),
        "native_backend_build": backend,
        "image_id": image_id, "recorded_image_id": recorded_id,
    }, indent=2) + "\n", encoding="utf-8")
    for relative in set(profile["output_mounts"].values()) - {"."}:
        (out / relative).mkdir()
    case = profile["case_parameters"]
    if case["id"] != profile["case_id"] or case["task"] != profile["task"]:
        raise ValueError("Evaluation case and launch profile disagree")
    if profile["task"] == "youngs":
        case_file = out / "integration-case.json"
    else:
        case_file = out / "case/case.json"
        case_file.parent.mkdir(exist_ok=True)
    case_file.write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    command[2:2] = ["--cidfile", str(out / "container.id")]
    completed = subprocess.run(command)
    (out / "container-exit.json").write_text(
        json.dumps({"exit_code": completed.returncode}) + "\n", encoding="utf-8"
    )
    score = completed_score(profile["task"], completed.returncode, out / "case")
    print(json.dumps({"profile": args.profile, "case_id": profile["case_id"],
                      "container_exit": completed.returncode, "success": score["success"]}))


if __name__ == "__main__":
    main()
