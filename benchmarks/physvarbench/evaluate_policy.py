"""Run formal PhysVarBench cases sequentially on one GPU, or plan them on CPU."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from aggregate_results import ROOT, aggregate, latest, read, status, verify_episode, write
from simulator.cases import INDEX_SHA256, TASKS, bind_profile, contract_bytes, load_cases
from simulator.launch import PROFILES, digest


def select(cases, task, ids, limit, shard):
    if ids:
        if len(set(ids)) != len(ids) or any(cid not in cases for cid in ids):
            raise ValueError("Duplicate or unknown --case")
        if task != "all" and any(cases[cid]["task"] != task for cid in ids):
            raise ValueError("--case does not belong to --task")
    rows = [row for cid, row in cases.items() if (not ids or cid in ids)
            and task in ("all", row["task"])]
    match = re.fullmatch(r"(\d+)/(\d+)", shard)
    if not match or not 0 <= int(match[1]) < int(match[2]):
        raise ValueError("Use a zero-based shard, e.g. 0/4")
    selected = rows[:limit][int(match[1])::int(match[2])]
    if not selected:
        raise ValueError("No cases selected")
    return selected


def simulator_command(args, row, directory, mode):
    name = row["profile"]
    cmd = [sys.executable, str(ROOT / "simulator/launch.py"), mode, name, "--case", row["id"],
           "--assets", str(args.assets / name), "--gpu", str(args.gpu), "--checkpoint", str(args.checkpoint),
           "--out", str(directory)]
    for option in ("cpus", "image", "sm90_backend"):
        value = getattr(args, option)
        if option == "cpus" and value and row["task"] != "youngs":
            value = ",".join(value.split(",")[:3])
        if value:
            cmd.extend(["--" + option.replace("_", "-"), str(value)])
    return cmd


def policy_command(args, row, directory):
    return ["node", str(ROOT / "harness/cli.mjs"), "run", row["task"], "--case", row["id"],
            "--policy", args.provider, "--budget", args.budget, "--python", sys.executable,
            "--case-dir", str(directory / "case"), "--out", str(directory / "policy")]


def preflight(args, rows):
    templates = {}
    for row in rows:
        name = row["profile"]
        if name not in templates:
            templates[name] = read(PROFILES / (name + ".json"))
            subprocess.run(simulator_command(args, row, args.run_dir or Path("runs/check"), "check"), check=True)
        profile = bind_profile(templates[name], row)
        if "contract_sha256" in profile:
            contract_bytes(profile, args.assets / name)


@contextmanager
def exclusive(root):
    # Linux advisory locks are released on process exit, including an interrupted run.
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stop(proc):
    if proc and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            pass


def execute(args, row, directory, protocol):
    worker = agent = None
    with (directory.parent / (directory.name + ".log")).open("w") as log:
        def start(command):
            return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            worker = start(simulator_command(args, row, directory, "run"))
            deadline = time.monotonic() + args.startup_timeout
            ready = directory / "case/live-mailbox/ready.json"
            while not ready.is_file():
                if worker.poll() is not None:
                    raise RuntimeError(f"Simulator exited before readiness ({worker.returncode})")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Simulator did not publish its mailbox")
                time.sleep(0.5)
            agent = start(policy_command(args, row, directory))
            while agent.poll() is None and worker.poll() is None:
                time.sleep(0.5)
            if worker.returncode not in (None, 0):
                raise RuntimeError(f"Simulator launcher failed ({worker.returncode})")
            if agent.wait(timeout=args.finish_timeout):
                raise RuntimeError(f"Policy failed ({agent.returncode})")
            if worker.wait(timeout=args.finish_timeout):
                raise RuntimeError(f"Simulator launcher failed ({worker.returncode})")
            return verify_episode(directory, row, protocol)
        finally:
            stop(agent)
            if worker and worker.poll() is None:
                try:
                    cid = directory / "container.id"
                    if cid.is_file() and re.fullmatch("[0-9a-f]{64}", cid.read_text().strip()):
                        subprocess.run(["docker", "stop", "--time", "10", cid.read_text().strip()],
                                       stdout=log, stderr=log, timeout=45, check=False)
                finally:
                    stop(worker)


def run(args, rows, protocol):
    root = args.run_dir
    plan = {"protocol": protocol, "ids": [r["id"] for r in rows]}
    manifest = root / "run.json"
    if manifest.exists():
        if not args.resume or read(manifest) != plan:
            raise ValueError("Use a new run directory or --resume with exactly the original selection and settings")
    else:
        if args.resume or any(f.name != ".lock" for f in root.iterdir()):
            raise ValueError("Expected a fresh directory or an existing run.json for --resume")
        write(manifest, plan)
    for number, row in enumerate(rows, 1):
        cid = row["id"]
        previous = latest(root, cid)
        state = status(previous, row, protocol)
        if state in ("success", "failure") or (state != "pending" and not args.retry_errors):
            print(f"[{number}/{len(rows)}] {cid} kept {state}", flush=True)
            continue
        attempt = int(previous.name.split("-")[-1]) + 1 if previous else 1
        directory = root / "cases" / cid / f"attempt-{attempt:04d}"
        directory.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{number}/{len(rows)}] {cid} {directory.name}", flush=True)
        try:
            success = execute(args, row, directory, protocol)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
            directory.mkdir(exist_ok=True)
            write(directory / "batch-result.json", dict(id=cid, status="error", error=str(exc)))
            print(f"{cid} failed to execute: {exc}", file=sys.stderr)
            if not args.keep_going:
                break
        else:
            write(directory / "batch-result.json", dict(id=cid, status="completed", success=success))
    report = aggregate([root], root)
    print(json.dumps(report, indent=2))
    return int(report["completed"] != report["selected"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("all", *TASKS), default="all")
    parser.add_argument("--case", action="append", help="repeat to select specific formal IDs")
    parser.add_argument("--limit", type=int, help="first N selected cases before sharding")
    parser.add_argument("--shard", default="0/1", help="zero-based I/N, use separate run directories")
    parser.add_argument("--policy", choices=("physguide", "custom"), default="physguide")
    parser.add_argument("--budget", choices=("paper", "bounded"), default="paper")
    parser.add_argument("--assets", type=Path, default=Path("runtime/fixtures"))
    parser.add_argument("--checkpoint", type=Path, default=Path("datasets/PhysVarBench/weights/closed-loop.pt"))
    parser.add_argument("--image", default="physguide-runtime:4.5", help="Docker image tag or immutable ID")
    parser.add_argument("--sm90-backend", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cpus")
    parser.add_argument("--startup-timeout", type=int, default=900, help="seconds to wait for mailbox readiness")
    parser.add_argument("--finish-timeout", type=int, default=900, help="seconds for the second process to exit")
    parser.add_argument("--run-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the selected IDs without Docker or a model")
    mode.add_argument("--check", action="store_true", help="validate installed assets without starting episodes")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-errors", action="store_true", help="with --resume, retry errors and interrupted cases")
    parser.add_argument("--keep-going", action="store_true", help="continue after an infrastructure error")
    args = parser.parse_args()
    args.provider = "codex" if args.policy == "physguide" else "chat"
    if (args.limit is not None and args.limit < 1) or min(args.startup_timeout, args.finish_timeout) <= 0:
        parser.error("Limits and timeouts must be positive")
    try:
        rows = select(load_cases(), args.task, args.case, args.limit, args.shard)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps([{"id": r["id"], "task": r["task"], "profile": r["profile"]} for r in rows], indent=2))
        return 0
    if args.check:
        preflight(args, rows)
        print(f"Validated {len(rows)} cases")
        return 0
    if not args.run_dir or (args.retry_errors and not args.resume):
        parser.error("Specify --run-dir for execution. Retrying errors requires --resume.")
    model = "gpt-6.1-sol" if args.provider == "codex" else os.getenv("PHYSGUIDE_MODEL")
    if args.provider == "chat" and not (model and os.getenv("PHYSGUIDE_CHAT_URL")):
        parser.error("Custom policy requires PHYSGUIDE_MODEL and PHYSGUIDE_CHAT_URL")
    preflight(args, rows)
    image = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", args.image],
                                    text=True).strip()
    args.image = image
    protocol = dict(split_sha256=INDEX_SHA256, model=model, provider=args.provider, budget=args.budget, image=image,
                    backend=digest(args.sm90_backend / "build.json") if args.sm90_backend else "default")
    with exclusive(args.run_dir):
        return run(args, rows, protocol)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())
