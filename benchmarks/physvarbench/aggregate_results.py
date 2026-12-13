"""Audit PhysVarBench runs and report coverage before reporting a benchmark score."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from simulator.cases import INDEX_SHA256, TASKS, load_cases
from simulator.launch import completed_score

CHECKPOINT = json.loads((Path(__file__).parent / "checkpoints.json").read_bytes())[
    "closed_loop_evaluation"]["checkpoint_sha256"]


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verify_episode(directory, row, protocol):
    """Require a successfully terminated policy and a matching native physical verdict."""
    host = read(directory / "execution-host.json")
    policy = read(directory / "policy/policy-result.json")
    for record in (host, policy):
        if (record["case_id"], record["task"], record["policy_id"]) != (
                row["id"], row["task"], row["policy_id"]):
            raise ValueError("Policy, simulator and test split disagree")
    if (host["profile"] != row["profile"] or host["seed"] != row["condition"]["seed"]
            or host["image_id"] != protocol["image"]
            or host["mounted_checkpoint_sha256"] != CHECKPOINT
            or host["live_contract_sha256"] != row.get("contract_sha256")):
        raise ValueError("Unexpected runtime binding")
    case = read(directory / ("integration-case.json" if row["task"] == "youngs" else "case/case.json"))
    if case["id"] != row["id"] or any(case.get(k) != v for k, v in row["condition"].items()):
        raise ValueError("Worker inputs do not match the selected condition")
    bounded = protocol["budget"] == "bounded"
    budget = dict(decision_calls=128 if bounded else None, assistant_turns=128 if bounded else None,
                  policy_wall_s=1200 if bounded else None, max_actions_per_chunk=2)
    if (policy["provider"] != protocol["provider"] or policy["model"] != protocol["model"]
            or policy["budget"] != budget or (policy["provider"] == "codex" and policy["reasoning_effort"] != "medium")
            or policy["terminal"].get("termination_reason") in {"provider_or_session_failure", "policy_service_error"}):
        raise ValueError("Policy settings or completion do not match the run")
    code = read(directory / "container-exit.json")["exit_code"]
    if type(code) is not int:
        raise ValueError("Invalid container status")
    return completed_score(row["task"], code, directory / "case")["success"]


def latest(root, cid):
    attempts = (p for p in (root / "cases" / cid).glob("attempt-*")
                if p.is_dir() and p.name.removeprefix("attempt-").isdigit())
    return max(attempts, default=None, key=lambda p: int(p.name.split("-")[-1]))


def status(directory, row, protocol):
    if directory is None:
        return "pending"
    path = directory / "batch-result.json"
    if not path.is_file():
        return "unfinished"
    record = read(path)
    if record["id"] != row["id"]:
        raise ValueError(f"Misfiled result in {directory}")
    if record["status"] == "error":
        return "error"
    success = verify_episode(directory, row, protocol)
    if record["status"] != "completed" or record["success"] is not success:
        raise ValueError(f"Invalid result in {directory}")
    return "success" if success else "failure"


def summarize(episodes):
    scores = {}
    for task in TASKS:
        counts = Counter(item["status"] for item in episodes if item["task"] == task)
        total = sum(counts.values())
        done = counts["success"] + counts["failure"]
        scores[task] = dict(selected=total, completed=done, success=counts["success"], failure=counts["failure"],
                            errors=counts["error"], unfinished=counts["unfinished"], pending=counts["pending"],
                            success_pct=100 * counts["success"] / done if done else None)
    complete = all(stats["completed"] == 100 for stats in scores.values())
    return dict(selected=len(episodes), completed=sum(s["completed"] for s in scores.values()),
                expected=800, tasks=scores, complete=complete,
                macro_success_pct=sum(s["success_pct"] for s in scores.values()) / 8 if complete else None)


def aggregate(roots, out):
    cases = load_cases()
    protocol = None
    episodes = {}
    for root in roots:
        run = read(root / "run.json")
        if run["protocol"]["split_sha256"] != INDEX_SHA256 or (
                protocol is not None and run["protocol"] != protocol):
            raise ValueError("Cannot combine different test splits, models, budgets or runtime configurations")
        protocol = run["protocol"]
        for cid in run["ids"]:
            if cid in episodes or cid not in cases:
                raise ValueError(f"Duplicate or unknown case {cid}")
            row = cases[cid]
            directory = latest(root, cid)
            state = status(directory, row, protocol)
            episodes[cid] = dict(id=cid, task=row["task"], profile=row["profile"],
                                 status=state, attempt=directory.name if directory else "")
    report = dict(protocol=protocol, **summarize(list(episodes.values())))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "episodes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "task", "profile", "status", "attempt"])
        writer.writeheader()
        writer.writerows(episodes[k] for k in sorted(episodes))
    write(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="one run or several non-overlapping shards")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--require-complete", action="store_true", help="exit nonzero unless all 800 cases finished")
    args = parser.parse_args()
    if len(args.runs) > 1 and not args.out:
        parser.error("Set --out to a separate report directory when combining shards")
    if len(args.runs) > 1 and args.out.resolve() in {p.resolve() for p in args.runs}:
        parser.error("Choose a separate report directory for combined shards")
    report = aggregate(args.runs, args.out or args.runs[0])
    print(json.dumps(report, indent=2))
    if args.require_complete and not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
