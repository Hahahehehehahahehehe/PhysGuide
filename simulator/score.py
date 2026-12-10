"""Recompute the COM goal from a measured trace, or inspect a completed native episode."""

import argparse
import gzip
import json
import math
from pathlib import Path

if __package__:
    from .scoring.com import score_balance
else:
    from scoring.com import score_balance


def replay_balance(descriptor):
    meta = json.loads(descriptor.read_text(encoding="utf-8"))
    stable = 0.0
    score = None
    ticks = 0
    with gzip.open(descriptor.parent / meta["trace"], "rt", encoding="utf-8") as stream:
        for line in stream:
            ticks += 1
            measurements = json.loads(line)
            score = score_balance(*measurements, stable_for=stable, **meta["kwargs"])
            stable = stable + meta["control_dt_s"] if score["instantaneously_valid"] else 0.0
            score["stable_for_s"] = stable
            score["success"] = (
                score["instantaneously_valid"]
                and stable >= meta["kwargs"]["settings"]["stable_duration_s"]
            )
    if score is None:
        raise ValueError("Empty evaluator trace")
    wanted = meta["expected"]
    if (
        score["success"] != wanted["success"]
        or score["instantaneously_valid"] != wanted["instantaneously_valid"]
        or not math.isclose(stable, wanted["stable_for_s"], abs_tol=1e-10)
        or any(
            abs(a - b) > 1e-9
            for a, b in zip(
                score["projected_com_error_xy_m"], wanted["projected_com_error_xy_m"], strict=True
            )
        )
    ):
        raise ValueError("Recomputed balance score differs from the archived result")
    return {"id": meta["id"], "ticks": ticks, **score}


def read_case_score(case):
    for name in ("error.json", "status.json", "result.json"):
        path = case / name
        if path.is_file():
            record = json.loads(path.read_bytes())
            if record.get("error") or record.get("state") in {"failed", "error"}:
                raise ValueError(f"Native evaluation failed in {name}: {record.get('error', record.get('state'))}")
    path = case / "live-task-score.json"
    if path.is_file():
        score = json.loads(path.read_bytes())
        if type(score.get("success")) is bool:
            return score
    # Load Selection writes its terminal verdict with the same-scene agent record.
    result = case / "result.json"
    agent = case / "agent-result.json"
    if result.is_file() and agent.is_file():
        terminal = json.loads(result.read_bytes())
        live = json.loads(agent.read_bytes())
        success = terminal.get("main_success")
        if (terminal.get("state") == "complete" and type(success) is bool
                and live.get("main_success") is success and live.get("policy_kind") == "live_agent"):
            return {"success": success, "score": terminal.get("score"), "selected_weight": live.get("selected_weight")}
    raise ValueError(f"Missing completed native score in {case}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    one = cli.add_mutually_exclusive_group(required=True)
    one.add_argument("--balance-trace", type=Path)
    one.add_argument("--native-score", type=Path, help="native task's live-task-score.json")
    one.add_argument("--case-dir", type=Path, help="completed native case directory for any task")
    args = cli.parse_args()
    if args.balance_trace:
        value = replay_balance(args.balance_trace)
    elif args.case_dir:
        value = read_case_score(args.case_dir)
    else:
        value = json.loads(args.native_score.read_bytes())
        if type(value.get("success")) is not bool:
            raise ValueError("Native score has no boolean physical success verdict")
    print(json.dumps(value, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
