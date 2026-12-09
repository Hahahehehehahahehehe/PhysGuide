import argparse
from collections import Counter
import json
from pathlib import Path

from .data import expert_actions, load_probes, read_index


def main():
    cli = argparse.ArgumentParser(prog="physguide")
    commands = cli.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="check IDs and split groups; count episodes by task")
    index.add_argument("path", type=Path)
    expert = commands.add_parser("expert", help="inspect aligned expert actions")
    expert.add_argument("path", type=Path)
    run = commands.add_parser("predict", help="predict properties for one episode")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--episode", type=Path, help="single JSON episode descriptor")
    source.add_argument("--index", type=Path, help="release probe JSONL index, used with --id")
    run.add_argument("--id")
    run.add_argument("--root", type=Path, help="root for paths in the descriptor or index")
    run.add_argument("--checkpoint", required=True, type=Path)
    run.add_argument(
        "--trained", action="store_true", help="use a checkpoint written by physguide.train"
    )
    run.add_argument("--device", default="cpu")
    run.add_argument(
        "--reference", type=Path, help="check the result against an archived prediction"
    )
    args = cli.parse_args()
    if args.command == "index":
        rows = read_index(args.path)
        counts = Counter((r["task"], r["split"]) for r in rows)
        value = {
            "episodes": len(rows),
            "counts": {"/".join(k): n for k, n in sorted(counts.items())},
        }
    elif args.command == "expert":
        series = expert_actions(args.path)
        value = {
            "action_hz": series["action_hz"],
            "observation_hz": series["observation_hz"],
            "actions": list(series["actions"].shape),
            "observations": len(series["action_bounds"]) - 1,
            "first_action_slice": series["action_bounds"][:2].tolist(),
        }
    else:
        from .estimator import load_model, predict

        if args.episode:
            row = json.loads(args.episode.read_text(encoding="utf-8"))
            root = args.root if args.root is not None else args.episode.parent
        else:
            if not args.id or args.root is None:
                cli.error("--index requires both --id and --root")
            row = next((r for r in read_index(args.index) if r["id"] == args.id), None)
            if row is None:
                cli.error("ID absent from index")
            root = args.root
        probes = load_probes(row, root)
        prediction = predict(
            load_model(args.checkpoint, args.device, trained=args.trained),
            row["task"],
            probes,
            args.device,
        )
        value = {"id": row["id"], "task": row["task"], "prediction": prediction}
        if args.reference:
            ref = json.loads(args.reference.read_text(encoding="utf-8"))
            if row["id"] != ref["id"] or list(prediction) != ref["properties"]:
                cli.error("Reference identity or property order differs")
            errors = [
                abs(p - q) for p, q in zip(prediction.values(), ref["prediction"], strict=True)
            ]
            value["max_absolute_error"] = max(errors)
            if not value["max_absolute_error"] <= ref["absolute_tolerance"]:
                cli.exit(1, json.dumps(value) + "\n")
    print(json.dumps(value, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
