"""Compute Table 1 metrics from validation probe recordings and the standalone predictor."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from physguide.data import load_probes, read_index
from physguide.estimator import load_model, predict
from physguide.tasks import TASKS


# Domain widths in native units, in the output order defined by TASKS.
RANGES = {
    "friction": [0.15 - 0.03], "mass": [0.260 - 0.080], "com": [0.080],
    "inertia": [(9795.27 - 1619.27) * 1e-6], "youngs": [85937.5 - 11250],
    "industrial": [0.350 - 0.150, 0.08 / 0.15 - 0.15],
    "payload": [0.400 - 0.200, 0.040], "inhand": [0.70 - 0.30, 0.030],
}


def evaluate(task, rows, model, root, device):
    by_group = defaultdict(list)
    for row in rows:
        prediction = predict(model, task, load_probes(row, root), device)
        errors = [abs(prediction[key] - row["labels"][key]) for key in TASKS[task]["properties"]]
        normalized = np.array(errors) / RANGES[task]
        by_group[row["group_id"]].append([normalized, normalized <= 0.02])
    if not by_group:
        raise ValueError(f"Missing validation data for {task}")
    nmae, accuracy = 100 * np.mean([np.mean(v, axis=0) for v in by_group.values()], axis=(0, 2))
    return {"episodes": len(rows), "configurations": len(by_group), "nmae_pct": nmae, "acc_2pct": accuracy}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--index", type=Path, default=Path(__file__).parent / "indexes/probes.jsonl")
    parser.add_argument("--task", choices=sorted(TASKS))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model = load_model(args.checkpoint, args.device)
    rows = read_index(args.index)
    results = []
    for task in ([args.task] if args.task else TASKS):
        selection = [row for row in rows if row["task"] == task and row["split"] == "validation"]
        if len(selection) != 75:
            raise ValueError(f"Expected 75 validation episodes for {task}, found {len(selection)}")
        result = evaluate(task, selection, model, args.root, args.device)
        print(json.dumps({"task": task, **result}, allow_nan=False), flush=True)
        results.append(result)
    if not args.task:
        print(json.dumps({"macro": {k: np.mean([r[k] for r in results]) for k in ("nmae_pct", "acc_2pct")}}))


if __name__ == "__main__":
    main()
