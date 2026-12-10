"""Compare the released checkpoint with the first archived validation case of each task."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import file_sha256, load_probes, read_index
from .estimator import load_model, predict


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--index", type=Path, default=Path("benchmarks/physvarbench/indexes/probes.jsonl"))
    cli.add_argument(
        "--references", type=Path, default=Path("benchmarks/physvarbench/reference-predictions.json")
    )
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    scores = json.loads(args.references.read_text(encoding="utf-8"))
    if file_sha256(args.checkpoint) != scores["checkpoint_sha256"]:
        cli.error("The reference predictions belong to a different checkpoint")
    model = load_model(args.checkpoint, args.device)
    rows = {r["id"]: r for r in read_index(args.index)}
    for task, ref in sorted(scores["validation"].items()):
        row = rows[ref["id"]]
        if row["task"] != task or row["split"] != "validation":
            raise ValueError("Reference is not a matching validation episode")
        actual = predict(model, task, load_probes(row, args.root), args.device)
        np.testing.assert_allclose(
            list(actual.values()),
            ref["prediction"],
            rtol=scores["relative_tolerance"],
            atol=scores["absolute_tolerance"],
        )
        print(json.dumps({"id": row["id"], "task": task, "prediction": actual}), flush=True)


if __name__ == "__main__":
    main()
