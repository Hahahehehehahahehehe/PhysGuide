"""Download the pretrained predictor and the eight validation cases used by physguide.verify."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen


BASE = Path(__file__).resolve().parent
REVISION = "d85cce452759a3038f2118872bf3a09bfa504716"
BASE_URL = f"https://huggingface.co/datasets/XiyuZhu/PhysVarBench/resolve/{REVISION}"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(root, name, expected):
    path = root / name
    if path.is_file() and sha256(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        with urlopen(f"{BASE_URL}/{quote(name)}?download=true", timeout=90) as source, temp.open("wb") as out:
            shutil.copyfileobj(source, out, length=1024 * 1024)
        if sha256(temp) != expected:
            raise ValueError(f"Downloaded file has the wrong SHA-256: {name}")
        temp.replace(path)
        print(f"Verified {name}", flush=True)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/PhysVarBench"))
    args = parser.parse_args()
    references = json.loads((BASE / "reference-predictions.json").read_bytes())["validation"]
    index = {
        row["id"]: row
        for row in map(json.loads, (BASE / "indexes/probes.jsonl").read_bytes().splitlines())
    }
    pins = json.loads((BASE / "checkpoints.json").read_bytes())
    paths = {
        "weights/physguide.pt": pins["checkpoint_sha256"],
        "weights/closed-loop.pt": pins["closed_loop_evaluation"]["checkpoint_sha256"],
    }
    for task, ref in references.items():
        row = index[ref["id"]]
        if row["task"] != task or row["split"] != "validation":
            raise ValueError(f"Invalid reference for {task}")
        paths.update((entry["path"], entry["sha256"]) for entry in row["inputs"].values())
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(download, args.root, name, digest) for name, digest in paths.items()]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
