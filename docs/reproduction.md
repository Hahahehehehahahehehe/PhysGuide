# Reproduce PhysGuide

Run commands in the repository root with Python 3.11 or later. The estimator and the closed-loop policy use different checkpoints. To verify the downloads before running live episodes, follow [Property Estimation](../README.md#property-estimation).

## Offline estimation

The [Table 1 evaluator](../benchmarks/physvarbench/evaluate_estimator.py) reads the standalone predictor and the labeled validation probes. It needs neither the simulator nor an agent. Downloading all probes also provides the training split.

```bash
python -m pip install ".[estimator]" huggingface_hub
python benchmarks/physvarbench/download_reference.py --root datasets/PhysVarBench
hf download XiyuZhu/PhysVarBench --repo-type dataset --include "probe/**" --local-dir datasets/PhysVarBench
python benchmarks/physvarbench/evaluate_estimator.py --root datasets/PhysVarBench \
    --checkpoint datasets/PhysVarBench/weights/physguide.pt --device cuda
```

Expect 75 validation episodes per task. The evaluator averages repeated measurements within each configuration and reports normalized mean absolute error and accuracy within 2% of the property range. [Data and training splits](dataset.md)

## Closed-loop evaluation

1. [Install the simulator](environment.md) through the all-task installation step. The batch runner uses Linux, the local image `physguide-runtime:4.5`, `runtime/fixtures/`, and `datasets/PhysVarBench/weights/closed-loop.pt`. Each path can be set explicitly with `--image`, `--assets`, or `--checkpoint`. The launcher checks the released weight digest.
2. Install Node.js 24 on the same host and run `npm ci --prefix harness`. [Sign in with your own GPT account](policy-service.md) or [configure another policy](custom_policy.md). To use a separate GPT host, follow the manual SSH procedure in the policy guide.
3. Check the installation. The first command selects cases without accessing Docker. The second verifies the actual image and fixtures without launching any episodes. For Hopper, include the [additional backend flag](simulation.md#h200) on all checks and live runs.

```bash
python benchmarks/physvarbench/evaluate_policy.py --task com --limit 2 --dry-run
python benchmarks/physvarbench/evaluate_policy.py --task all --check
```

### Run one case

The runner starts the simulator, waits for its mailbox, invokes the matching policy, and waits for both processes to finish. Live runs use your account or configured model service and can incur inference charges. Store outputs on a volume with space for sensor recordings. Keep the license environment variables from the installation guide in the current shell.

```bash
python benchmarks/physvarbench/evaluate_policy.py --policy physguide \
    --case ale61-com-002-17e9680b --gpu 0 --run-dir runs/beam
python benchmarks/physvarbench/aggregate_results.py runs/beam
```

Read `runs/beam/episodes.csv` to see the verdict. A physical miss is a completed trial. Process or service errors have a separate status and a nonzero batch exit code.

### Run the full split

Each task has 100 formal conditions. A single GPU can process them sequentially. The full run makes live policy calls and can generate large sensor archives. Check disk space after the first episode before scaling up.

```bash
python benchmarks/physvarbench/evaluate_policy.py --policy physguide --task all --run-dir runs/full
python benchmarks/physvarbench/aggregate_results.py runs/full --require-complete
```

Use `--task friction` to select a task, repeat `--case ID` for individual trials, or use `--limit N` for the first N selected cases in index order. A different GPU or simulator backend can change contact dynamics, sensor timing and downstream estimates. Report your model, budget, image, GPU, and coverage alongside success rates.

### Resume and debug

Use the original command with `--resume`. Both successes and physical misses are preserved. By default the runner stops on the first infrastructure error. Use `--keep-going` to continue with other IDs. The runner never automatically retries a physical miss.

```bash
python benchmarks/physvarbench/evaluate_policy.py --policy physguide --task all --run-dir runs/full --resume
```

If a service failed or a process was interrupted, inspect the log under `cases/<id>/attempt-*.log` and verify that the previous worker has stopped. Add `--retry-errors` to the resume command to allow a fresh attempt for errors and unfinished trials. Previous attempts stay on disk. Use a fresh directory when changing the split, model, budget, backend or image.

### Split across GPUs

Use separate directories and disjoint CPU assignments on the same machine. The following example assumes logical CPUs 0–15 are available. Start one command per terminal. Shard numbering starts at zero. The runner selects every Nth entry after filtering and applying the optional limit.

```bash
python benchmarks/physvarbench/evaluate_policy.py --shard 0/2 --gpu 0 --cpus 0,1,2,3,4,5,6,7 --run-dir runs/shard0
python benchmarks/physvarbench/evaluate_policy.py --shard 1/2 --gpu 1 --cpus 8,9,10,11,12,13,14,15 --run-dir runs/shard1
python benchmarks/physvarbench/aggregate_results.py runs/shard0 runs/shard1 --out runs/combined --require-complete
```

Load Selection uses the full CPU list. The other workers take the first three CPUs from the list.

[Scoring and output files](../benchmarks/physvarbench/README.md) · [Manual simulator commands](simulation.md) · [Custom policies](custom_policy.md)
