# Simulation data

[Hugging Face dataset](https://huggingface.co/datasets/XiyuZhu/PhysVarBench) · [Index definitions](../benchmarks/physvarbench/README.md) · [Estimator training](../README.md#property-estimation)

Install the Python package and download only the parts needed for your experiment. Run from the repository root.

```bash
python -m pip install . huggingface_hub
hf download XiyuZhu/PhysVarBench --repo-type dataset --include "probe/**" --local-dir datasets/PhysVarBench
hf download XiyuZhu/PhysVarBench --repo-type dataset --include "expert/**" --local-dir datasets/PhysVarBench
```

## Active probes

Each task has 150 training and 75 validation episodes. The 1,800 episodes contain 2,475 probe windows. Each row in `indexes/probes.jsonl` includes the task, split, repeat, group, physical labels, and paths and checksums for the recorded inputs. Preserve the assigned splits and group repeated measurements by configuration. [Offline evaluation](reproduction.md#offline-estimation)

## Expert actions

Each task has 100 training and 5 validation episodes. Use `indexes/experts.jsonl` for paths, SHA-256 checksums and sample rates. Inspect both released action formats on CPU.

```bash
python -m physguide expert examples/expert/shared13.npz
python -m physguide expert examples/expert/inertia.jsonl
```

Seven tasks have one 30 Hz command per 30 Hz observation. Inertial Reorientation has four 120 Hz commands per 30 Hz observation. Use `actions[action_bounds[i]:action_bounds[i+1]]` for observation `i`. The final interval may contain fewer commands. [Reader implementation](../src/physguide/data.py)

## Predictor weights

`download_reference.py` fetches both checkpoints and eight small reference cases. Use `physguide.pt` for the standalone estimator and `closed-loop.pt` for simulation. Policy weights are provided by the evaluator. The data and predictor checkpoints are released under CC BY 4.0.
