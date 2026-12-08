# PhysGuide

**PhysGuide: Steering Robotic Actions through Active Physical Perception**

Xiyu Zhu¹*, Yunfan Lou²*, Boxian Yao¹*, Weile Li³⁴, Zinuo Jin¹, Xuan Han¹, and Zhibo Pang¹†

¹ Peking University · ² National University of Singapore · ³ ShanghaiTech University · ⁴ Institute of AI for Industries

\* Equal contribution. † Corresponding author. [zhibo.pang@pku.edu.cn](mailto:zhibo.pang@pku.edu.cn)

PhysGuide estimates object properties from synchronized visual and tactile observations of active probes. A policy can request a probe, read its property estimate, and act in the same simulated scene. PhysVarBench covers eight tasks with scalar or paired physical properties.

| Task | Probe or probes | Estimated quantity |
| --- | --- | --- |
| Friction | Friction | Track friction coefficient |
| Center of mass | Center of mass | Signed center-of-mass offset along local X (m) |
| Mass | Mass | Mass (kg) |
| Inertia | Inertia | Shaft inertia (kg·m²) |
| Young’s modulus | Young’s modulus | Young’s modulus (Pa) |
| Industrial transfer | Mass, friction | Mass and track friction |
| Payload balance | Mass, center of mass | Mass and center-of-mass offset |
| In-hand manipulation | Friction, center of mass | Finger–object friction and center-of-mass offset |

## Run the bundled examples

Use Python 3.11. The data readers and the scoring example run on CPU. Node.js is needed only for the policy harness. Run these commands from the repository root.

```sh
python -m pip install .
python -m physguide index metadata/probes.jsonl
python -m physguide index metadata/experts.jsonl
python -m physguide expert examples/expert/shared13.npz
python -m physguide expert examples/expert/inertia.jsonl
python simulator/score.py --balance-trace examples/balance-score/episode.json
node harness/cli.mjs describe friction
```

Both expert examples contain 330 observation intervals. The COM example has 330 shared13 commands. The inertia example has 1,320 native commands, four per observation. The scoring example recomputes a successful balance from 1,028 measured ticks and a final stable interval of 0.75833 s.

## Reproduce an E93 prediction

Install the estimator dependencies and place the E93 checkpoint at `e93.pt`. The loader verifies its full SHA-256 before loading the tensor state. The checkpoint and full data are separate release artifacts. Their public download revisions are pending.

```sh
python -m pip install ".[estimator]"
python -m physguide predict --episode examples/friction/episode.json --checkpoint e93.pt --reference examples/friction/reference.json
```

For validation episode `c03-r1-friction-v001`, the archived E93 friction estimate is **0.0299081709**. The command exits with an error if the absolute deviation exceeds 0.00001. The sample contains the measured 24-frame input. The target and archived prediction are in the separate reference file. Use `--device cuda` for GPU inference.

| Artifact | Identity |
| --- | --- |
| E93 checkpoint | `d36757da07350a20620ae027c76eafe9f88325b4950e973413ef8dcff36cf457` |
| Frame policy | `stage_priority24_c03_v2` |
| Model | 49,431,179 parameters, 11 atomic protocols, 5 token streams |
| Validation example | 2 camera views and 2 tactile views, optical flow for each view, marker displacement and reference, frame mask and measured time |

The H200 estimator check used Python 3.11.14, PyTorch 2.7.1 with CUDA 12.6, torchvision 0.22.1, NumPy 1.26.4, Pillow 12.0.0 and OpenCV 4.11.0.86. The GPU driver was 560.35.05. For that environment install the matching PyTorch wheels first, then apply the pinned Python dependencies. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -c environments/h200.txt ".[estimator]"
```

## Read the full simulation data

`metadata/probes.jsonl` identifies 1,800 episodes, with 1,200 training and 600 validation episodes across 2,475 atomic windows. `metadata/experts.jsonl` identifies 840 expert episodes, with 800 training and 40 validation episodes. Each entry preserves the task, original episode ID, split, physical configuration group, file hash and portable path under the dataset root.

The public directory layout for raw probes is `probe/TASK/ID/ATOM.npz`. The reader checks the file hash, reconstructs the 24 native indices for the task and confirms them against the index. RGB, flow and tactile markers share the selected timestamps. Expert files use `expert/TASK/ID/actions.npz` for shared13 and `expert/inertia/ID/actions.jsonl` for inertia. Indexing `actions[action_bounds[i]:action_bounds[i+1]]` returns the native commands for observation interval `i`. The NPZ reader also returns the recorded dimension masks, center, scale, proprioception and tick indices.

```sh
python -m physguide predict --index metadata/probes.jsonl --root datasets/PhysVarBench --id c03-r1-friction-v001 --checkpoint e93.pt
```

## Train the estimator

Supply the raw windows under the indexed paths and torchvision’s ResNet-18 IMAGENET1K_V1 initialization. The trainer verifies the initialization checksum, fits marker and target statistics on the training split, accumulates one example from each of the eight tasks per update, and selects a checkpoint by group-averaged validation Smooth L1. The original job distributed tasks across two devices. The portable trainer accumulates the same eight task losses on one device. Training trajectories can differ with device count and floating-point reduction order. [ResNet-18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

```sh
python -m physguide.train --index metadata/probes.jsonl --root datasets/PhysVarBench --imagenet resnet18-f37072fd.pth --out runs/training --device cuda
python -m physguide predict --episode examples/friction/episode.json --trained --checkpoint runs/training/best.pt
```

Use a new output directory for each training run. It contains `best.pt` and `history.jsonl`.

## Run the policy harness and native scoring

The harness includes the prompt, action schema, observation filter and decision budget used by the simulated policy. The release maps 800 historical episodes to their recorded policy, native code and controller IDs. It preserves seven distinct public policy implementations across 17 historical policy IDs and nine native snapshots. The eight task profiles include two historical revisions for in-hand manipulation. The `--case` option selects the historical policy for a given episode.

```sh
node harness/cli.mjs describe inhand --case ale61-inhand-019-0959ab65 --prompt
python simulator/launch.py plan com --assets fixtures/com --out runs/native-com
```

The native simulation needs its matching image and fixture inputs. The runner supports a multimodal tool-calling policy through a configurable Chat Completions endpoint. The native replay instructions cover the fixed seed, mount layout, two-process launch and scoring outputs. [Native simulation guide](simulator/README.md)

## Reproduction record

With the full probe dataset and E93 checkpoint, reproduce the eight-case check from the repository root.

```sh
python -m physguide.verify --root datasets/PhysVarBench --checkpoint e93.pt --device cuda
```

One validation episode per task was read from the original simulation windows and run through the released E93 checkpoint, on both CPU and an NVIDIA H200. All 11 outputs agreed with the archived predictions within `rtol=1e-4, atol=1e-6`. All eight input tensors reconstructed from the compact friction example matched those decoded from the full window. A separate single-device training check used two training episodes and one validation episode per task and reloaded the new checkpoint.

The historical closed-loop cohort used a separate estimator. Of 800 episodes, 799 have prediction receipts identifying E130 and one lacks a predictor digest. Cite those runs separately from the E93 estimator validation. Inputs and project-native source pins for all nine simulator startup recipes were checked against the retained fixtures. Full simulation cold starts with the publication package are pending.

## Citation and distribution

The publication candidate was prepared on 8 December 2026. Author order, affiliations and correspondence are recorded in the citation file. [Citation](CITATION.cff)

The original PhysGuide source code is licensed under the Apache License, Version 2.0. The authors will publish separate terms for the simulation data and trained weights. [Code license](LICENSE) · [Third-party components](THIRD_PARTY.md)
