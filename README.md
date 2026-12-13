<div align="center">

<a href="https://physguide.github.io/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/project/wordmark-dark.png">
    <img src="docs/assets/project/wordmark-light.png" width="380" alt="PhysGuide">
  </picture>
</a>

**Steering Robotic Actions through Active Physical Perception**

<a href="https://arxiv.org/abs/2612.13239"><img src="https://img.shields.io/badge/arXiv%202612.13239-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv 2612.13239"></a>
<a href="https://physguide.github.io/"><img src="https://img.shields.io/badge/Project%20Page-CD4323?style=for-the-badge&logo=github&logoColor=white" alt="Project page"></a>
<a href="https://huggingface.co/datasets/XiyuZhu/PhysVarBench"><img src="https://img.shields.io/badge/Data%20%26%20Weights-393632?style=for-the-badge&logo=huggingface&logoColor=FFD21E" alt="Data and weights on Hugging Face"></a>

</div>

## Overview

PhysGuide is a robotic manipulation framework for tasks where the same goal can require different actions as friction, mass, or other physical properties vary. The policy actively probes the object and uses quantitative property estimates to guide its actions.

1. **Active physical perception** combines controlled visuo-tactile probing with a shared global Transformer to estimate friction, mass, center-of-mass offset, rotational inertia, and Young’s modulus.
2. **PhysGuide** connects a large language model (LLM) agent, active perception tools, the estimator, and a shared robot executor. The agent uses the estimated properties to select actions and revises its decisions using execution feedback.
3. **PhysVarBench** provides eight simulated tasks with single and coupled physical dependencies. Property-labeled interaction sequences and synchronized manipulation demonstrations support training and evaluating agent, vision-language-action (VLA), and world-action model (WAM) policies.

### Key Results

Table 2 of the paper reports mean success rates across eight tasks, with 100 episodes per task on RTX 4090.

| Policy | Mean success rate |
| --- | ---: |
| π<sub>0.5</sub> | 11.88% |
| N0-VTLA | 20.38% |
| Fast-WAM | 8.50% |
| N0-TWAM | 17.38% |
| **PhysGuide** | **68.00%** |

## Repository Structure

```text
src/physguide/              Dataset readers, property estimation, and training
harness/                    Agent policy, tools, and simulator interface
simulator/                  Native workers, launch profiles, and scoring
benchmarks/physvarbench/    Test split, batch evaluation, and score aggregation
examples/                   Minimal samples for reading, inference, and scoring
docs/                       Installation, reproduction, policy adapters, and project site
requirements/               Pinned Python dependencies for the estimator
tests/                      Simulator, policy, benchmark, and reporting tests
```

## Quick Start

Use Python 3.11 to run the bundled examples on CPU.

```sh
git clone https://github.com/Hahahehehehahahehehe/PhysGuide.git
cd PhysGuide
python -m pip install .
python -m physguide expert examples/expert/inertia.jsonl
python simulator/score.py --balance-trace examples/balance-score/episode.json
```

The first example reads **1,320 commands across 330 observations**. The second replays a beam-balancing episode. It reports `"success": true` after 1,028 measured ticks, with a final stable interval of about 0.758 s.

### Choose a workflow

| Goal | What you need | Guide |
| --- | --- | --- |
| Verify the released predictors | Two checkpoints and eight reference episodes | [Property estimation](#property-estimation) |
| Reproduce Table 1 | Validation probes and `physguide.pt` | [Offline evaluation](docs/reproduction.md#offline-estimation) |
| Run PhysGuide on PhysVarBench | Simulator, `closed-loop.pt`, and your GPT access | [Closed-loop evaluation](docs/reproduction.md#closed-loop-evaluation) |
| Evaluate another agent | Same simulator and a multimodal tool-calling service | [Custom policies](docs/custom_policy.md) |
| Train with the simulation data | Probe or expert episodes | [Data format and splits](docs/dataset.md) |

## PhysVarBench tasks

The first five tasks vary friction, mass, center-of-mass offset, rotational inertia, and Young’s modulus, respectively. The last three combine two of these properties. Click any preview to watch the full-resolution video.

<table width="100%">
  <tr>
    <td align="center" valign="top" width="25%">
      <a href="https://physguide.github.io/assets/project/highlights/targeted-sliding.mp4"><img src="docs/assets/tasks/targeted-sliding.webp" alt="The robot slides a puck toward the bullseye." width="100%"></a><br>
      <sub><strong>Tar&shy;geted Slid&shy;ing</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="https://physguide.github.io/assets/project/highlights/collision-based-placement.mp4"><img src="docs/assets/tasks/collision-based-placement.webp" alt="The robot strikes one puck to send another into the target ring." width="100%"></a><br>
      <sub><strong>Col&shy;lision-based Place&shy;ment</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="https://physguide.github.io/assets/project/highlights/beam-balancing.mp4"><img src="docs/assets/tasks/beam-balancing.webp" alt="The robot balances a blue beam on a narrow support." width="100%"></a><br>
      <sub><strong>Beam Bal&shy;anc&shy;ing</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="https://physguide.github.io/assets/project/highlights/inertial-reorientation.mp4"><img src="docs/assets/tasks/inertial-reorientation.webp" alt="The robot turns a weighted rotor toward the marked angle." width="100%"></a><br>
      <sub><strong>Iner&shy;tial Reori&shy;enta&shy;tion</strong></sub>
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%">
      <a href="https://physguide.github.io/assets/project/highlights/load-selection.mp4"><img src="docs/assets/tasks/load-selection.webp" alt="The robot selects a weight to compress a soft block to the target height." width="100%"></a><br>
      <sub><strong>Load Selec&shy;tion</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="https://physguide.github.io/assets/project/highlights/push-or-lift-transport.mp4"><img src="docs/assets/tasks/push-or-lift-transport.webp" alt="The robot moves a package to the marked goal." width="100%"></a><br>
      <sub><strong>Push-or-Lift Trans&shy;port</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="https://physguide.github.io/assets/project/highlights/platform-balancing.mp4"><img src="docs/assets/tasks/platform-balancing.webp" alt="The robot places a load to balance a platform on its pivot." width="100%"></a><br>
      <sub><strong>Plat&shy;form Bal&shy;anc&shy;ing</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="https://physguide.github.io/assets/project/highlights/in-hand-pivoting.mp4"><img src="docs/assets/tasks/in-hand-pivoting.webp" alt="The robot pivots a blue rod between the gripper fingers." width="100%"></a><br>
      <sub><strong>In-Hand Pivot&shy;ing</strong></sub>
    </td>
  </tr>
</table>

## Data

| Dataset | Train episodes | Validation episodes | Contents |
| --- | ---: | ---: | --- |
| Active probes | 1,200 | 600 | 2,475 probe windows with synchronized vision, touch and property labels |
| Expert actions | 800 | 40 | 840 manipulation demonstrations with commands aligned to observations |

Download the simulation data from [PhysVarBench on Hugging Face](https://huggingface.co/datasets/XiyuZhu/PhysVarBench). The dataset is released under CC BY 4.0.

```sh
python -m pip install -U huggingface_hub
hf download XiyuZhu/PhysVarBench --repo-type dataset --local-dir datasets/PhysVarBench
```

The indexes include the task, episode ID, configuration group, split, relative file path and SHA-256. Inspect them with the data reader.

```sh
python -m physguide index benchmarks/physvarbench/indexes/probes.jsonl
python -m physguide index benchmarks/physvarbench/indexes/experts.jsonl
python -m physguide expert examples/expert/shared13.npz
```

For the full dataset, place files under a data root using the paths in the indexes. Probe files follow `probe/TASK/ID/ATOM.npz`. Seven tasks record one expert command per 30 Hz observation in `actions.npz`. Inertia records four 120 Hz commands per 30 Hz observation in `actions.jsonl`. The final observation may have fewer commands when the episode ends between observation ticks. The expert reader returns the command interval for each observation in `action_bounds`.

## Property Estimation

**Inference.** Download the two predictor checkpoints and the validation example for each task. The download uses a fixed Hugging Face revision and fits in 1.2 GB. The verifier checks file hashes and compares each output with its reference value.

```sh
python -m pip install ".[estimator]"
python benchmarks/physvarbench/download_reference.py --root datasets/PhysVarBench
python -m physguide predict --episode examples/friction/episode.json --checkpoint datasets/PhysVarBench/weights/physguide.pt --reference examples/friction/reference.json
python -m physguide.verify --root datasets/PhysVarBench --checkpoint datasets/PhysVarBench/weights/physguide.pt
python -m physguide.verify --root datasets/PhysVarBench --checkpoint datasets/PhysVarBench/weights/closed-loop.pt --references benchmarks/physvarbench/closed-loop-reference.json
```

The standalone predictor estimates a track friction coefficient of **0.02990817** on the bundled example. The closed-loop predictor uses two within-modality attention layers followed by two cross-modality layers. Its digest is recorded in 799 of the 800 evaluation episodes. The reference values for this checkpoint were computed with the archived implementation. Add `--device cuda` for GPU inference. [Weights on Hugging Face](https://huggingface.co/datasets/XiyuZhu/PhysVarBench/tree/d85cce452759a3038f2118872bf3a09bfa504716/weights) · [Pinned estimator dependencies](requirements/estimator.txt)

With the full probe dataset, compute normalized mean absolute error and accuracy within 2% of each property's domain width on all 600 validation episodes. The evaluator averages repeats within a configuration, then configurations, properties and tasks as in Table 1.

```sh
python benchmarks/physvarbench/evaluate_estimator.py --root datasets/PhysVarBench --checkpoint datasets/PhysVarBench/weights/physguide.pt --device cuda
```

**Training and validation.** With the full probe dataset, train the estimator using the torchvision ResNet-18 ImageNet initialization. The trainer fits calibration statistics on the training split, takes one example from each task per update, and writes the best checkpoint to the run directory. [ResNet-18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

```sh
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o resnet18-f37072fd.pth
python -m physguide.train --index benchmarks/physvarbench/indexes/probes.jsonl --root datasets/PhysVarBench --imagenet resnet18-f37072fd.pth --out runs/training --device cuda
python -m physguide predict --episode examples/friction/episode.json --trained --checkpoint runs/training/best.pt
```

## Simulation

For closed-loop simulation, we recommend **one NVIDIA GeForce RTX 4090 (24 GB) per worker** on Linux x86-64, matching the GPU used in the paper. GPU architecture and the simulator backend can affect contact dynamics and the timing of tactile measurements. As a result, the estimator can produce different physical-property estimates across machines, even with the same seed and checkpoint. [Recommended hardware and runtime](docs/simulation.md#recommended-hardware)

The [formal split](benchmarks/physvarbench/) contains **800 distinct conditions** across eight tasks. Preview the first two Beam Balancing cases on CPU without downloading any assets.

```sh
python benchmarks/physvarbench/evaluate_policy.py --task com --limit 2 --dry-run
```

For live evaluation, [install the simulator](docs/environment.md), download the closed-loop predictor and [configure the policy](docs/policy-service.md). The original policy used `gpt-6.1-sol` with medium reasoning effort. Use your own account or [connect your own policy](docs/custom_policy.md).

```sh
python benchmarks/physvarbench/evaluate_policy.py --task all --check
python benchmarks/physvarbench/evaluate_policy.py --policy physguide --task com --limit 1 --run-dir runs/first
python benchmarks/physvarbench/aggregate_results.py runs/first
```

The runner starts the simulator and policy together. Each episode receives a physical verdict from the native scorer. [Full evaluation, sharding, and resume](docs/reproduction.md) · [Scoring protocol](benchmarks/physvarbench/README.md)

## Citation

If you use PhysGuide or PhysVarBench in your research, please cite *PhysGuide: Steering Robotic Actions through Active Physical Perception*. [Citation details](CITATION.cff)

## License

The original PhysGuide code is licensed under Apache-2.0. The PhysVarBench simulation data and both predictor checkpoints are licensed under CC BY 4.0. [Code license](LICENSE) · [Data and weights](https://huggingface.co/datasets/XiyuZhu/PhysVarBench) · [Third-party components](THIRD_PARTY.md)
