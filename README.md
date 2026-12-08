# PhysGuide

## Overview

PhysGuide lets a language-model policy probe an object before choosing how to manipulate it. A shared Transformer estimates physical properties from camera RGB and optical flow, tactile RGB and optical flow, and fingertip marker motion. The policy uses those estimates to choose an action and receives fresh observations after the robot executes it.

**PhysVarBench** contains eight simulated tasks. Five isolate friction, mass, center-of-mass offset, rotational inertia, or Young’s modulus. Industrial transfer, payload balancing, and in-hand manipulation each depend on two properties.

## Repository Structure

```text
physguide/       Probe and action readers, property estimator, training and inference
harness/         Policy tools, prompts and the interface to the simulator
simulator/       Native task profiles, launch scripts and physical goal scoring
examples/        A probe window, two expert action sequences and a balance trace
metadata/        Episode indexes, dataset splits and evaluation case identifiers
provenance/      Checkpoint checksums and reference predictions
environments/    Pinned Python dependencies for the tested GPU environment
tests/           Simulator fixture and policy interface tests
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

## Data

| Dataset | Train episodes | Validation episodes | Contents |
| --- | ---: | ---: | --- |
| Active probes | 1,200 | 600 | 2,475 probe windows with synchronized vision, touch and property labels |
| Expert actions | 800 | 40 | 840 manipulation demonstrations with commands aligned to observations |

The indexes include the task, episode ID, configuration group, split, relative file path and SHA-256. Inspect them with the data reader.

```sh
python -m physguide index metadata/probes.jsonl
python -m physguide index metadata/experts.jsonl
python -m physguide expert examples/expert/shared13.npz
```

For the full dataset, place files under a data root using the paths in the indexes. Probe files follow `probe/TASK/ID/ATOM.npz`. Seven tasks record one expert command per 30 Hz observation in `actions.npz`. Inertia records four 120 Hz commands per observation in `actions.jsonl`. The expert reader returns the command interval for each observation in `action_bounds`.

## Property Estimation

**Inference.** The example input and reference prediction are included in this repository. Public download links for the full dataset and pretrained weights are pending. Once you have the checkpoint, save it as `physguide.pt` in the repository root and run the following commands.

```sh
python -m pip install ".[estimator]"
python -m physguide predict --episode examples/friction/episode.json --checkpoint physguide.pt --reference examples/friction/reference.json
```

The example estimates a track friction coefficient of **0.02990817**. The command checks the checkpoint’s SHA-256 and compares its prediction with the reference. Use `--device cuda` for GPU inference. [Checkpoint checksum](provenance/estimator.json) · [Tested H200 dependencies](environments/h200.txt)

**Training and validation.** With the full probe dataset, train the estimator using the torchvision ResNet-18 ImageNet initialization. The trainer fits calibration statistics on the training split, takes one example from each task per update, and writes the best checkpoint to the run directory. [ResNet-18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

```sh
python -m physguide.train --index metadata/probes.jsonl --root datasets/PhysVarBench --imagenet resnet18-f37072fd.pth --out runs/training --device cuda
python -m physguide predict --episode examples/friction/episode.json --trained --checkpoint runs/training/best.pt
python -m physguide.verify --root datasets/PhysVarBench --checkpoint physguide.pt --device cuda
```

The last command checks the pretrained estimator against one reference episode from each of the eight tasks.

## Simulation

Inspect the policy’s available tools with Node.js, or preview a native launch with Python. Both commands work without a running simulator.

```sh
node harness/cli.mjs describe friction
python simulator/launch.py plan com --assets fixtures/com --out runs/native-com
```

To run a closed-loop episode, supply the matching simulator image, scene assets and a multimodal policy endpoint. The native worker records the physical success verdict. [Simulator setup and scoring](simulator/README.md)

## Citation

If you use PhysGuide or PhysVarBench in your research, please cite *PhysGuide: Steering Robotic Actions through Active Physical Perception*. [Citation details](CITATION.cff)

## License

The original PhysGuide code is licensed under Apache-2.0. Simulation data, trained weights and third-party assets have separate terms. [License](LICENSE) · [Third-party components](THIRD_PARTY.md)
