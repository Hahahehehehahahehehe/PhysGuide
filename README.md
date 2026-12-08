# PhysGuide

## Overview

Vision-language-action (VLA) models and world-action models (WAMs) have broadened the range of tasks robots can perform. Many manipulation decisions still depend on quantitative physical properties. In targeted sliding, the robot chooses a release speed based on surface friction. In beam balancing, it places the beam so its center of mass is above the support. Visual appearance can leave these properties ambiguous, and tactile responses vary with the applied force and contact geometry.

**PhysGuide** integrates active physical perception, property estimation, and closed-loop manipulation. Its harness connects a large language model (LLM) agent, active perception tools, a shared global Transformer estimator, and a shared robot executor. The agent invokes the tools to probe objects through controlled visuo-tactile interactions. The Transformer uses visual appearance and motion, tactile images, and fingertip marker dynamics to estimate friction, mass, center-of-mass offset, rotational inertia, and Young’s modulus. The agent combines these estimates with the task goal, physical priors, and current observations to select actions. The executor carries out the commands and returns updated observations and execution feedback so the agent can revise its decisions.

**PhysVarBench** varies material and inertial parameters under controlled task geometry to evaluate whether policies adapt to individual and coupled physical dependencies. Its eight simulation tasks provide property-labeled interaction sequences and synchronized manipulation demonstrations for training and evaluating agent, VLA, and WAM policies.

The paper reports **98.00% task-averaged validation accuracy** for the estimator within a tolerance of 2% of each property’s design range. PhysGuide achieves **68.00% mean success** on PhysVarBench, 47.63 percentage points above the strongest VLA/WAM baseline. Across four real-world tasks, it achieves **51.25% mean success**, 38.75 percentage points above the strongest baseline.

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

## PhysVarBench tasks

The first five tasks vary friction, mass, center-of-mass offset, rotational inertia, and Young’s modulus, respectively. The last three combine two of these properties. The images show the final head-camera views of successful rollouts.

<table width="100%">
  <tr>
    <td align="center" valign="top" width="25%">
      <a href="assets/tasks/targeted-sliding.png"><img src="assets/tasks/targeted-sliding.png" alt="A slider at rest in the center of a red and blue bullseye." width="100%"></a><br>
      <sub><strong>Tar&shy;geted Slid&shy;ing</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="assets/tasks/collision-based-placement.png"><img src="assets/tasks/collision-based-placement.png" alt="The target stone rests inside the scoring ring, with the striker beside it." width="100%"></a><br>
      <sub><strong>Col&shy;lision-based Place&shy;ment</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="assets/tasks/beam-balancing.png"><img src="assets/tasks/beam-balancing.png" alt="A blue beam balances on a narrow support beneath the open gripper." width="100%"></a><br>
      <sub><strong>Beam Bal&shy;anc&shy;ing</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="assets/tasks/inertial-reorientation.png"><img src="assets/tasks/inertial-reorientation.png" alt="The stopped blue rotor and its handle on the marked turntable." width="100%"></a><br>
      <sub><strong>Iner&shy;tial Reori&shy;enta&shy;tion</strong></sub>
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%">
      <a href="assets/tasks/load-selection.png"><img src="assets/tasks/load-selection.png" alt="A selected yellow weight sits on the soft block beside the compression gauge." width="100%"></a><br>
      <sub><strong>Load Selec&shy;tion</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="assets/tasks/push-or-lift-transport.png"><img src="assets/tasks/push-or-lift-transport.png" alt="The cargo stands upright in the marked goal beside the open gripper." width="100%"></a><br>
      <sub><strong>Push-or-Lift Trans&shy;port</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="assets/tasks/platform-balancing.png"><img src="assets/tasks/platform-balancing.png" alt="A load rests on a level platform above its central pivot." width="100%"></a><br>
      <sub><strong>Plat&shy;form Bal&shy;anc&shy;ing</strong></sub>
    </td>
    <td align="center" valign="top" width="25%">
      <a href="assets/tasks/in-hand-pivoting.png"><img src="assets/tasks/in-hand-pivoting.png" alt="A blue rod is held at an angle between the gripper fingers." width="100%"></a><br>
      <sub><strong>In-Hand Pivot&shy;ing</strong></sub>
    </td>
  </tr>
</table>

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
