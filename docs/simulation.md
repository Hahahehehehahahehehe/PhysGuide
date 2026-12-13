# Native simulation

Start with [environment downloads and PhysGuide runtime access](environment.md) and the [GPT policy guide](policy-service.md).

For a complete evaluation use the [batch runner](reproduction.md). For a manual episode, each file in [`simulator/profiles/`](../simulator/profiles) describes one recorded launch, including its seed, task parameters, native code ID, policy ID, image ID, and read-only fixture roles. There are eight tasks and two revisions for in-hand manipulation. The original controller, simulator and case assets must match the profile. The profile hash refers to the recorded launch before replacing machine-specific paths.

## Recommended hardware

For closed-loop evaluation, run one simulator worker per NVIDIA GeForce RTX 4090 (24 GB of GPU memory) on Linux x86-64 with NVIDIA-enabled Docker and Isaac Sim 4.5. One GPU can run all eight tasks sequentially. Additional GPUs can run independent episodes in parallel. [RTX 4090 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)

Allocate three logical CPUs per worker, or eight for Load Selection. The original profiles set the container RAM limit to 12 GiB for most tasks and 24 GiB for Collision-based Placement and Load Selection. Use `--cpus` to select disjoint CPU sets for concurrent workers. [Launch profiles](../simulator/profiles/)

The estimator takes visual and tactile observations from the probe as input. Differences in the GPU or simulator backend can change contact dynamics and sensor sampling, so a fresh rollout on another machine can yield different estimates with the same seed and weights. To check the estimator on fixed inputs, use the recorded examples and reference predictions. [Estimator verification](../README.md#property-estimation)

## Inspect a fixture

```sh
python simulator/launch.py plan com --assets runtime/fixtures/com --image physguide-runtime:4.5 --out runs/native-com
```

For the COM example the original seed is `2026115057`, the case ID is `ale61-com-001-c8aae575`, and the original image ID is `sha256:6ce8aad5dbf06d3c27c950a7dd88b96070da8295c5c48668e0aec759e9d5dc09`. Planning reads the profile and prints the Docker command. It works before the large runtime assets are available.

The [all-task installation guide](environment.md#run-any-physvarbench-task) prepares nine launch profiles and pairs each worker with its GPT policy. For Beam Balancing alone, [assemble the base fixture](environment.md#prepare-and-launch-beam-balancing) and use `runtime/beam/fixtures/com` in the examples below.

Place the matching fixture inputs in one directory. The **values** of `input_mounts` in the chosen profile are the filenames or subdirectories the launcher expects. For example, `fixtures/com/task-source` supplies the task code, `fixtures/com/native` supplies the frozen native package, `fixtures/com/predictor` supplies the historical estimator bundle, and `fixtures/com/live-contract.json` supplies its case contract. [Scene configuration paths and runtime access](environment.md#run-the-physguide-native-worker)

[`simulator/native/`](../simulator/native) contains the first-party worker, probe, observation and scoring modules. In [`simulator/native/profiles.json`](../simulator/native/profiles.json), each module’s `sha256` identifies the source in this repository. Where the published source differs from the recorded fixture, `fixture_sha256` identifies the original bytes that the launcher checks before replay. The full fixture also supplies resources loaded dynamically by the simulator.

The [checkpoint manifest](../benchmarks/physvarbench/checkpoints.json) records the standalone estimator and policy evaluation checkpoints. Of the 800 recorded evaluation episodes, 799 include the policy estimator’s checksum.

## Run one episode

On Linux with Docker and an NVIDIA GPU, install or load the required image and prepare the fixture directory. Use an unused output directory and set `--gpu` to the host device index. The simulator runs in the foreground. Download the closed-loop checkpoint as described in the README, then use the launch commands for your GPU.

### RTX 4090

```sh
python simulator/launch.py check com --assets runtime/fixtures/com --image physguide-runtime:4.5 --out runs/native-com
python simulator/launch.py run com --assets runtime/fixtures/com --image physguide-runtime:4.5 --checkpoint datasets/PhysVarBench/weights/closed-loop.pt --out runs/native-com --gpu 0
```

### H200

Hopper support is optional. After [installing the base runtime](environment.md#download-the-simulation-files), download the two additional backend archives. These commands preserve the release filenames for verification.

```sh
mkdir -p downloads runtime/hopper
release_url=https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download
curl -fL --retry 3 "$release_url/sim-runtime-v1.1/physguide-h200-backend-linux-x86_64.tar.gz" -o downloads/physguide-h200-backend-linux-x86_64.tar.gz || exit 1
curl -fL --retry 3 "$release_url/sim-runtime-v1.2/physguide-youngs-h200-backend.tar.gz" -o downloads/physguide-youngs-h200-backend.tar.gz || exit 1
(cd downloads && grep 'backend' ../simulator/container/downloads.sha256 | sha256sum -c -) || exit 1
tar -xzf downloads/physguide-h200-backend-linux-x86_64.tar.gz -C runtime/hopper
tar -xzf downloads/physguide-youngs-h200-backend.tar.gz -C runtime/hopper/physguide-h200-backend
```

Pass `--sm90-backend runtime/hopper/physguide-h200-backend` to both the batch check and evaluation commands. The worker automatically selects the Load Selection variant. The batch default uses the locally built image. For manual runs with a previously loaded image, omit `--image` to resolve the archived digest.

For comparisons with the paper, use the archived image when available. The launcher records the actual and archived image IDs in `execution-host.json`.

```sh
python simulator/launch.py run com --assets runtime/fixtures/com --image physguide-runtime:4.5 --sm90-backend runtime/hopper/physguide-h200-backend --checkpoint datasets/PhysVarBench/weights/closed-loop.pt --out runs/native-com --gpu 0
```

To rebuild the backend from the recorded libuipc build tree, toolkit and cuRobo checkout, run `python simulator/cuda/build.py --assets runtime/fixtures/com --image physguide-runtime:4.5 --out builds/solver-sm90 --jobs 8` and pass `builds/solver-sm90` to the launcher.

The Hopper build uses cuRobo’s PyTorch L-BFGS implementation. The build receipt lists the six optimizer configurations. On H200, the launcher raises the 12 or 24 GiB limit to 32 GiB for the workers that archive large sensor recordings. Load Selection keeps its original 24 GiB allocation. Pass `--recorded-memory` to use the archived memory limit for every task. Wait for the foreground worker to exit before moving the run directory.

### Start the agent and read the score

After the worker creates `runs/native-com/case/live-mailbox/ready.json`, run the policy from a second terminal on Node.js 24. Install the pinned Codex client and sign in with your own account as described in the GPT policy guide. The robot tools supply RGB and tactile images and submit actions to the simulator. The native scorer determines success. [GPT setup and login](policy-service.md)

```sh
node harness/cli.mjs run com --policy codex --case ale61-com-001-c8aae575 --case-dir runs/native-com/case --out runs/policy-com
python simulator/score.py --native-score runs/native-com/case/live-task-score.json
```

The policy writes `policy-result.json` and `gateway.jsonl`. Native requests carry unique IDs and hashed responses. A timeout leaves the outstanding command unresolved. The native worker writes the physical task verdict. A model’s text or a successful tool call does not establish task success.

If the simulator runs on another Linux host, pass `--ssh-host` with its SSH alias, `--case-dir` with the absolute remote case directory, and `--python python3`. Read the score on the simulator host. The policy runs on the machine where you signed in.

For a fresh run, the launcher initializes the case file and records the current host UID and GPU in `execution-host.json`. It verifies the original host adapter and handoff manifest before generating the manifest for the new run. The archived host binding and the new binding appear separately in the output. `--offline` selects an isolated container network when the required scene materials are cached locally.

For an offline numerical check, replay the bundled evaluator-only balance trace. Its 1,028 steps use the measured beam pose, rotation, local center of mass, velocities and contact forces. These quantities are consumed by the scorer outside the policy channel.

```sh
python simulator/score.py --balance-trace examples/balance-score/episode.json
```
