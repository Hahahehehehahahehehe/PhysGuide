# Native simulation

Start with [environment downloads and PhysGuide runtime access](environment.md) and the [GPT policy guide](policy-service.md).

Each file in [`simulator/profiles/`](../simulator/profiles) describes one recorded launch, including its seed, task parameters, native code ID, policy ID, image ID, and read-only fixture roles. There are eight tasks and two revisions for in-hand manipulation. The original controller, simulator and case assets must match the profile. The profile hash refers to the recorded launch before replacing machine-specific paths.

## Inspect a fixture

```sh
python simulator/launch.py plan com --assets fixtures/com --out runs/native-com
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
python simulator/launch.py check com --assets fixtures/com --out runs/native-com
python simulator/launch.py run com --assets fixtures/com --checkpoint datasets/PhysVarBench/weights/closed-loop.pt --out runs/native-com --gpu 0
```

### H200

Use the [prebuilt H200 backend](environment.md#download-the-simulation-files) with a complete Beam Balancing fixture. For a locally built image, append `--image physguide-runtime:4.5`. The default resolves the original experiment image.

For paper comparisons, use the archived image when available. The launcher records the actual and archived image IDs in `execution-host.json`. The Load Selection worker used eight CPU cores through `taskset`; the other workers used three. The launcher selects available cores up to those counts by default. Use `--cpus` to assign disjoint cores when running multiple workers.

```sh
python simulator/launch.py run com --assets fixtures/com --sm90-backend runtime/hopper/physguide-h200-backend --checkpoint datasets/PhysVarBench/weights/closed-loop.pt --out runs/native-com --gpu 0
```

To rebuild the backend from the recorded libuipc build tree, toolkit and cuRobo checkout, run `python simulator/cuda/build.py --assets fixtures/com --out builds/solver-sm90 --jobs 8` and pass `builds/solver-sm90` to the launcher.

The Hopper build selects cuRobo’s PyTorch L-BFGS implementation. The fused CUDA 11.8 implementation raised an illegal-instruction error during planner warmup. The build receipt includes the six affected optimizer configurations. Numerical trajectories may differ from the RTX 4090 run. On H200, the launcher raises the 12 or 24 GiB limit to 32 GiB for the workers that archive large sensor recordings. Load Selection keeps its original 24 GiB allocation. Pass `--recorded-memory` to use the archived memory limit for every task. Wait for the foreground worker to exit before moving the run directory.

#### H200 comparison with the recorded RTX 4090 runs

The H200 evaluation covered individual seeded cases for all eight tasks. Collision-based Placement, Beam Balancing and Platform Balancing each have a successful run with the locally built image. Both In-Hand Pivoting profiles met the native angle criterion over 3.5 seconds of the original 14-second horizon. [Per-case H200 validation records](https://github.com/Hahahehehehahahehehe/PhysGuide/releases/download/sim-runtime-v1.2/h200-validation.json)

Four released cases were rerun with the archived simulator image, the original CPU assignments, the Hugging Face predictor and the live GPT policy. All four had passed the native evaluation on RTX 4090. Each row follows one fixed seed. The paper's success rates aggregate 100 episodes per task.

| Task | Seed | Recorded RTX 4090 result | H200 with the archived image |
| --- | ---: | --- | --- |
| Targeted Sliding | 1854469699 | Passed, 1.08 cm target error | Missed, 32.92 cm target error |
| Push-or-Lift Transport | 1389057283 | Passed using push | Docker exhausted the original 12 GiB before scoring. A separate 32 GiB run passed using push. |
| Inertial Reorientation | 52137113 | Passed at 137.78° | Stopped at 96.27°. The goal interval is 135–145°. |
| Load Selection | 175607363 | Passed with weight B | Passed with weight B |

The H200 runs used the Hopper solver and planner described above. The Load Selection container also ran offline with cached assets. In a second set of runs using the locally rebuilt image, Load Selection passed, Targeted Sliding and Inertial Reorientation missed, and Push-or-Lift Transport used push but left part of the cargo outside the goal. Each rollout requested fresh actions from GPT.

For Targeted Sliding, the case friction was 0.031525. The predictor estimated 0.031250 on the recorded RTX 4090 probe and 0.139547 on the H200 probe with the archived image. The H200 probe took 192 control steps and produced 33 frames. The recorded probe took 188 steps and produced 32. Both the original and released predictor implementations returned 0.139646 on the same H200 sensor window from the rebuilt image. Using the recovered original task fixture on H200 also gave 0.139921. These checks locate a difference in the generated sensor inputs before the first manipulation action.

The grip controller reported that both fingers had reached the force target at step 154 on RTX 4090 and step 158 on H200. This delayed the sliding probe by one 33 ms command interval. In a separate diagnostic on H200, shortening the required grip hold by one interval restored the original probe timing. With the same case, fixture and checkpoint, the estimate fell from 0.139921 to 0.040100. This diagnostic ended after prediction. The benchmark uses the original hold duration. The GPU architecture and simulator backend changed together, so the source of the initial contact-force difference remains unresolved.

The original same-case raw sensor window was unavailable for a channel-by-channel comparison. In an offline check, substituting only the camera inputs from a separate held-out recording changed the H200 estimate from 0.139646 to 0.139690. Substituting the tactile marker inputs and sample times from that recording gave 0.030631.

Three additional cases from the same low-friction group in the original evaluation showed the same direction of error on H200. We used their original seeds, probe configurations and checkpoint. In each case, the grip became ready at 1.450 s on RTX 4090 and 1.483 s on H200, giving 32 and 33 raw frames, respectively. The H200 sensor-window and motion checks passed. These runs ended after prediction.

| Case | True friction coefficient | RTX 4090 prediction | H200 prediction |
| --- | ---: | ---: | ---: |
| `ale61-friction-084-c74fb729` | 0.03029 | 0.03124 | 0.13420 |
| `ale61-friction-017-9875f9b3` | 0.03920 | 0.03780 | 0.12863 |
| `ale61-friction-094-b6ff9c62` | 0.04751 | 0.04792 | 0.11981 |

For In-Hand Pivoting, we replayed the GPT actions from the two successful 3.5-second H200 runs and then held the last command. We checked the native score at 3.5 and 14 seconds. Both traces contain 1,680 consecutive control steps at 120 Hz.

| Profile | Score at 3.5 s | Score at 14 s | Maximum angle error in final hold |
| --- | --- | --- | ---: |
| `inhand-angle` | Pass | Pass under the angle-only rule | 1.88° |
| `inhand-free-force` | Pass | Missed target angle | 2.42° |

The angle-only profile passed its angle rule even though its grip-retention check was false. An earlier live GPT run of the same angle-only case also completed 14 seconds and missed the target angle with a maximum error of 3.68°. The follow-up replays measure how the recorded actions held up over time. [Per-case measurements and receipt hashes](../benchmarks/physvarbench/h200-followup.json)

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
