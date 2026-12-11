# Run the GPT policy used in the paper

PhysGuide used `gpt-6.1-sol` with **medium** reasoning effort. The harness starts one Codex app-server session per episode. GPT receives the camera and tactile observations through the registered robot tools, requests a probe, reads the property prediction and issues actions. The released `closed-loop.pt` runs the physics predictor inside the simulator. The native worker scores the outcome.

The default `--budget paper` uses the policy budget recorded in all 800 formal episodes. It permits up to two actions per chunk and sets no cumulative limit on elapsed time, tool calls or assistant turns. The simulator enforces its physical limits. Use `--budget bounded` to repeat the earlier H200 validation with a 1,200-second limit, 128 tool calls and 128 turns. Both `describe` and `run` accept the option. Each run records the effective budget in `policy-result.json`.

## Set up the policy host

Use Node.js 24 and Python 3. From the PhysGuide checkout, install the client pinned in the lockfile. Sign in with your own account that has access to the recorded model.

```sh
npm ci --prefix harness
node harness/node_modules/@openai/codex/bin/codex.js login
node harness/node_modules/@openai/codex/bin/codex.js login status
```

## Run Beam Balancing

For another task, use its launch profile and matching policy case. [All eight tasks](environment.md#run-any-physvarbench-task)

Start the [Beam Balancing worker](environment.md#prepare-and-launch-beam-balancing) with the released closed-loop predictor. Once the worker creates `runs/native-com/case/live-mailbox/ready.json`, run the policy in a second terminal. Use a fresh output directory for every episode.

```sh
node harness/cli.mjs run com --policy codex --case ale61-com-001-c8aae575 \
  --case-dir runs/native-com/case --out runs/policy-com
```

For the H200 experiment, the policy ran on the signed-in machine and accessed the simulator over SSH. Use your SSH alias and the absolute path to the running case on the GPU host.

```sh
node harness/cli.mjs run com --policy codex --case ale61-com-001-c8aae575 \
  --ssh-host your-gpu-host --python python3 \
  --case-dir /absolute/path/to/runs/native-com/case --out runs/policy-com
```

The policy writes its model, reasoning effort, tool-call count and termination reason to `policy-result.json`. After the worker finishes, read the physical result on the simulator host.

```sh
python simulator/score.py --native-score runs/native-com/case/live-task-score.json
```
