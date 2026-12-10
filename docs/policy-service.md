# Serve your own policy model

PhysGuide takes the physics predictor from PhysVarBench and asks a separate vision-language model to decide which robot tool to call. Supply your own model through an OpenAI-compatible Chat Completions endpoint. The client runs on Node.js 24 and uses standard HTTP. It requires no Codex login or npm packages for the `chat` policy.

## Start a server

For example, serve Qwen3-VL-8B-Instruct with SGLang on a Linux GPU host. Install SGLang in its own environment using the build for your GPU and driver. Start the server in that environment and leave it running. The model is obtained from its publisher. [SGLang installation](https://docs.sglang.io/docs/get-started/install) · [Qwen3-VL serving and tool parser](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3-VL) · [Example model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)

```sh
uv venv --python 3.12 .venv-policy
source .venv-policy/bin/activate
uv pip install 'sglang==0.5.6'
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-VL-8B-Instruct \
  --tool-call-parser qwen --host 127.0.0.1 --port 30000
```

Use a separate GPU for the service if the simulator occupies your evaluation GPU. If the service is on another machine, forward its loopback port to the machine running the harness.

```sh
ssh -N -L 30000:127.0.0.1:30000 your-model-host
```

## Check the connection before launching physics

On the harness machine, set the full endpoint path and the served model name. For a service with authentication, set `PHYSGUIDE_API_KEY` to its bearer token in the environment. Any compatible deployment can use the same client.

```sh
export PHYSGUIDE_CHAT_URL=http://127.0.0.1:30000/v1/chat/completions
export PHYSGUIDE_MODEL=Qwen/Qwen3-VL-8B-Instruct
node harness/check-service.mjs
```

The check first requests a tool call. It then returns four labeled PNGs and checks that the next tool call identifies their colors. A passing run prints `two tool calls and four correctly identified image channels`. A live episode uses the same adapter for head RGB, wrist RGB and both tactile images. The server must accept base64 images, tool-result messages, JSON-schema function tools, `tool_choice="required"` and one tool call per response. Size the service's multi-image and context limits for the **conversation history**; each new observation can add four more images. An HTTP 401 points to the access token. For HTTP 400, check the endpoint, model template, tool parser and server input limits.

## Run Beam Balancing

Start the [simulator worker](simulation.md#run-one-episode) first. Once it creates `runs/native-com/case/live-mailbox/ready.json`, use another terminal in the PhysGuide checkout with the environment variables above.

```sh
node harness/cli.mjs run com --policy chat --case ale61-com-001-c8aae575 \
  --case-dir runs/native-com/case --out runs/policy-com
python simulator/score.py --native-score runs/native-com/case/live-task-score.json
```

Use a fresh output path for each episode. If the worker is remote, add `--ssh-host your-sim-host --python python3` and set `--case-dir` to its absolute path on that host. Read the native score on the simulator host after the worker finishes. `policy-result.json` records the model name and termination reason. `gateway.jsonl` records tool decisions and receipts.

The original H200 validation used the paper’s policy. A run with your model measures that model on the same task and scoring rule. Record your model revision and serving software version when reporting results.
