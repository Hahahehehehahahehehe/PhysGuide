# Evaluate a custom policy

The [batch runner](reproduction.md#closed-loop-evaluation) supports a model that receives interleaved text and images and returns one function call per turn. The PhysGuide prompt, public robot tools, predictor, physical conditions, and native scorer stay fixed. Use this path to compare policy models under a shared interface.

## Connect a model service

Set the full Chat Completions endpoint and a model identifier that uniquely identifies your revision. When authentication is needed, set `PHYSGUIDE_API_KEY` in your shell or secret manager. The key stays outside the repository.

```bash
export PHYSGUIDE_CHAT_URL="http://127.0.0.1:8000/v1/chat/completions"
export PHYSGUIDE_MODEL="my-model"
node harness/check-service.mjs
```

The diagnostic makes two calls and checks the correspondence between four labeled sensor channels and four randomly assigned colors. Your service must support image data URLs, function tools, required tool selection, and one call per response. [Request and response format](../harness/policy.mjs)

After [installing the simulator](environment.md) and verifying the service, start one case.

```bash
python benchmarks/physvarbench/evaluate_policy.py --policy custom --task friction --limit 1 --run-dir runs/my-first
python benchmarks/physvarbench/aggregate_results.py runs/my-first
```

For all eight tasks use `--policy custom --task all` with a new run directory. Select a consistent budget for all runs.

## Connect a Python model

The [example server](../examples/custom_policy.py) exposes a loopback-only endpoint. Test the transport before integrating a model. In one terminal run `python examples/custom_policy.py`. In another terminal run the following.

```bash
export PHYSGUIDE_CHAT_URL="http://127.0.0.1:8765/v1/chat/completions"
export PHYSGUIDE_MODEL="diagnostic"
node harness/check-service.mjs
```

The default handler only checks image decoding. Stop it and start the server with your own Python callback, for example `python examples/custom_policy.py --adapter my_policy:decide` when `examples/my_policy.py` defines `decide(messages, tools)`. Set `PHYSGUIDE_MODEL` to the actual model revision before evaluation. The callback receives the conversation and a dictionary of tool definitions. Return a pair containing a tool name and a dictionary of arguments.

| Tool | Action |
| --- | --- |
| `observe` | Return `("observe", {})` to obtain synchronized views and the current state |
| `execute_probe` | Select a registered probe using its `atom` argument |
| `predict` | Request an estimate after the required probes |
| `act_chunk` | Issue one or two motion intents with the latest observation token and version |

Use `node harness/cli.mjs describe friction --prompt` to inspect the task. The current request contains the exact argument schema. [Motion intent schema](../harness/policies/base/agent_harness/agent_tools_v2.schema.json)

## VLA and world-action policies

The [expert reader](dataset.md) aligns recorded commands and observations. For online use, adapt the model’s outputs to the public motion intents, then call the example's `action_chunk(observation, actions)` helper. Raw 32-dimensional demonstration vectors require model-specific decoding. The adapter must preserve observation freshness, action order and task limits. The repository supplies the interface and the estimator. Bring your own policy weights and inference implementation.
