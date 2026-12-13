# Agent harness

[Original GPT setup](../docs/policy-service.md) · [Custom services](../docs/custom_policy.md) · [Evaluation protocol](../benchmarks/physvarbench/README.md)

Use Node.js 24 and Python 3.11+. From the repository root, inspect the tools and prompt for a formal condition.

```bash
npm ci --prefix harness
node harness/cli.mjs describe com --case ale61-com-002-17e9680b --prompt
```

The [CLI](cli.mjs) selects a policy revision using the test index, checks the registered modules against [profiles.json](profiles.json), and verifies the worker identity before requesting an observation. The [Codex client](codex/) and [chat adapter](policy.mjs) both use the same sensor and tool interface.

For a manual episode, pass the same `--case` to the worker and the CLI. Wait for `live-mailbox/ready.json` before starting the policy. The [batch runner](../benchmarks/physvarbench/evaluate_policy.py) handles this ordering. Use `--policy codex` or `--policy chat` on the manual CLI, corresponding to `--policy physguide` and `--policy custom` in the batch runner.
