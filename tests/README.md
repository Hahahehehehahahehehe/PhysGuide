# Tests

Run from the repository root with Python 3.11+, NumPy and Node.js 24.

```bash
python -m unittest discover -s tests -p 'test_*.py'
node --test tests/test_policy_service.mjs
python benchmarks/physvarbench/evaluate_policy.py --task all --dry-run
```

The CPU tests check case selection, native arguments, policy routing, mailbox behavior, resume rules, native verdicts and report integrity. No credentials or simulation assets are needed. For runtime verification, [install the simulator](../docs/environment.md) and run the [preflight and single-case example](../docs/reproduction.md#closed-loop-evaluation).
