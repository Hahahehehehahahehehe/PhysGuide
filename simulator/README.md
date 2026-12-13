# Simulator

[Installation](../docs/environment.md) · [Hardware and manual launch](../docs/simulation.md) · [Batch evaluation](../docs/reproduction.md)

The nine [launch templates](profiles/) share eight [task scenes](scenes/). The two in-hand variants use separate native workers. [Case binding](cases.py) combines a template with one formal test condition. Check the generated command on CPU before downloading runtime assets.

```bash
python simulator/launch.py plan com --case ale61-com-002-17e9680b \
    --assets runtime/fixtures/com --image physguide-runtime:4.5 --out runs/beam
```

- `plan` displays the Docker command. Use `run` to materialize the inputs and start the worker.
- `check` verifies the fixture and image. Include the checkpoint and any backend flags you will use during execution.
- `run` creates a fresh output directory. Use the same case ID for the harness. Omitting `--case` uses the template's original example.
- `python simulator/score.py --case-dir runs/beam/case` reads the native verdict after the worker exits.

The [container](container/) directory supplies the image recipe and checksums. [Native modules](native/) handle sensing, probing and execution. The [scoring](scoring/) directory contains standalone task helpers. All eight tasks publish their verdict through the same score reader.
