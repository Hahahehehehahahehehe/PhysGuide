# PhysVarBench

[Run the benchmark](../../docs/reproduction.md) · [Install the environment](../../docs/environment.md) · [Bring your own policy](../../docs/custom_policy.md)

## Inputs

| File | Purpose |
| --- | --- |
| [indexes/probes.jsonl](indexes/probes.jsonl) | Property estimation, 1,200 train and 600 validation episodes |
| [indexes/experts.jsonl](indexes/experts.jsonl) | Expert demonstrations, 800 train and 40 validation episodes |
| [evaluation-cases.jsonl](evaluation-cases.jsonl) | Closed-loop testing, 100 distinct conditions for each task |
| [checkpoints.json](checkpoints.json) | Standalone and closed-loop predictor identities |
| [reference-predictions.json](reference-predictions.json) and [closed-loop-reference.json](closed-loop-reference.json) | Fixed-input checks for each predictor |

The three indexes have different roles. In particular, the 800 training demonstrations and the 800 evaluation conditions belong to separate splits.

## Test protocol

A formal row binds a case ID and source condition to a seed, physical parameters, native worker arguments, scene profile, policy revision and controller. For inertia the physical target is the moment of inertia, while the worker takes a ballast offset. Load Selection uses a Young’s modulus and a sampling band. In-Hand Pivoting uses 18 free-force and 82 angle cases within one task. [Profile names](../../docs/environment.md#run-any-physvarbench-task)

The launcher creates an isolated case directory and binds the recorded condition to a read-only runtime contract where required. Physical labels and sampling strata are evaluator inputs. Policies must use only the public observations and tools. Supplying test labels to a policy invalidates the comparison.

The default `paper` budget allows two motion intents per chunk with task-specific physical limits. The optional `bounded` budget adds wall time, tool-call and turn limits. Report those runs separately. [Policy settings](../../docs/policy-service.md)

## Scoring

- A completed simulator episode is a success or a physical miss according to the native task scorer. The model cannot declare success. Load Selection can exit with code 2 on a validated miss.
- The aggregator rechecks policy and worker identity, native exit status and physical verdict. It rejects duplicate IDs and incompatible run protocols. Infrastructure errors, interrupted trials and pending IDs do not enter the completed denominator.
- Per-task percentages use completed episodes and include coverage counts. The eight-task macro average is the arithmetic mean of the eight percentages. It is emitted only after all 800 distinct cases have completed. Pass `--require-complete` for a nonzero exit on partial coverage.

## Output files

| Path relative to the run directory | Contents |
| --- | --- |
| `run.json` | Model, budget, image, backend, test split digest and ordered case IDs |
| `cases/<id>/attempt-0001.log` | Worker and policy process output |
| `cases/<id>/attempt-0001/execution-host.json` | Case binding, seed, compute configuration and weight identity |
| `cases/<id>/attempt-0001/policy/policy-result.json` | Policy identity, budget and termination |
| `cases/<id>/attempt-0001/batch-result.json` | Completed physical verdict or execution error |
| `episodes.csv` | One row per selected ID using the latest attempt |
| `summary.json` | Per-task coverage, success rates and the full-split macro average when available |

Use `python benchmarks/physvarbench/aggregate_results.py runs/full` from the repository root to regenerate a report from the retained records. Preserve the native case files, container exit record, launch identity and policy record for later validation.
