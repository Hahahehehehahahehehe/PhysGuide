"""CPU-only regression tests for the public benchmark and its reporting rules."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from simulator.cases import INDEX_SHA256, ROOT, bind_profile, load_cases

sys.path.insert(0, str(ROOT / "benchmarks/physvarbench"))
import aggregate_results as scores
import evaluate_policy as runner

CASES = load_cases()
PROTOCOL = dict(split_sha256=INDEX_SHA256, provider="chat", model="test", image="test-image",
                budget="paper", backend="default")


def fixture_result(path, row, success):
    (path / "policy").mkdir(parents=True)
    (path.parent / (path.name + ".log")).touch()
    (path / "case").mkdir()
    ids = dict(task=row["task"], case_id=row["id"], policy_id=row["policy_id"])
    scores.write(path / "execution-host.json", dict(
        **ids, profile=row["profile"], seed=row["condition"]["seed"], image_id="test-image",
        mounted_checkpoint_sha256=scores.CHECKPOINT, live_contract_sha256=row.get("contract_sha256")))
    scores.write(path / "policy/policy-result.json", dict(
        **ids, provider="chat", model="test", terminal={"physical_goal_success": not success},
        budget=dict(decision_calls=None, assistant_turns=None, policy_wall_s=None, max_actions_per_chunk=2)))
    scores.write(path / "case/case.json", dict(id=row["id"], **row["condition"]))
    scores.write(path / "container-exit.json", {"exit_code": 0})
    scores.write(path / "case/live-task-score.json", {"success": success})
    scores.write(path / "batch-result.json", dict(id=row["id"], status="completed", success=success))


class BenchmarkTests(unittest.TestCase):
    def test_every_condition_reaches_worker(self):
        templates = {p.stem: scores.read(p) for p in (ROOT / "simulator/profiles").glob("*.json")}
        policies = scores.read(ROOT / "harness/profiles.json")["policies"]
        commands = set()
        for row in CASES.values():
            profile = bind_profile(templates[row["profile"]], row)
            self.assertEqual(profile["case_id"], row["id"])
            self.assertIn(profile["policy_id"], policies)
            case = profile["case_parameters"]
            args = profile["arguments"]
            self.assertEqual(int(args[args.index("--seed") + 1]), case["seed"])
            for key, value in case.get("worker_parameters", {"youngs_pa": case.get("youngs_pa")}).items():
                flag = "--" + key.replace("_", "-")
                if value < 0:
                    self.assertIn(f"{flag}={value}", args)
                else:
                    self.assertEqual(float(args[args.index(flag) + 1]), value)
            commands.add(tuple(args))
        self.assertEqual(len(commands), 800)
        wrong = next(r for r in CASES.values() if r["profile"] == "inhand-angle")
        with self.assertRaises(ValueError):
            bind_profile(templates["inhand-free-force"], wrong)

    def test_shards_and_partial_results(self):
        shards = [runner.select(CASES, "all", None, None, f"{i}/7") for i in range(7)]
        ids = [r["id"] for part in shards for r in part]
        self.assertCountEqual(ids, CASES.keys())
        with self.assertRaises(ValueError):
            runner.select(CASES, "all", [ids[0], ids[0]], None, "0/1")
        with self.assertRaises(ValueError):
            runner.select(CASES, "all", None, None, "2/2")
        rows = [dict(task=r["task"], status="success" if i % 2 else "failure")
                for i, r in enumerate(CASES.values())]
        self.assertEqual(scores.summarize(rows)["macro_success_pct"], 50.0)
        rows[-1]["status"] = "error"
        report = scores.summarize(rows)
        self.assertIsNone(report["macro_success_pct"])
        self.assertEqual(report["completed"], 799)

    def test_merge_rechecks_scores_and_rejects_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / name for name in ("a", "b")]
            rows = list(CASES.values())[:2]
            for i, (root, row) in enumerate(zip(roots, rows)):
                fixture_result(root / "cases" / row["id"] / "attempt-0001", row, bool(i))
                scores.write(root / "run.json", dict(protocol=PROTOCOL, ids=[row["id"]]))
            report = scores.aggregate(roots, Path(tmp))
            self.assertEqual(report["tasks"]["com"]["success_pct"], 50)
            self.assertFalse(report["complete"])
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                scores.aggregate([roots[0], roots[0]], Path(tmp))
            one = scores.latest(roots[1], rows[1]["id"])
            scores.write(one / "container-exit.json", {"exit_code": 137})
            with self.assertRaisesRegex(RuntimeError, "137"):
                scores.aggregate(roots, Path(tmp))
            scores.write(roots[1] / "run.json", dict(protocol=dict(PROTOCOL, model="other"), ids=[rows[1]["id"]]))
            with self.assertRaisesRegex(ValueError, "Cannot combine"):
                scores.aggregate(roots, Path(tmp))

    def test_resume_never_replays_a_physical_failure(self):
        rows = list(CASES.values())[:2]

        def fake(args, row, directory, protocol):
            if row == rows[1] and directory.name.endswith("0001"):
                raise RuntimeError("startup error")
            fixture_result(directory, row, False)
            return False

        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "execute", side_effect=fake) as run, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            args = SimpleNamespace(run_dir=Path(tmp), resume=False, retry_errors=False, keep_going=False)
            self.assertEqual(runner.run(args, rows, PROTOCOL), 1)
            args.resume = True
            self.assertEqual(runner.run(args, rows, PROTOCOL), 1)
            self.assertEqual(run.call_count, 2)
            args.retry_errors = True
            self.assertEqual(runner.run(args, rows, PROTOCOL), 0)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(scores.read(Path(tmp) / "summary.json")["tasks"]["com"]["failure"], 2)
            with self.assertRaises(ValueError):
                runner.run(args, rows, dict(PROTOCOL, model="different"))
