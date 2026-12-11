import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simulator import launch
from simulator.score import read_case_score


class SimulatorFixtureTests(unittest.TestCase):
    def test_container_killed_before_scoring_reports_the_exit_code(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "exited with code 137"):
                launch.completed_score("industrial", 137, Path(folder) / "case")

    def test_load_selection_binds_the_same_cpus_in_the_worker_and_environment(self):
        profile = json.loads((launch.PROFILES / "youngs.json").read_bytes())
        cpus = "16,17,18,19,20,21,22,23"
        root = Path(".")
        command = launch.docker_command(profile, root, root / "out", 2, cpus, 1000)
        start = command.index("/usr/bin/taskset")
        self.assertEqual(command[start:start + 4], ["/usr/bin/taskset", "-c", cpus, "/bin/bash"])
        self.assertIn("JOINT8_CPU_LIST=" + cpus, command)

    def test_recorder_failure_after_scoring_fails_the_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            case = Path(folder)
            (case / "live-task-score.json").write_text('{"success": false}')
            self.assertFalse(read_case_score(case)["success"])
            (case / "error.json").write_text('{"error": "missing recording module"}')
            with self.assertRaisesRegex(ValueError, "missing recording module"):
                read_case_score(case)

    def test_load_selection_requires_a_matching_live_terminal_verdict(self):
        with tempfile.TemporaryDirectory() as folder:
            case = Path(folder)
            (case / "result.json").write_text('{"state": "complete", "main_success": false}')
            with self.assertRaisesRegex(ValueError, "Missing completed native score"):
                read_case_score(case)
            (case / "agent-result.json").write_text('{"policy_kind": "live_agent", "main_success": false}')
            self.assertFalse(read_case_score(case)["success"])
            self.assertFalse(launch.completed_score("youngs", 2, case)["success"])

    def test_portable_handoff_requires_the_published_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            native = root / "native"
            worker = native / "agent_harness/gt_worker.py"
            worker.parent.mkdir(parents=True)
            worker.write_bytes(b"recorded worker")
            name = "agent_harness/gt_worker.py"
            manifest = native / "full-probe-handoff-manifest.json"
            manifest.write_text(json.dumps({"probe_files": {name: launch.digest(worker)}}))
            profile = {
                "input_mounts": {"/harness-code": "native"},
                "handoff_manifest_sha256": "0" * 64,
                "portable_fixture": {"handoff_manifest_sha256": launch.digest(manifest)},
            }
            rebound = launch.prepare_handoff(profile, root)
            self.assertEqual(rebound["probe_files"][name], launch.digest(launch.BASE / "native/common" / name))
            manifest.write_bytes(manifest.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "source manifest"):
                launch.prepare_handoff(profile, root)

    def test_hopper_has_room_to_save_sensor_recordings(self):
        profile = json.loads((launch.PROFILES / "com.json").read_bytes())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = (profile, root, root / "out", 0, "0,1,2", 0)
            for hopper, size in ((False, "12g"), (True, "32g")):
                command = launch.docker_command(*args, hopper=hopper)
                self.assertEqual([arg for arg in command if arg.startswith("--memory=")], ["--memory=" + size])
                self.assertEqual([arg for arg in command if arg.startswith("--memory-swap=")], ["--memory-swap=" + size])

    def test_inertia_entry_script_keeps_its_container_path(self):
        roles = {"/gt-entry.sh": "entry.sh", "/inertia-bootstrap.py": "inertia-bootstrap.py"}
        profile = {"input_mounts": roles}
        with tempfile.TemporaryDirectory() as folder:
            assets = Path(folder)
            self.assertEqual(launch.input_mounts(profile, assets), profile["input_mounts"])

            entry = assets / "entry.sh"
            target = "/inertia-archived-bootstrap.py"
            entry.write_text(f'exec python /threads.py {target} "$@"\n', encoding="utf-8")
            (assets / target[1:]).touch()
            self.assertEqual(launch.input_mounts(profile, assets)[target], target[1:])

            (assets / "inertia-bootstrap.py").touch()
            mounts = launch.input_mounts(profile, assets)
            self.assertEqual(mounts, {"/gt-entry.sh": "entry.sh", target: "inertia-bootstrap.py"})

            entry.write_text('exec python /unrelated.py "$@"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bootstrap path"):
                launch.input_mounts(profile, assets)

    def test_renamed_module_matches_the_recorded_bytes(self):
        profile = {
            "task": "inertia",
            "native_code_id": "inertia",
            "input_mounts": {"/harness-code": "native"},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            native = root / "native"
            native.mkdir()
            original = native / "inertia_archived_entry.py"
            original.write_bytes(b"# recorded source\n")
            public = native / "public.py"
            public.write_bytes(b"# published source\n")
            module = {
                "sha256": launch.digest(public),
                "fixture_sha256": launch.digest(original),
                "fixture_pattern": "inertia_*_entry.py",
            }
            manifest = {"inertia": {"modules": {"inertia_estimator_entry.py": module}}}
            (native / "profiles.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(launch, "BASE", root):
                launch.check_inputs(profile, root)
                original.write_bytes(public.read_bytes())
                with self.assertRaisesRegex(ValueError, "recorded native module"):
                    launch.check_inputs(profile, root)
