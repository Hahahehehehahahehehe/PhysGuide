import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "mailbox_transport", Path(__file__).resolve().parents[1] / "harness/mailbox.py"
)
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)


class NativeMailboxTests(unittest.TestCase):
    def test_polling_a_completed_request_preserves_one_command(self):
        with tempfile.TemporaryDirectory() as folder:
            case = Path(folder)
            mailbox = case / "live-mailbox"
            (mailbox / "commands").mkdir(parents=True)
            (mailbox / "responses").mkdir()
            (mailbox / "ready.json").write_text("{}")
            request = {"request_id": "request-1", "operation": "observe", "arguments": {}}
            data = json.dumps(request, sort_keys=True).encode()
            views = []
            for view in sorted(transport.VIEWS):
                image = view.encode()
                (case / view).write_bytes(image)
                views.append(
                    {
                        "name": view,
                        "sha256": hashlib.sha256(image).hexdigest(),
                        "path": "/harness-output/case/" + view,
                    }
                )
            sensors = {
                "images": views,
                "archive": "native-sensor-archive",
                "depth_archive": "depth",
            }
            reply = {
                "request_sha256": hashlib.sha256(data).hexdigest(),
                "ok": True,
                "result": {"sensors": sensors},
            }
            (mailbox / "responses/request-1.json").write_text(json.dumps(reply))
            first = transport.exchange(case, request, 1)
            again = transport.exchange(case, request, 1)
            self.assertEqual(first, again)
            self.assertEqual([p.name for p in (mailbox / "commands").iterdir()], ["request-1.json"])
            self.assertEqual((mailbox / "commands/request-1.json").read_bytes(), data)
            public = first["reply"]["result"]["sensors"]
            self.assertNotIn("archive", public)
            self.assertNotIn("depth_archive", public)
            self.assertTrue(all("path" not in item for item in public["images"]))
            self.assertEqual({i["name"] for i in first["images"]}, transport.VIEWS)
            changed = dict(request, operation="predict")
            with self.assertRaisesRegex(ValueError, "different contents"):
                transport.exchange(case, changed, 1)
            reply["request_sha256"] = "0" * 64
            (mailbox / "responses/request-1.json").write_text(json.dumps(reply))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                transport.exchange(case, request, 1)


if __name__ == "__main__":
    unittest.main()
