"""Exchange one immutable request with the simulator's live-mailbox worker."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
import time

OPERATIONS = {
    "observe",
    "execute",
    "start_probe",
    "finish_probe",
    "execute_probe",
    "predict",
    "begin_main",
    "abort",
    "align_selected_hole",
}
VIEWS = {"camera_head", "camera_wrist", "tactile_left_tactile_rgb", "tactile_right_tactile_rgb"}


def publish(directory, name, data):
    dest = directory / name
    with tempfile.NamedTemporaryFile(dir=directory, delete=False, suffix=".tmp") as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
    try:
        try:
            os.link(temp.name, dest)
        except FileExistsError:
            if dest.read_bytes() != data:
                raise ValueError("An existing request ID has different contents")
    finally:
        Path(temp.name).unlink(missing_ok=True)


def exchange(case, request, timeout):
    case = Path(case).resolve()
    mailbox = case / "live-mailbox"
    if not (mailbox / "ready.json").is_file():
        raise ValueError("Native worker has not opened its mailbox")
    if (
        set(request) != {"request_id", "operation", "arguments"}
        or request["operation"] not in OPERATIONS
        or not isinstance(request["arguments"], dict)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request["request_id"])
    ):
        raise ValueError("Invalid native request")
    data = json.dumps(request, sort_keys=True, allow_nan=False).encode()
    if len(data) > 131072 or not 0 < timeout <= 720:
        raise ValueError("Invalid native request size or timeout")
    name = request["request_id"] + ".json"
    reply_path = mailbox / "responses" / name
    ended = mailbox / "session-ended.json"
    if ended.exists() and not reply_path.exists():
        if request["operation"] == "abort":
            return {"already_ended": True, "session": json.loads(ended.read_bytes())}
        raise RuntimeError("The native episode has ended")
    publish(mailbox / "commands", name, data)
    deadline = time.monotonic() + timeout
    while not reply_path.is_file():
        if ended.exists() and request["operation"] == "abort" and not reply_path.is_file():
            return {"already_ended": True, "session": json.loads(ended.read_bytes())}
        if time.monotonic() >= deadline or (ended.exists() and not reply_path.is_file()):
            raise TimeoutError("Unresolved native request " + request["request_id"])
        time.sleep(0.1)
    reply = json.loads(reply_path.read_bytes())
    if reply["request_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("Native response hash mismatch")
    images = []
    result = reply.get("result") or {}
    if reply["ok"] and (request["operation"] == "observe" or "next_observation" in result):
        observation = result if request["operation"] == "observe" else result["next_observation"]
        sensors = observation["sensors"]
        if len(sensors["images"]) != 4 or {i["name"] for i in sensors["images"]} != VIEWS:
            raise ValueError("Expected four synchronized public views")
        for item in sensors["images"]:
            name = PurePosixPath(item["path"])
            prefix = PurePosixPath("/harness-output/case")
            path = (
                case / str(name.relative_to(prefix))
                if name.is_relative_to(prefix)
                else case / str(name)
            ).resolve()
            if (
                not path.is_relative_to(case)
                or not path.is_file()
                or path.stat().st_size > 8 * 1024**2
            ):
                raise ValueError("Invalid public image path")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != item["sha256"]:
                raise ValueError("Public image hash mismatch")
            images.append(
                dict(
                    name=item["name"],
                    sha256=item["sha256"],
                    mimeType="image/png",
                    data=base64.b64encode(content).decode("ascii"),
                )
            )
            item.pop("path")
        sensors.pop("archive", None)
        sensors.pop("depth_archive", None)
        sensors["raw_archive_retained_on_server"] = True
    return {"state": "complete", "reply": reply, "images": images}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", type=Path)
    cli.add_argument("--timeout", type=float, required=True)
    args = cli.parse_args()
    request = json.load(sys.stdin)
    if request == {"operation": "check_launch_identity"}:
        # Read only routing metadata. Never pass the hidden condition to the policy.
        host = json.loads((args.case.resolve().parent / "execution-host.json").read_bytes())
        result = {key: host.get(key) for key in ("task", "case_id", "policy_id")}
    else:
        result = exchange(args.case, request, args.timeout)
    print(json.dumps(result, allow_nan=False))
