"""Serve a Python policy through the harness chat interface on loopback.

Run with --adapter my_module:decide. Without an adapter, serve only the four-image
diagnostic from harness/check-service.mjs. The diagnostic has no robot policy.
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import import_module
from io import BytesIO
import json
import uuid


def action_chunk(observation, actions):
    """Wrap one or two motion intents matching the tool schema returned by the harness."""
    if not 1 <= len(actions) <= 2:
        raise ValueError("Expected one or two motion intents")
    return "act_chunk", dict(observation_version=observation["observation_version"],
                             observation_token=observation["observation_token"],
                             action_id=uuid.uuid4().hex, actions=actions)


def diagnostic(messages, tools):
    from PIL import Image
    if set(tools) != {"read_views", "report_colors"}:
        raise ValueError("Robot episodes require --adapter module:function")
    content = messages[-1]["content"]
    if isinstance(content, str):
        return "read_views", {}
    colors = {(255, 0, 0): "red", (0, 255, 0): "green", (0, 0, 255): "blue", (255, 255, 0): "yellow"}
    result = {}
    for label, view in zip(content[::2], content[1::2], strict=True):
        channel = json.loads(label["text"])["sensor_channel"]
        data = base64.b64decode(view["image_url"]["url"].split(",", 1)[1])
        with Image.open(BytesIO(data)) as image:
            result[channel] = colors[image.convert("RGB").getpixel((0, 0))]
    return "report_colors", result


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 256 * 1024**2:
                return self.send_error(413)
            req = json.loads(self.rfile.read(size))
            tools = {t["function"]["name"]: t["function"] for t in req["tools"]}
            name, arguments = self.server.decide(req["messages"], tools)
            if name not in tools or not isinstance(arguments, dict):
                raise ValueError("Adapter must select a registered tool and return an argument dictionary")
            call = dict(id=uuid.uuid4().hex, type="function", function=dict(
                name=name, arguments=json.dumps(arguments, allow_nan=False)))
            data = json.dumps({"choices": [{"message": {"role": "assistant", "tool_calls": [call]}}]}).encode()
        except (KeyError, ValueError, TypeError) as error:
            self.log_error("%s", error)
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", help="importable module:function returning (tool_name, argument_dict)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    decide = diagnostic
    if args.adapter:
        module, function = args.adapter.split(":", 1)
        decide = getattr(import_module(module), function)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.decide = decide
        print(f"Listening on http://127.0.0.1:{server.server_port}/v1/chat/completions", flush=True)
        server.serve_forever()
