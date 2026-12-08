"""Load the released E93 state or weights produced by the portable trainer."""

import json
from importlib.resources import files

import torch

from .data import file_sha256
from .frames import VERSION, policy_sha256
from .model import PhysGuideEstimator
from .tasks import TASKS

E93_SHA256 = "d36757da07350a20620ae027c76eafe9f88325b4950e973413ef8dcff36cf457"
IMAGENET_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def config():
    return json.loads(files("physguide").joinpath("e93.json").read_text(encoding="utf-8"))


def build_model():
    settings = config()
    protocols = {
        key: {"calibration": mode} for key, mode in settings["input"]["calibration"].items()
    }
    return PhysGuideEstimator(settings, protocols)


def load_model(checkpoint, device="cpu", *, trained=False):
    if not trained and file_sha256(checkpoint) != E93_SHA256:
        raise ValueError("Expected the released E93 checkpoint SHA-256")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if trained:
        if state.get("format") != "physguide-global-v1":
            raise ValueError("Expected a PhysGuide training checkpoint")
    elif (
        state.get("epoch") != 93 or state.get("model_type") != "joint8_e130_architecture_control_v1"
    ):
        raise ValueError("Expected the released E93 global model")
    if state.get("input_policy") != VERSION or state.get("frame_policy_sha256") != policy_sha256():
        raise ValueError("Frame policy differs from the checkpoint")
    model = build_model()
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def tensors(probes, device):
    return {
        atom: {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in values.items()}
        for atom, values in probes.items()
    }


@torch.inference_mode()
def predict(model, task, probes, device):
    values = model(task, tensors(probes, device)).squeeze(0).cpu().tolist()
    return dict(zip(TASKS[task]["properties"], values, strict=True))
