"""Load the pretrained property estimator or a checkpoint from the trainer."""

import json
from importlib.resources import files

import torch

from .data import file_sha256
from .frames import VERSION, policy_sha256
from .model import PhysGuideEstimator
from .tasks import TASKS

PRETRAINED_SHA256 = "d36757da07350a20620ae027c76eafe9f88325b4950e973413ef8dcff36cf457"
CLOSED_LOOP_SHA256 = "0d324da5b7be1d68a73db11cab53f6e4b8a57b40d944426cff20e48fb0378ac2"
IMAGENET_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def config():
    return json.loads(files("physguide").joinpath("estimator.json").read_text(encoding="utf-8"))


def build_model():
    settings = config()
    protocols = {
        key: {"calibration": mode} for key, mode in settings["input"]["calibration"].items()
    }
    return PhysGuideEstimator(settings, protocols)


def load_model(checkpoint, device="cpu", *, trained=False):
    checksum = None if trained else file_sha256(checkpoint)
    if not trained and checksum not in {PRETRAINED_SHA256, CLOSED_LOOP_SHA256}:
        raise ValueError("Pretrained estimator checkpoint SHA-256 mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if trained:
        if state.get("format") != "physguide-global-v1":
            raise ValueError("Expected a PhysGuide training checkpoint")
    if state.get("input_policy") != VERSION or state.get("frame_policy_sha256") != policy_sha256():
        raise ValueError("Frame policy differs from the checkpoint")
    if checksum == CLOSED_LOOP_SHA256:
        if state["config"]["architecture"] != "equal_five_intra2_cross2_v1":
            raise ValueError("Unexpected closed-loop predictor architecture")
        model = PhysGuideEstimator(state["config"], state["protocols"])
    else:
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
