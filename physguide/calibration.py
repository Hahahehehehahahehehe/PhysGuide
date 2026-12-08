"""Probe calibration and property-specific target transforms."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .tasks import TASKS, protocol


class ProbeMarkerCalibration(nn.Module):
    def __init__(self, frames, scale_floor=1e-3):
        super().__init__()
        self.frames, self.scale_floor = frames, scale_floor
        self.register_buffer("center", torch.zeros(1, frames, 2, 64, 2))
        self.register_buffer("scale", torch.ones(1, frames, 2, 64, 2))
        self.register_buffer("velocity_center", torch.zeros(1, frames, 2, 2))
        self.register_buffer("velocity_scale", torch.ones(1, frames, 2, 2))
        self.register_buffer("time_grid", torch.zeros(frames))
        self.register_buffer("fitted", torch.tensor(False))

    def check_grid(self, displacement, time_s, mask):
        if (
            displacement.shape[1:] != (self.frames, 2, 64, 2)
            or mask.shape != displacement.shape[:2]
        ):
            raise ValueError("Marker calibration requires its configured fixed probe frame count")
        if (
            mask.dtype != torch.bool
            or (mask.sum(1) < 2).any()
            or (mask[:, 1:] & ~mask[:, :-1]).any()
        ):
            raise ValueError("Marker mask must contain at least two frames in a contiguous prefix")
        if time_s.shape != mask.shape or not torch.isfinite(time_s[mask]).all():
            raise ValueError("Invalid marker timestamps")
        if ((time_s[:, 1:] - time_s[:, :-1])[mask[:, 1:]] <= 0).any():
            raise ValueError("Marker timestamps must increase")
        if self.fitted and not torch.allclose(
            time_s[mask], self.time_grid.expand_as(time_s)[mask], atol=1e-4, rtol=0
        ):
            raise ValueError("Probe sampling grid differs from fitted marker calibration")

    @staticmethod
    def velocity(displacement, time_s, mask):
        # Finite differences use real elapsed time; first frame has no predecessor.
        safe = displacement.masked_fill(~mask[:, :, None, None, None], 0)
        mean = safe.mean(-2)
        velocity = torch.zeros_like(mean)
        valid = mask[:, 1:] & mask[:, :-1]
        dt = (time_s[:, 1:] - time_s[:, :-1]).masked_fill(~valid, 1)
        velocity[:, 1:] = (mean[:, 1:] - mean[:, :-1]) / dt[:, :, None, None]
        return velocity.masked_fill(~mask[:, :, None, None], 0)

    def fit(self, displacement, time_s, mask):
        if self.fitted:
            raise ValueError("Marker statistics are frozen; construct a new model to refit")
        self.check_grid(displacement, time_s, mask)
        if not mask.all() or len(displacement) < 2:
            raise ValueError("Fit calibration on at least two complete training probes")
        if not torch.isfinite(displacement).all():
            raise ValueError("Nonfinite training markers")
        if not torch.allclose(time_s, time_s[:1].expand_as(time_s), atol=1e-4, rtol=0):
            raise ValueError("Time-dependent calibration requires one consistent atomic probe grid")
        velocity = self.velocity(displacement, time_s, mask)
        with torch.no_grad():
            self.center.copy_(displacement.mean(0, keepdim=True))
            self.scale.copy_(
                displacement.std(0, unbiased=False, keepdim=True).clamp_min(self.scale_floor)
            )
            self.velocity_center.copy_(velocity.mean(0, keepdim=True))
            self.velocity_scale.copy_(
                velocity.std(0, unbiased=False, keepdim=True).clamp_min(self.scale_floor)
            )
            self.time_grid.copy_(time_s[0])
            self.fitted.fill_(True)

    def forward(self, displacement, time_s, mask):
        if not self.fitted:
            raise ValueError("Fit marker statistics on training episodes before inference")
        self.check_grid(displacement, time_s, mask)
        normalized = (displacement - self.center) / self.scale
        velocity = (
            self.velocity(displacement, time_s, mask) - self.velocity_center
        ) / self.velocity_scale
        velocity[:, 0] = 0
        return (
            normalized.masked_fill(~mask[:, :, None, None, None], 0),
            velocity.masked_fill(~mask[:, :, None, None], 0),
        )


class VariableTimeCalibration(ProbeMarkerCalibration):
    """Independent protocol bank: stage slots, or time-pooled for irregular grids."""

    def __init__(self, frames, mode):
        super().__init__(frames, 1e-3)
        self.mode = mode

    def check_grid(self, displacement, time_s, mask):
        if self.mode == "fixed_grid":
            return super().check_grid(displacement, time_s, mask)
        if (
            displacement.shape[1:] != (self.frames, 2, 64, 2)
            or time_s.shape != mask.shape
            or not mask.all()
        ):
            raise ValueError("Complete versioned probe required")
        if (
            not torch.isfinite(displacement).all()
            or not torch.isfinite(time_s).all()
            or (time_s[:, 1:] <= time_s[:, :-1]).any()
        ):
            raise ValueError("Invalid measured marker/timestamps")
        if (time_s[:, 0].abs() > 1e-6).any():
            raise ValueError("Start-relative timestamps required")

    def fit(self, displacement, time_s, mask):
        if self.mode == "fixed_grid":
            return super().fit(displacement, time_s, mask)
        if self.fitted or len(displacement) < 2:
            raise ValueError("Fit training statistics once")
        self.check_grid(displacement, time_s, mask)
        velocity = self.velocity(displacement, time_s, mask)
        axes = (0, 1) if self.mode == "time_pooled" else (0,)
        with torch.no_grad():
            self.center.copy_(displacement.mean(axes, keepdim=True))
            self.scale.copy_(
                displacement.std(axes, unbiased=False, keepdim=True).clamp_min(self.scale_floor)
            )
            vel = velocity[:, 1:] if self.mode == "time_pooled" else velocity
            self.velocity_center.copy_(vel.mean(axes, keepdim=True))
            self.velocity_scale.copy_(
                vel.std(axes, unbiased=False, keepdim=True).clamp_min(self.scale_floor)
            )
            self.time_grid.copy_(time_s.mean(0))
            self.fitted.fill_(True)


class TargetHead(nn.Module):
    def __init__(self, d, properties):
        super().__init__()
        self.properties = properties
        self.net = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, len(properties))
        )
        nn.init.normal_(self.net[-1].weight, std=0.005)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("center", torch.zeros(len(properties)))
        self.register_buffer("scale", torch.ones(len(properties)))
        self.register_buffer("fitted", torch.tensor(False))

    def transform(self, y):
        return torch.stack(
            [
                y[:, i].log() if p == "youngs_modulus" else y[:, i]
                for i, p in enumerate(self.properties)
            ],
            -1,
        )

    def fit(self, y):
        if self.fitted:
            raise ValueError("Target statistics already frozen")
        v = self.transform(y.double())
        if not torch.isfinite(v).all() or len(v) < 2:
            raise ValueError("Invalid training targets")
        with torch.no_grad():
            self.center.copy_(v.mean(0))
            self.scale.copy_(v.std(0, unbiased=False).clamp_min(1e-6))
            self.fitted.fill_(True)

    def forward(self, features):
        if not self.fitted:
            raise ValueError("Unfitted target calibration")
        with torch.autocast(device_type=features.device.type, enabled=False):
            raw = self.net(features.float())
            values = []
            for i, p in enumerate(self.properties):
                if p == "youngs_modulus":
                    v = (self.center[i] + self.scale[i] * raw[:, i]).exp()
                elif p == "center_of_mass_offset_x":
                    v = self.center[i] + self.scale[i] * raw[:, i]
                else:
                    v = self.center[i] * F.softplus(raw[:, i] + math.log(math.expm1(1.0)))
                values.append(v)
            return torch.stack(values, -1)

    def normalized(self, y):
        return (self.transform(y.float()) - self.center) / self.scale

    def loss(self, pred, target, valid=None):
        with torch.autocast(device_type=pred.device.type, enabled=False):
            valid = torch.ones_like(target, dtype=torch.bool) if valid is None else valid
            if not valid.any():
                raise ValueError("No supervised target")
            # Mask before log/subtraction, allowing genuinely missing target values.
            safe = torch.where(valid, target, pred.detach())
            diff = F.smooth_l1_loss(self.normalized(pred), self.normalized(safe), reduction="none")
            return diff[valid].mean()


def fit_statistics(self, cache):
    fit_ids = {}
    for task, definition in TASKS.items():
        rows = [r for r in cache if r[0]["task"] == task and r[0]["split"] == "train"]
        self.heads[task].fit(
            torch.tensor([[r[0]["labels"][p] for p in definition["properties"]] for r in rows])
        )
        fit_ids[task] = [r[0]["id"] for r in rows]
        for atom in definition["atoms"]:
            clocks = {"marker_time_s" in r[1][atom] for r in rows}
            if len(clocks) != 1:
                raise ValueError("Mixed marker timestamp policies in one protocol")
            time_key = "marker_time_s" if True in clocks else "time_s"
            values = {
                k: torch.cat([r[1][atom][time_key if k == "time_s" else k] for r in rows])
                for k in ["marker_displacement", "time_s", "frame_mask"]
            }
            self.calibrations[protocol(task, atom)].fit(
                values["marker_displacement"], values["time_s"], values["frame_mask"]
            )
    return fit_ids


ROUTES = {
    "industrial": {"mass_kg": "mass", "track_friction": "friction"},
    "payload": {"mass_kg": "mass", "center_of_mass_offset_x": "com"},
    "inhand": {"finger_object_friction": "friction", "center_of_mass_offset_x": "com"},
}


def branch_key(task, prop):
    return task + "__" + prop


class IsolatedTaskHead(nn.Module):
    """Independent scalar MLPs; preserve the original vector target/loss API."""

    def __init__(self, d, properties):
        super().__init__()
        self.properties = list(properties)
        self.scalar = nn.ModuleDict({p: TargetHead(d, [p]) for p in self.properties})

    def fit(self, y):
        if y.ndim != 2 or y.shape[1] != len(self.properties):
            raise ValueError("Target columns differ from task property contract")
        for i, p in enumerate(self.properties):
            self.scalar[p].fit(y[:, i : i + 1])

    def forward(self, features):
        if set(features) != set(self.properties):
            raise ValueError("Each property needs its own feature")
        return torch.cat([self.scalar[p](features[p]) for p in self.properties], -1)

    def normalized(self, y):
        if y.ndim != 2 or y.shape[1] != len(self.properties):
            raise ValueError("Wrong task output/target shape")
        return torch.cat(
            [self.scalar[p].normalized(y[:, i : i + 1]) for i, p in enumerate(self.properties)], -1
        )

    def loss(self, pred, target, valid=None):
        # The unchanged task loss averages the attributes before task loss/8.
        return TargetHead.loss(self, pred, target, valid)
