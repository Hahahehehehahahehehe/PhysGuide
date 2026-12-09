"""Visual, tactile and temporal token encoders."""

from collections import OrderedDict
import math

import torch
from torch import nn


class ImageTokens(nn.Module):
    """Per-frame spatial tokens, shared across the two sources of one modality."""

    def __init__(self, channels, config):
        super().__init__()
        d, grid = config.d_model, config.patch_grid
        self.is_resnet = config.image_encoder == "resnet18"
        self.channels = channels
        self.flow_input_scale = config.flow_input_scale
        if self.is_resnet:
            from torchvision.models import resnet18

            backbone = resnet18(weights=None)
            if channels == 2:
                backbone.conv1 = nn.Conv2d(2, 64, 7, stride=2, padding=3, bias=False)
            self.layers = nn.Sequential(
                OrderedDict(
                    (name, getattr(backbone, name))
                    for name in (
                        "conv1",
                        "bn1",
                        "relu",
                        "maxpool",
                        "layer1",
                        "layer2",
                        "layer3",
                        "layer4",
                    )
                )
            )
            self.projection = nn.Conv2d(512, d, 1)
            self.spatial_pool = nn.AdaptiveAvgPool2d((grid, grid))
            self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.train(True)
            return
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 32, 5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, d, 3, stride=2, padding=1),
            nn.GroupNorm(1, d),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((grid, grid)),
        )

    def train(self, mode=True):
        super().train(mode)
        if self.is_resnet:
            # Fixed pretrained statistics avoid tiny-batch and padded-frame leakage.
            for module in self.layers.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def initialize_imagenet(self, state):
        if not self.is_resnet:
            raise ValueError("ImageNet initialization requires ResNet")
        weights = {name: value for name, value in state.items() if not name.startswith("fc.")}
        if self.channels == 2:
            weights["conv1.weight"] = (
                weights["conv1.weight"].mean(dim=1, keepdim=True).repeat(1, 2, 1, 1) * 1.5
            )
        self.layers.load_state_dict(weights, strict=True)

    def forward(self, images):
        b, t, sources, channels, h, w = images.shape
        images = images.reshape(b * t * sources, channels, h, w)
        if self.is_resnet:
            images = (
                (images - self.rgb_mean) / self.rgb_std
                if channels == 3
                else images * self.flow_input_scale
            )
        encoded = self.layers(images)
        if self.is_resnet:
            encoded = self.spatial_pool(self.projection(encoded))
        return encoded.flatten(2).transpose(1, 2).reshape(b, t, sources, -1, encoded.shape[1])


class MarkerTokens(nn.Module):
    """Keep per-point reference position and motion, then learn a few summaries.

    Learned queries attend to all 64 points separately for every finger/frame;
    unlike the old ridge head, marker displacements are not averaged first.
    """

    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.point_encoder = nn.Sequential(
            nn.Linear(4, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d)
        )
        self.queries = nn.Parameter(torch.randn(1, config.patch_grid**2, d) * 0.02)
        self.pool = nn.MultiheadAttention(
            d, config.n_heads, dropout=config.dropout, batch_first=True
        )

    def forward(self, displacement, reference):
        b, t, fingers, points, _ = displacement.shape
        encoded = self.point_encoder(torch.cat([reference, displacement], dim=-1))
        encoded = encoded.reshape(b * t * fingers, points, -1)
        tokens, _ = self.pool(
            self.queries.expand(len(encoded), -1, -1), encoded, encoded, need_weights=False
        )
        return tokens.reshape(b, t, fingers, self.queries.shape[1], -1)


class TimeEmbedding(nn.Module):
    """Actual elapsed seconds and sampling intervals, including nonuniform export."""

    def __init__(self, d):
        super().__init__()
        self.register_buffer("frequencies", math.pi * torch.tensor([1.0, 2.0, 4.0, 8.0]))
        self.project = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, time_s, frame_mask):
        time_s = time_s.masked_fill(~frame_mask, 0)
        delta = torch.zeros_like(time_s)
        delta[:, 1:] = time_s[:, 1:] - time_s[:, :-1]
        delta = delta.masked_fill(~frame_mask, 0)
        angles = time_s[..., None] * self.frequencies
        return self.project(
            torch.cat([time_s[..., None], delta[..., None], angles.sin(), angles.cos()], dim=-1)
        )
