"""Global-attention estimator for physical properties."""

import re
from dataclasses import dataclass

import torch
from torch import nn

from .calibration import (
    VariableTimeCalibration,
    IsolatedTaskHead,
    ROUTES,
    branch_key,
    fit_statistics,
)
from .encoders import ImageTokens, MarkerTokens, TimeEmbedding
from .tasks import TASKS, OBS_KEYS, protocol


STREAMS = ("vision_rgb", "vision_flow", "tactile_rgb", "tactile_flow", "marker")


PROPERTY_ROUTES = {
    t: {p: (d["atoms"][0] if t not in ROUTES else ROUTES[t][p]) for p in d["properties"]}
    for t, d in TASKS.items()
}


@dataclass(frozen=True)
class EqualFiveConfig:
    d_model: int = 256
    n_heads: int = 8
    self_layers: int = 4
    patch_grid: int = 2
    ff_multiplier: int = 4
    dropout: float = 0.1
    image_encoder: str = "resnet18"
    flow_input_scale: float = 20.0


class JointEncoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.d_model
        self.self_attn = nn.MultiheadAttention(d, c.n_heads, dropout=c.dropout, batch_first=True)
        self.linear1 = nn.Linear(d, d * c.ff_multiplier)
        self.linear2 = nn.Linear(d * c.ff_multiplier, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.dropout = nn.Dropout(c.dropout)
        self.dropout1 = nn.Dropout(c.dropout)
        self.dropout2 = nn.Dropout(c.dropout)
        self.activation = nn.GELU()

    def forward(self, x, padding, attention_mask=None):
        s = self.norm1(x)
        a, _ = self.self_attn(s, s, s, key_padding_mask=padding, attn_mask=attention_mask, need_weights=False)
        x = (x + self.dropout1(a)).masked_fill(padding[..., None], 0)
        f = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x)))))
        return (x + self.dropout2(f)).masked_fill(padding[..., None], 0)


class JointEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.ModuleList([JointEncoderLayer(c) for _ in range(c.self_layers)])
        self.norm = nn.LayerNorm(c.d_model)

    def forward(self, x, padding):
        for layer in self.layers:
            x = layer(x, padding)
        return self.norm(x).masked_fill(padding[..., None], 0)


class ClosedLoopEncoder(JointEncoder):
    """Two within-modality layers followed by two cross-modality layers."""

    def __init__(self, c):
        super().__init__(c)
        # Each of the five streams contributes 24 frames × two sensors × four slots.
        tactile = torch.arange(960) >= 384
        cross = tactile[:, None] != tactile[None, :]
        self.register_buffer("cross", cross, persistent=False)
        self.register_buffer("within", ~cross, persistent=False)

    def forward(self, x, padding):
        for i, layer in enumerate(self.layers):
            x = layer(x, padding, self.cross if i < 2 else self.within)
        return self.norm(x).masked_fill(padding[..., None], 0)


class PhysGuideEstimator(nn.Module):
    def __init__(self, config, protocols):
        super().__init__()
        architecture = str(config["architecture"])
        hierarchical = architecture == "equal_five_intra2_cross2_v1"
        if not hierarchical and not re.fullmatch(r"global_transformer|e\d+_global_transformer_v1", architecture):
            raise ValueError("Unsupported PhysGuide estimator architecture")
        self.c = EqualFiveConfig(**config["model"])
        self.config = config
        if self.c != EqualFiveConfig() or config["frames"] != 24:
            raise ValueError("Incompatible encoder configuration or frame count")
        if config["training"].get("modality_dropout", 0) != 0:
            raise ValueError("The property estimator expects all five sensor streams")
        self.frames = 24
        self.protocol_names = sorted(protocols)
        self.current_epoch = 0
        if len(self.protocol_names) != 11:
            raise ValueError("Expected 11 probe protocols")
        c = self.c
        d = c.d_model
        # Retain .rgb.layers/.flow.layers names for the proven backbone LR
        # grouping and layer4-unfreeze audit. Each pair shares across sources.
        self.vision_tokens = nn.ModuleDict(dict(rgb=ImageTokens(3, c), flow=ImageTokens(2, c)))
        self.tactile_tokens = nn.ModuleDict(dict(rgb=ImageTokens(3, c), flow=ImageTokens(2, c)))
        self.marker_point_encoder = MarkerTokens(c)
        self.marker_velocity = nn.Linear(2, d, bias=False)
        self.time = TimeEmbedding(d)
        self.modality_embedding = nn.Embedding(5, d)
        self.source_embedding = nn.Embedding(4, d)
        self.slot_embedding = nn.Embedding(20, d)
        self.protocol_embeddings = nn.Embedding(11, d)
        self.input_norm = nn.LayerNorm(d)
        self.encoder = ClosedLoopEncoder(c) if hierarchical else JointEncoder(c)
        self.readout = nn.MultiheadAttention(d, c.n_heads, dropout=c.dropout, batch_first=True)
        self.queries = nn.ParameterDict(
            {
                branch_key(t, p): nn.Parameter(torch.randn(1, 1, d) * 0.02)
                for t, v in TASKS.items()
                for p in v["properties"]
            }
        )
        self.heads = nn.ModuleDict(
            {t: IsolatedTaskHead(d, v["properties"]) for t, v in TASKS.items()}
        )
        self.calibrations = nn.ModuleDict(
            {
                p: VariableTimeCalibration(24, protocols[p]["calibration"])
                for p in self.protocol_names
            }
        )

    def image_modules(self):
        return [
            getattr(getattr(self, m), s)
            for m in ["vision_tokens", "tactile_tokens"]
            for s in ["rgb", "flow"]
        ]

    def initialize_images(self, state):
        for m in self.image_modules():
            m.initialize_imagenet(state)

    def set_epoch(self, epoch):
        self.current_epoch = epoch
        for image in self.image_modules():
            for name, p in image.layers.named_parameters():
                p.requires_grad_(
                    epoch > self.config["training"]["freeze_epochs"] and name.startswith("layer4.")
                )

    def fit_statistics(self, cache):
        return fit_statistics(self, cache)

    def tokenize_atom(self, obs, bank):
        if set(obs) != OBS_KEYS:
            raise ValueError("The estimator expects eight observation tensors")
        mask = obs["frame_mask"]
        b, t = mask.shape
        if t != 24 or bank not in self.protocol_names:
            raise ValueError("Wrong atomic input shape or protocol")
        time = self.time(obs["time_s"], mask)
        displacement, velocity = self.calibrations[bank](
            obs["marker_displacement"], obs["time_s"], mask
        )
        protocol = self.protocol_embeddings.weight[self.protocol_names.index(bank)]
        outputs = []
        paddings = []
        for i, name in enumerate(STREAMS):
            valid = mask.clone()
            if name in ["vision_flow", "tactile_flow"]:
                valid[:, 0] = False
            if i < 4:
                family = self.vision_tokens if i < 2 else self.tactile_tokens
                module = family["rgb" if name.endswith("rgb") else "flow"]
                images = obs[name].masked_fill(~valid[:, :, None, None, None, None], 0)
                content = module(images)
            else:
                mv = mask[:, :, None, None, None]
                content = self.marker_point_encoder(
                    displacement.masked_fill(~mv, 0), obs["marker_reference"].masked_fill(~mv, 0)
                )
                content = content + self.marker_velocity(velocity)[:, :, :, None, :]
            if content.shape != (b, 24, 2, 4, 256):
                raise ValueError("Wrong frontend token shape: " + name)
            source = (
                self.source_embedding.weight[:2] if i < 2 else self.source_embedding.weight[2:4]
            )
            slots = self.slot_embedding.weight[i * 4 : (i + 1) * 4]
            context = (
                time[:, :, None, None, :]
                + source[None, None, :, None, :]
                + slots[None, None, None, :, :]
                + self.modality_embedding.weight[i]
                + protocol
            )
            tokens = self.input_norm(content + context)
            valid_tokens = valid[:, :, None, None].expand(b, 24, 2, 4)
            outputs.append(tokens.masked_fill(~valid_tokens[..., None], 0).flatten(1, 3))
            paddings.append(~valid_tokens.flatten(1, 3))
        return torch.cat(outputs, 1), torch.cat(paddings, 1)

    def encode_atom(self, obs, bank, segment=0):
        tokens, padding = self.tokenize_atom(obs, bank)
        return self.encoder(tokens, padding), padding

    def forward(self, task, observations):
        definition = TASKS[task]
        if set(observations) != set(definition["atoms"]):
            raise ValueError("Incomplete own-probe inputs")
        encoded = {
            a: self.encode_atom(observations[a], protocol(task, a), i)
            for i, a in enumerate(definition["atoms"])
        }
        features = {}
        for prop in definition["properties"]:
            tokens, padding = encoded[PROPERTY_ROUTES[task][prop]]
            query = self.queries[branch_key(task, prop)].expand(len(tokens), -1, -1)
            h, _ = self.readout(query, tokens, tokens, key_padding_mask=padding, need_weights=False)
            features[prop] = h[:, 0]
        return self.heads[task](features)
