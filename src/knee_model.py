"""KneeNet: shared 2D backbone over all slices of all slots, mean+max pooling over slices, linear head."""
from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn

from knee_common import LABELS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_backbone_weights(backbone: nn.Module, path: str | Path) -> dict:
    """Load a timm safetensors file into a headless backbone. Classifier keys are ignored."""
    from safetensors.torch import load_file
    state = load_file(str(path))
    state = {k: v for k, v in state.items() if not k.startswith(("head.fc.", "classifier.", "fc."))}
    res = backbone.load_state_dict(state, strict=False)
    if res.missing_keys:
        raise RuntimeError(f"pretrained file {path} does not fit the backbone, missing: {res.missing_keys[:5]}")
    return {"unexpected": list(res.unexpected_keys)}


class KneeNet(nn.Module):
    """Input x: uint8 or float [B,S,K,3,H,W] (0..255) and slot_mask [B,S]. Output logits [B,12]."""

    def __init__(self, backbone_name: str = "convnext_nano.in12k_ft_in1k", n_slots: int = 3, pool: str = "meanmax",
                 pretrained_file: str | Path | None = None, drop_path: float = 0.1, head_drop: float = 0.3):
        super().__init__()
        if pool != "meanmax":
            raise NotImplementedError(f"pool={pool!r}: only 'meanmax' is implemented in the baseline")
        self.n_slots = n_slots
        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0, drop_path_rate=drop_path)
        self.load_info = load_backbone_weights(self.backbone, pretrained_file) if pretrained_file else None
        self.dim = self.backbone.num_features
        self.norm = nn.LayerNorm(n_slots * 2 * self.dim)
        self.drop = nn.Dropout(head_drop)
        self.fc = nn.Linear(n_slots * 2 * self.dim, len(LABELS))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255.0, persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255.0, persistent=False)

    def forward(self, x: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
        """Logits [B,12]; a slot with mask 0 contributes zeros."""
        b, s, k, c, h, w = x.shape
        img = x.reshape(b * s * k, c, h, w).float()
        img = ((img - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        f = self.backbone(img).reshape(b, s, k, self.dim)
        p = torch.cat([f.mean(dim=2), f.amax(dim=2)], dim=-1)       # [B,S,2D]
        p = p * slot_mask.to(p.dtype).unsqueeze(-1)                  # empty slot -> zeros
        z = p.reshape(b, s * 2 * self.dim)
        return self.fc(self.drop(self.norm(z)))
