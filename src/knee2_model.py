"""KneeMIL (v2): shared 2D backbone on 3-slice windows -> tokens with slot and slice-position
embeddings -> small transformer over all windows of the study -> gated attention-MIL pooling,
one attention distribution per finding -> per-finding linear classifier.

Crop, resize to the training resolution and augmentation run on the GPU (gpu_views), the
same function in training and inference (with aug=False it is deterministic).
"""
from __future__ import annotations

import math
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from knee_common import LABELS

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_backbone_weights(backbone: nn.Module, path: str | Path) -> dict:
    """timm safetensors (or torch) file -> headless backbone; classifier keys are ignored."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith(("head.fc.", "classifier.", "fc."))}
    res = backbone.load_state_dict(state, strict=False)
    if res.missing_keys:
        raise RuntimeError(f"pretrained file {path} does not fit the backbone, missing: {res.missing_keys[:5]}")
    return {"unexpected": list(res.unexpected_keys)}


def gpu_views(x: torch.Tensor, res: int, group: int, aug: bool, crop: float = 0.92,
              gen: torch.Generator | None = None) -> torch.Tensor:
    """x uint8 [N,3,H,W] (N = n_series * group) -> normalised float [N,3,res,res].

    Centre crop of `crop` of the field of view, resized to res. With aug=True one random
    rotation / scale / shift and gain / gamma per series (shared by its `group` windows).
    """
    n = x.shape[0]
    ns = n // group
    dev = x.device
    xf = x.float().div_(255.0)
    if aug:
        def r(lo, hi):
            return lo + (hi - lo) * torch.rand(ns, device=dev, generator=gen)
        ang = r(-math.radians(12), math.radians(12))
        sc = crop * r(0.88, 1.12)
        tx, ty = r(-0.06, 0.06), r(-0.06, 0.06)
        gamma, gain = torch.exp(r(-0.25, 0.25)), r(0.9, 1.1)
    else:
        ang = torch.zeros(ns, device=dev)
        sc = torch.full((ns,), crop, device=dev)
        tx = ty = torch.zeros(ns, device=dev)
        gamma = gain = None
    cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    theta = theta.repeat_interleave(group, 0)
    grid = F.affine_grid(theta, (n, 3, res, res), align_corners=False)
    out = F.grid_sample(xf, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if aug:
        g = gamma.repeat_interleave(group).view(n, 1, 1, 1)
        out = out.clamp_min(1e-4).pow(g) * gain.repeat_interleave(group).view(n, 1, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    return (out - mean) / std


class KneeMIL(nn.Module):
    """2D backbone, slot and position embeddings, a transformer layer and one attention map per finding.

    Input: uint8 windows [B,S,K,3,H,W], slot mask [B,S], relative slice positions [B,S,K]. Output: logits [B,12].
    """

    def __init__(self, backbone: str = "convnext_tiny.fb_in22k_ft_in1k", n_slots: int = 5, dim: int = 384,
                 depth: int = 1, heads: int = 8, drop: float = 0.2, drop_path: float = 0.1, att_dim: int = 128,
                 pretrained_file: str | Path | None = None, res: int = 320, crop: float = 0.92,
                 prior: list[float] | None = None, grad_ckpt: bool = False, chunk: int = 0):
        super().__init__()
        self.res, self.crop, self.chunk, self.n_slots = res, crop, chunk, n_slots
        self.enc = timm.create_model(backbone, pretrained=False, num_classes=0, drop_path_rate=drop_path)
        self.load_info = load_backbone_weights(self.enc, pretrained_file) if pretrained_file else None
        if grad_ckpt:
            self.enc.set_grad_checkpointing(True)
        fdim = self.enc.num_features
        self.proj = nn.Sequential(nn.Dropout(drop), nn.Linear(fdim, dim), nn.LayerNorm(dim))
        self.slot_emb = nn.Embedding(n_slots, dim)
        self.pos_emb = nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
        if depth:
            layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=0.1, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        else:
            self.tf = None
        self.norm = nn.LayerNorm(dim)
        n = len(LABELS)
        self.att_v = nn.Linear(dim, att_dim)        # gated attention (Ilse et al., 2018), one map per finding
        self.att_u = nn.Linear(dim, att_dim)
        self.att_w = nn.Linear(att_dim, n)
        self.att_drop = nn.Dropout(drop)
        self.cls_w = nn.Parameter(torch.zeros(n, dim))
        nn.init.trunc_normal_(self.cls_w, std=0.02)
        b0 = torch.zeros(n)
        if prior is not None:
            p = torch.tensor(prior, dtype=torch.float32).clamp(1e-4, 1 - 1e-4)
            b0 = torch.log(p / (1 - p))
        self.cls_b = nn.Parameter(b0)

    def encode(self, img: torch.Tensor) -> torch.Tensor:
        """Backbone features of images [N,3,H,W]; in inference in portions of `chunk` to limit GPU memory."""
        if self.chunk and not self.training and img.shape[0] > self.chunk:
            return torch.cat([self.enc(c) for c in img.split(self.chunk)], 0)
        return self.enc(img)

    def head(self, feat: torch.Tensor, mask: torch.Tensor, pos: torch.Tensor, return_att: bool = False):
        """feat [B,S,K,F], mask [B,S], pos [B,S,K] -> logits [B,12] (and attention [B,T,12])."""
        b, s, k, _ = feat.shape
        slot = torch.arange(s, device=feat.device).view(1, s, 1).expand(b, s, k)
        h = self.proj(feat) + self.slot_emb(slot) + self.pos_emb(pos.unsqueeze(-1).to(feat.dtype))
        h = h.reshape(b, s * k, -1)
        pad = ~(mask > 0).unsqueeze(-1).expand(b, s, k).reshape(b, s * k)
        pad = pad & ~pad.all(1, keepdim=True)          # a study without any series attends to everything
        if self.tf is not None:
            h = self.tf(h, src_key_padding_mask=pad)
        h = self.norm(h)
        a = self.att_w(self.att_drop(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))))
        a = a.float().masked_fill(pad.unsqueeze(-1), -1e4).softmax(1)          # [B,T,12]
        pooled = torch.einsum("btc,btd->bcd", a, h.float())                     # [B,12,D]
        logits = (pooled * self.cls_w.float()).sum(-1) + self.cls_b.float()
        return (logits, a) if return_att else logits

    def forward(self, x: torch.Tensor, mask: torch.Tensor, pos: torch.Tensor, aug: bool = False,
                gen: torch.Generator | None = None) -> torch.Tensor:
        """x uint8 [B,S,K,3,H,W], mask [B,S], pos [B,S,K] -> logits [B,12]."""
        b, s, k = x.shape[:3]
        keep = mask.reshape(-1) > 0
        feat = None
        if bool(keep.any()):
            xv = x.reshape(b * s, k, *x.shape[3:])[keep].flatten(0, 1)
            img = gpu_views(xv, self.res, k, aug, self.crop, gen).contiguous(memory_format=torch.channels_last)
            f = self.encode(img)
            feat = f.new_zeros(b * s, k, f.shape[-1])
            feat[keep] = f.view(-1, k, f.shape[-1])
        if feat is None:
            feat = torch.zeros(b * s, k, self.enc.num_features, device=x.device)
        return self.head(feat.view(b, s, k, -1), mask, pos)
