import math

import timm
import torch
import torch.nn as nn

from common import ROOT, read_yaml

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class HubBackbone(nn.Module):
    def __init__(self, spec, pretrained):
        super().__init__()
        self.net = torch.hub.load(spec["repo"], spec["name"], pretrained=pretrained, trust_repo=True, skip_validation=True)
        self.dim = self.net.embed_dim
        self.mean, self.std = IMAGENET

    def forward(self, x):
        out = self.net.forward_features(x)
        return out["x_norm_clstoken"], out["x_norm_patchtokens"]


class TimmBackbone(nn.Module):
    def __init__(self, spec, pretrained, img):
        super().__init__()
        kwargs = dict(spec.get("kwargs", {}))
        if "swin" in spec["name"]:
            kwargs["img_size"] = img
        self.net = timm.create_model(spec["name"], pretrained=pretrained, num_classes=0, **kwargs)
        self.dim = self.net.num_features
        data = timm.data.resolve_model_data_config(self.net)
        self.mean, self.std = data["mean"], data["std"]

    def forward(self, x):
        return self.net(x), None


class VimBackbone(nn.Module):
    def __init__(self, spec, pretrained, img):
        super().__init__()
        from vim import load_vim

        self.net = load_vim(spec["repo"], pretrained, img)
        self.dim = self.net.num_features
        self.mean, self.std = IMAGENET

    def forward(self, x):
        return self.net(x), None


class TinyBackbone(nn.Module):
    def __init__(self, img):
        super().__init__()
        self.net = timm.models.vision_transformer.VisionTransformer(img_size=img, patch_size=16, embed_dim=48, depth=2, num_heads=4, num_classes=0)
        self.dim = 48
        self.mean, self.std = IMAGENET

    def forward(self, x):
        tokens = self.net.forward_features(x)
        return tokens[:, 0], tokens[:, 1:]


def build_backbone(cfg):
    name = cfg["model"]["force_backbone"] or cfg["model"]["backbone"]
    spec = read_yaml(ROOT / "configs" / "backbones.yaml")[name]
    pretrained, img = cfg["model"]["pretrained"], cfg["train"]["img"]
    if spec["source"] == "hub":
        return HubBackbone(spec, pretrained)
    if spec["source"] == "timm":
        return TimmBackbone(spec, pretrained, img)
    if spec["source"] == "vim":
        return VimBackbone(spec, pretrained, img)
    return TinyBackbone(img)


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        self.drop = nn.Dropout(dropout)
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(self.drop(x))) * self.scale


def add_lora(net, rank, alpha, dropout):
    parents = [m for m in net.modules() if isinstance(getattr(m, "qkv", None), nn.Linear)]
    for module in parents:
        module.qkv = LoRA(module.qkv, rank, alpha, dropout)
    return len(parents)


class TiedAttention(nn.Module):
    def __init__(self, dim, width, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim, width, bias=False)
        self.key = nn.Linear(dim, width, bias=False)
        self.value = nn.Linear(dim, width, bias=False)
        for layer in (self.query, self.key, self.value):
            nn.init.xavier_uniform_(layer.weight)

    def split(self, x):
        b, n, w = x.shape
        return x.view(b, n, self.heads, w // self.heads).transpose(1, 2)

    def forward(self, target, source):
        q, k, v = self.split(self.query(target)), self.split(self.key(source)), self.split(self.value(source))
        weights = (q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])).softmax(-1)
        out = (weights @ v).transpose(1, 2).flatten(2)
        return out @ self.value.weight, weights.mean(1)


class EmotionModel(nn.Module):
    def __init__(self, cfg, outputs):
        super().__init__()
        m = cfg["model"]
        self.tune, self.K, self.use_global = m["tune"], m["K"], m["use_global"]
        self.backbone = build_backbone(cfg)
        dim = self.backbone.dim
        if self.tune != "full":
            self.backbone.requires_grad_(False)
        if self.tune == "lora" and add_lora(self.backbone, m["lora_r"], m["lora_alpha"], m["lora_dropout"]) == 0:
            raise ValueError("no fused qkv projection found")
        self.cross = self.relation = None
        if self.K:
            self.queries = nn.Parameter(torch.randn(1, self.K, dim) * 0.02)
            self.cross = TiedAttention(dim, m["da"], m["heads"])
            if m["relational"]:
                self.relation = TiedAttention(dim, m["da"], m["heads"])
        width = dim * (self.K + int(self.use_global))
        if m["hidden"]:
            self.head = nn.Sequential(nn.Linear(width, m["hidden"]), nn.GELU(), nn.Dropout(m["dropout"]), nn.Linear(m["hidden"], outputs))
        else:
            self.head = nn.Linear(width, outputs)

    def train(self, mode=True):
        super().train(mode)
        if self.tune == "frozen":
            self.backbone.eval()
        return self

    def features(self, frames):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.tune != "frozen"):
            token, patches = self.backbone(frames)
        parts, maps = [token] if self.use_global else [], None
        if self.K:
            pooled, maps = self.cross(self.queries.expand(len(frames), -1, -1), patches)
            if self.relation is not None:
                pooled = pooled + self.relation(pooled, pooled)[0]
            parts.append(pooled.flatten(1))
        return torch.cat(parts, 1), maps

    def forward(self, frames, owner=None, count=None):
        feats, maps = self.features(frames)
        if owner is not None and count != len(frames):
            total = feats.new_zeros(count, feats.shape[1]).index_add_(0, owner, feats)
            size = torch.bincount(owner, minlength=count).to(feats.dtype)
            feats = total / size[:, None]
        return self.head(feats), maps


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    return total, sum(p.numel() for p in model.parameters() if p.requires_grad)
