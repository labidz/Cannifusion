import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as fast_scan
except ImportError:
    fast_scan = None


def slow_scan(x, dt, A, B, C, D, bias):
    delta = F.softplus(dt + bias[None, :, None])
    decay = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    drive = torch.einsum("bdl,bnl,bdl->bdln", delta, B, x)
    state = x.new_zeros(x.shape[0], x.shape[1], A.shape[1])
    outputs = []
    for i in range(x.shape[2]):
        state = decay[:, :, i] * state + drive[:, :, i]
        outputs.append(torch.einsum("bdn,bn->bd", state, C[:, :, i]))
    return torch.stack(outputs, 2) + x * D[None, :, None]


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class BiMamba(nn.Module):
    def __init__(self, dim, state=16, conv=4, expand=2):
        super().__init__()
        inner = dim * expand
        self.state, self.rank = state, math.ceil(dim / 16)
        self.in_proj = nn.Linear(dim, inner * 2, bias=False)
        self.out_proj = nn.Linear(inner, dim, bias=False)
        for tag in ("", "_b"):
            setattr(self, f"conv1d{tag}", nn.Conv1d(inner, inner, conv, groups=inner, padding=conv - 1))
            setattr(self, f"x_proj{tag}", nn.Linear(inner, self.rank + state * 2, bias=False))
            setattr(self, f"dt_proj{tag}", nn.Linear(self.rank, inner))
            log = torch.log(torch.arange(1, state + 1, dtype=torch.float32)).repeat(inner, 1)
            setattr(self, "A_log" if not tag else "A_b_log", nn.Parameter(log))
            setattr(self, f"D{tag}", nn.Parameter(torch.ones(inner)))

    def scan(self, xz, tag):
        length = xz.shape[2]
        x, gate = xz.chunk(2, 1)
        x = F.silu(getattr(self, f"conv1d{tag}")(x)[..., :length])
        dt, B, C = getattr(self, f"x_proj{tag}")(x.transpose(1, 2)).split([self.rank, self.state, self.state], -1)
        project = getattr(self, f"dt_proj{tag}")
        dt = (dt @ project.weight.t()).transpose(1, 2)
        B, C = B.transpose(1, 2), C.transpose(1, 2)
        A = -torch.exp(getattr(self, "A_log" if not tag else "A_b_log").float())
        D = getattr(self, f"D{tag}").float()
        bias = project.bias.float()
        with torch.autocast(x.device.type, enabled=False):
            if fast_scan is not None and x.is_cuda:
                y = fast_scan(x.float(), dt.float(), A, B.float(), C.float(), D, z=None, delta_bias=bias, delta_softplus=True)
            else:
                y = slow_scan(x.float(), dt.float(), A, B.float(), C.float(), D, bias)
        return y * F.silu(gate)

    def forward(self, h):
        xz = self.in_proj(h).transpose(1, 2)
        y = self.scan(xz, "") + self.scan(xz.flip(-1), "_b").flip(-1)
        return self.out_proj(y.transpose(1, 2) / 2)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mixer = BiMamba(dim)
        self.norm = RMSNorm(dim)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class PatchEmbed(nn.Module):
    def __init__(self, dim, patch=16):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionMamba(nn.Module):
    def __init__(self, dim=384, depth=24, img=224):
        super().__init__()
        count = (img // 16) ** 2
        self.num_features = dim
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, count + 1, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.layers = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm_f = RMSNorm(dim)

    def forward(self, x):
        x = self.patch_embed(x)
        middle = x.shape[1] // 2
        token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([x[:, :middle], token, x[:, middle:]], 1) + self.pos_embed
        for layer in self.layers:
            x = checkpoint(layer, x, use_reentrant=False) if torch.is_grad_enabled() and fast_scan is None else layer(x)
        return self.norm_f(x)[:, middle]


def load_vim(repo, pretrained, img):
    model = VisionMamba(img=img)
    if pretrained:
        from huggingface_hub import hf_hub_download, list_repo_files

        files = sorted(f for f in list_repo_files(repo) if f.endswith(".pth"))
        name = next((f for f in files if "ft" not in f), files[0])
        state = torch.load(hf_hub_download(repo, name), map_location="cpu")
        state = state.get("model", state)
        state = {k: v for k, v in state.items() if not k.startswith("head.")}
        model.load_state_dict(state, strict=True)
    return model
