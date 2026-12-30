import math

import torch
import torch.nn.functional as F


def symmetric_cross_entropy(logits, target, alpha, beta, clip):
    forward = F.cross_entropy(logits, target)
    probability = logits.softmax(-1).gather(1, target[:, None]).squeeze(1)
    reverse = -math.log(clip) * (1 - probability).mean()
    return alpha * forward + beta * reverse


def query_diversity(maps):
    if maps is None or maps.shape[1] < 2:
        return None
    unit = F.normalize(maps.float(), dim=-1)
    gram = unit @ unit.transpose(1, 2)
    k = gram.shape[1]
    upper = torch.triu(torch.ones(k, k, dtype=torch.bool, device=gram.device), 1)
    return gram[:, upper].mean()


def objective(logits, maps, target, cfg):
    logits = logits.float()
    loss = F.cross_entropy(logits, target, label_smoothing=cfg["smoothing"])
    if cfg["beta"]:
        loss = loss + cfg["beta"] * symmetric_cross_entropy(logits, target, cfg["sce_alpha"], cfg["sce_beta"], cfg["sce_clip"])
    if cfg["lam"]:
        diversity = query_diversity(maps)
        if diversity is not None:
            loss = loss + cfg["lam"] * diversity
    return loss
