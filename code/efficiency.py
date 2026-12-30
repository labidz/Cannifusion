import time

import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from common import Labels, Layout, load_config, merge, parser, read_json, read_manifest, set_seed
from data import build_loader
from grid import load_methods
from losses import objective
from models import EmotionModel, count_parameters


def latency(model, img, device, iterations):
    model.eval().to(device)
    x = torch.randn(1, 3, img, img, device=device)
    times = []
    with torch.no_grad():
        for i in range(iterations + 5):
            if device.type == "cuda":
                torch.cuda.synchronize()
            begin = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= 5:
                times.append(1000 * (time.perf_counter() - begin))
    return float(np.median(times))


def macs(model, img):
    model.eval().cpu()
    counter = FlopCounterMode(display=False)
    with sdpa_kernel(SDPBackend.MATH), counter, torch.no_grad():
        model(torch.randn(1, 3, img, img))
    return counter.get_total_flops() / 2e9


def training_cost(cfg, layout, labels, manifests, space, device, steps):
    set_seed(cfg["grid"]["seed"])
    table = pd.concat([read_manifest(layout.manifests / m) for m in manifests], ignore_index=True)
    train = table[table["split"] == "train"].reset_index(drop=True)
    model = EmotionModel(cfg, labels.size(space)).to(device)
    loader = build_loader(train, cfg, layout, labels, space, (model.backbone.mean, model.backbone.std), True, cfg["grid"]["seed"])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["train"]["lr"])
    amp = cfg["train"]["amp"] and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    begin, done = time.time(), 0
    while done < steps:
        for frames, owner, target, _ in loader:
            target = target.to(device)
            with torch.autocast(device.type, torch.float16, enabled=amp):
                logits, maps = model(frames.to(device), owner.to(device), len(target))
            loss = objective(logits, maps, target, cfg["loss"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            done += 1
            if done >= steps:
                break
    per_step = (time.time() - begin) / done
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else np.nan
    return per_step, per_step * len(loader) * cfg["train"]["epochs"] / 3600, peak


def logged(layout, prefix, field, scale=1.0):
    values = [read_json(p)[field] for p in layout.logs.glob(f"{prefix}*.json")]
    values = [v for v in values if v is not None]
    return float(np.mean(values)) * scale if values else np.nan


def main():
    args = parser().parse_args()
    cfg = load_config(args.config)
    layout, labels, methods = Layout(cfg), Labels(cfg["datasets"]), load_methods()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in ("dinov2_ft", "single_query", "canifusion"):
        settings = merge(cfg, methods[name])
        model = EmotionModel(settings, labels.joint_size)
        total, trainable = count_parameters(model)
        img, repeats = cfg["train"]["img"], cfg["efficiency"]["latency_iters"]
        row = {"method": name, "parameters_m": total / 1e6, "trainable_m": trainable / 1e6, "trainable_pct": 100 * trainable / total, "gmacs": macs(model, img), "cpu_ms": latency(model, img, torch.device("cpu"), repeats)}
        row["gpu_ms"] = latency(model, img, device, repeats) if device.type == "cuda" else np.nan
        del model
        step, hours, peak = training_cost(settings, layout, labels, [f"folds/{d}_fold1.csv" for d in cfg["datasets"]], "joint", device, cfg["efficiency"]["steps"])
        row.update(joint_step_s=step, joint_hours_all_epochs=hours, joint_peak_gb=peak)
        row["logged_joint_hours"] = logged(layout, f"B_{name}_fold", "train_seconds", 1 / 3600)
        row["logged_joint_peak_gb"] = logged(layout, f"B_{name}_fold", "peak_memory_gb")
        row["logged_lodo_hours"] = logged(layout, f"C_{name}_", "train_seconds", 1 / 3600)
        row["logged_lodo_peak_gb"] = logged(layout, f"C_{name}_", "peak_memory_gb")
        row["backbone"] = cfg["model"]["force_backbone"] or cfg["model"]["backbone"]
        row["device"] = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
        rows.append(row)
    frame = pd.DataFrame(rows).round(4)
    frame.to_csv(layout.results / "efficiency.csv", index=False)
    print(frame.T.to_string())


if __name__ == "__main__":
    main()
