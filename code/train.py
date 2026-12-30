import math
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import Labels, Layout, digest, load_config, merge, parser, read_manifest, set_seed, write_json
from data import build_loader
from losses import objective
from models import EmotionModel, count_parameters


def learning_rate(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def predict(model, loader, table, labels, space, source, device, amp):
    model.eval()
    scores = []
    for frames, owner, target, _ in loader:
        with torch.autocast(device.type, torch.float16, enabled=amp):
            logits, _ = model(frames.to(device), owner.to(device), len(target))
        scores.append(logits.float().cpu())
    scores = torch.cat(scores)
    out = table[["sample_id", "dataset", "label", "unified", "synthetic"]].reset_index(drop=True)
    out["target"], out["pred"], out["confidence"] = "", "", 0.0
    for ds in out["dataset"].unique():
        rows = np.flatnonzero(out["dataset"] == ds)
        index, names = labels.allowed(space, ds, source)
        probability = scores[rows][:, index].softmax(-1)
        confidence, best = probability.max(-1)
        out.loc[rows, "pred"] = [names[i] for i in best.tolist()]
        out.loc[rows, "confidence"] = confidence.numpy().round(5)
        out.loc[rows, "target"] = out.loc[rows, "unified" if space == "unified" else "label"]
    return out


def score(predictions, labels, space, source=None):
    result = {}
    for ds, part in predictions.groupby("dataset", sort=False):
        names = labels.allowed(space, ds, source)[1]
        result[ds] = {
            "macro_f1": 100 * f1_score(part["target"], part["pred"], labels=names, average="macro", zero_division=0),
            "accuracy": 100 * accuracy_score(part["target"], part["pred"]),
            "n": len(part),
            "classes": names,
            "confusion": confusion_matrix(part["target"], part["pred"], labels=names).tolist(),
        }
    return result


def mean_f1(scores):
    return float(np.mean([v["macro_f1"] for v in scores.values()]))


def run(cfg, spec, log_path, evaluate=True):
    layout, labels = Layout(cfg), Labels(cfg["datasets"])
    set_seed(spec["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    paths = [layout.manifests / name for name in spec["manifests"]]
    table = pd.concat([read_manifest(p) for p in paths], ignore_index=True)
    train = table[table["split"] == "train"].reset_index(drop=True)
    val = table[table["split"] == "val"].reset_index(drop=True)
    space, source = spec["space"], spec.get("source")
    outputs = labels.size(space, spec.get("dataset"))

    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = EmotionModel(cfg, outputs).to(device)
    stats = (model.backbone.mean, model.backbone.std)
    train_loader = build_loader(train, cfg, layout, labels, space, stats, True, spec["seed"], spec.get("batch"))
    val_loader = build_loader(val, cfg, layout, labels, space, stats, False)
    total, trainable = count_parameters(model)
    parameters = [p for p in model.parameters() if p.requires_grad]
    settings = cfg["train"]
    optimizer = torch.optim.AdamW(parameters, lr=settings["lr"], weight_decay=settings["weight_decay"])
    steps = len(train_loader)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: learning_rate(s, settings["warmup"] * steps, settings["epochs"] * steps))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    names = {n for n, p in model.named_parameters() if p.requires_grad} | {n for n, _ in model.named_buffers()}
    best, best_epoch, best_state, history = -1.0, -1, None, []
    for epoch in range(settings["epochs"]):
        model.train()
        running, seen = 0.0, 0
        for frames, owner, target, _ in train_loader:
            frames, owner, target = frames.to(device), owner.to(device), target.to(device)
            with torch.autocast(device.type, torch.float16, enabled=amp):
                logits, maps = model(frames, owner, len(target))
            loss = objective(logits, maps, target, cfg["loss"])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            running += loss.item() * len(target)
            seen += len(target)
        scores = score(predict(model, val_loader, val, labels, space, source, device, amp), labels, space, source)
        current = mean_f1(scores)
        history.append({"epoch": epoch + 1, "loss": running / seen, "val_f1": current, "lr": optimizer.param_groups[0]["lr"], "val": {k: v["macro_f1"] for k, v in scores.items()}})
        if current > best:
            best, best_epoch = current, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}
        elif epoch + 1 - best_epoch >= settings["patience"]:
            break
    seconds = time.time() - started
    model.load_state_dict(best_state, strict=False)

    record = {
        "run_id": spec["id"],
        "spec": spec,
        "model": cfg["model"],
        "loss": cfg["loss"],
        "train": settings,
        "manifest_sha256": {n: digest(p) for n, p in zip(spec["manifests"], paths)},
        "synthetic_datasets": sorted(table.loc[table["synthetic"] == 1, "dataset"].unique().tolist()),
        "n_train": len(train),
        "n_val": len(val),
        "parameters": total,
        "trainable": trainable,
        "best_epoch": best_epoch,
        "val_f1": best,
        "history": history,
        "train_seconds": seconds,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else platform.processor() or "cpu",
        "torch": torch.__version__,
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if evaluate:
        test = table[table["split"] == "test"].reset_index(drop=True)
        loader = build_loader(test, cfg, layout, labels, space, stats, False)
        predictions = predict(model, loader, test, labels, space, source, device, amp)
        layout.predictions.mkdir(exist_ok=True)
        predictions.to_csv(layout.predictions / f"{spec['id']}.csv", index=False)
        record["test"] = score(predictions, labels, space, source)
        record["test_mean_f1"] = mean_f1(record["test"])
    if spec.get("checkpoint"):
        layout.checkpoints.mkdir(exist_ok=True)
        torch.save(best_state, layout.checkpoints / f"{spec['id']}.pt")
    write_json(log_path, record)
    return record


def main():
    from grid import build_runs

    p = parser()
    p.add_argument("--run", required=True)
    args = p.parse_args()
    cfg = load_config(args.config)
    spec = next(r for r in build_runs(cfg) if r["id"] == args.run)
    record = run(merge(cfg, spec["overrides"]), spec, Layout(cfg).logs / f"{spec['id']}.json")
    print(record["run_id"], round(record["val_f1"], 2), {k: round(v["macro_f1"], 2) for k, v in record["test"].items()})


if __name__ == "__main__":
    main()
