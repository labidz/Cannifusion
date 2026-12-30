import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from build_manifests import sample_files
from common import Labels, Layout, load_config, merge, parser, read_manifest
from data import build_transform
from grid import build_runs
from models import EmotionModel

RUN = "V_canifusion_joint_seed42"


def view_box(box, width, height, resize, img):
    scale = resize / min(width, height)
    left = (round(width * scale) - img) / 2
    top = (round(height * scale) - img) / 2
    x0, y0, x1, y1 = box
    out = np.array([x0 * scale - left, y0 * scale - top, x1 * scale - left, y1 * scale - top])
    out = np.clip(out, 0, img)
    return out if out[2] - out[0] > 1 and out[3] - out[1] > 1 else None


def peak_box(weights, img, level):
    side = int(round(len(weights) ** 0.5))
    heat = cv2.resize(weights.reshape(side, side), (img, img), interpolation=cv2.INTER_LINEAR)
    mask = (heat >= level * heat.max()).astype(np.uint8)
    _, components = cv2.connectedComponents(mask)
    region = components == components[np.unravel_index(heat.argmax(), heat.shape)]
    ys, xs = np.nonzero(region)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def iou(a, b):
    wide = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    high = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = wide * high
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def random_box(rng, box, img):
    w, h = box[2] - box[0], box[3] - box[1]
    x, y = rng.uniform(0, max(img - w, 1e-6)), rng.uniform(0, max(img - h, 1e-6))
    return np.array([x, y, x + w, y + h])


def main():
    args = parser().parse_args()
    cfg = load_config(args.config)
    layout, labels = Layout(cfg), Labels(cfg["datasets"])
    checkpoint = layout.checkpoints / f"{RUN}.pt"
    if not checkpoint.exists():
        raise SystemExit(f"train {RUN} first")
    spec = next(r for r in build_runs(cfg) if r["id"] == RUN)
    settings = merge(cfg, spec["overrides"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmotionModel(settings, labels.joint_size)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=False)
    model.eval().to(device)
    transform = build_transform(cfg, model.backbone.mean, model.backbone.std, False)
    rng = np.random.default_rng(cfg["grid"]["seed"])
    img, resize, rule = cfg["train"]["img"], cfg["train"]["resize"], cfg["attention"]
    rows = []
    for ds in cfg["datasets"]:
        annotation = layout.raw / ds / "regions.csv"
        if not annotation.exists():
            print(f"{ds}: no regions.csv, skipped")
            continue
        regions = pd.read_csv(annotation)
        table = read_manifest(layout.manifests / "original" / f"{ds}.csv")
        table = table[(table["split"] == "test") & table["sample_id"].isin(regions["sample_id"])]
        table = table.sample(min(len(table), rule["per_dataset"]), random_state=cfg["grid"]["seed"])
        for row in table.itertuples():
            with Image.open(sample_files(cfg, layout, row)[0]) as handle:
                picture = handle.convert("RGB")
            with torch.no_grad():
                maps = model.features(transform(picture)[None].to(device))[1][0].float().cpu().numpy()
            boxes = [peak_box(m, img, rule["level"]) for m in maps]
            chance = [random_box(rng, b, img) for b in boxes]
            marked = regions[(regions["sample_id"] == row.sample_id) & (regions["frame"] == 0)]
            for mark in marked.itertuples():
                target = view_box((mark.x0, mark.y0, mark.x1, mark.y1), *picture.size, resize, img)
                if target is None:
                    continue
                rows.append([ds, row.sample_id, mark.region, int(max(iou(b, target) for b in boxes) >= rule["iou"]), int(max(iou(b, target) for b in chance) >= rule["iou"]), row.synthetic])
    if not rows:
        return
    frame = pd.DataFrame(rows, columns=["dataset", "sample_id", "region", "hit", "random_hit", "synthetic"])
    out = frame.groupby("region").agg(images=("sample_id", "nunique"), hit_rate=("hit", "mean"), random_box_rate=("random_hit", "mean"), synthetic=("synthetic", "max"))
    out[["hit_rate", "random_box_rate"]] *= 100
    out.round(2).to_csv(layout.results / "attention.csv")
    print(out.round(2).to_string())


if __name__ == "__main__":
    main()
