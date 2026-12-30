import csv
import shutil

import cv2
import numpy as np

from common import Labels, Layout, load_config, parser

SPEC = {
    "KDE": {"raw": 15921, "non_dog": 0.320, "small": 0.028, "dup": 0.019, "mix": [0.22, 0.30, 0.26, 0.22]},
    "DFE": {"raw": 4000, "non_dog": 0.015, "small": 0.020, "dup": 0.040},
    "PAN": {"raw": 2184, "non_dog": 0.005, "small": 0.008, "dup": 0.025},
    "BRE": {"raw": 248, "non_dog": 0.0, "small": 0.0, "dup": 0.048, "dogs": 29, "min": 116},
    "POS": {"raw": 400, "non_dog": 0.005, "small": 0.010, "dup": 0.035, "min": 80},
}
STYLE = {
    "KDE": {"tint": (1.0, 1.0, 1.0), "blur": 0, "noise": 8, "zoom": (0.75, 1.0)},
    "DFE": {"tint": (1.05, 1.0, 0.92), "blur": 1, "noise": 5, "zoom": (0.80, 1.05)},
    "PAN": {"tint": (0.95, 1.0, 1.08), "blur": 0, "noise": 12, "zoom": (0.65, 0.95)},
    "BRE": {"tint": (0.85, 0.85, 0.85), "blur": 2, "noise": 6, "zoom": (0.70, 0.90)},
    "POS": {"tint": (1.0, 1.05, 0.95), "blur": 0, "noise": 10, "zoom": (0.60, 0.80)},
}
LATENT = {
    "positive": (0.2, 0.9, 0.7, 0.8),
    "relaxed_neutral": (0.0, 0.3, 0.4, 0.2),
    "negative": (-0.8, 0.1, 0.5, -0.6),
    "aggressive": (0.7, 0.8, 0.9, 0.1),
    None: (0.4, 0.4, 0.6, 0.4),
}
CROSS_DUPLICATE = 0.04
LABEL_NOISE = 0.08
FRAMES = 24


def background(rng, size, style):
    coarse = rng.uniform(20, 235, (5, 5, 3)).astype(np.float32)
    canvas = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
    for _ in range(4):
        a, b = rng.integers(0, size, 2), rng.integers(0, size, 2)
        color = tuple(float(v) for v in rng.uniform(0, 255, 3))
        cv2.line(canvas, tuple(map(int, a)), tuple(map(int, b)), color, int(rng.integers(2, size // 8)))
    return canvas


def finish(rng, canvas, style):
    out = canvas * np.array(style["tint"], np.float32)
    if style["blur"]:
        out = cv2.GaussianBlur(out, (0, 0), style["blur"])
    out = out + rng.normal(0, style["noise"], out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def identity(rng):
    return {
        "fur": rng.uniform(40, 220, 3),
        "head": rng.uniform(0.85, 1.15),
        "ear": rng.uniform(0.8, 1.3),
        "muzzle": rng.uniform(0.8, 1.2),
    }


def draw_dog(rng, size, state, dog, style, scale=None, center=None):
    canvas = background(rng, size, style)
    zoom = scale if scale else rng.uniform(*style["zoom"])
    cx, cy = center if center else rng.uniform(0.42, 0.58, 2) * size
    unit = size * 0.24 * zoom
    ear, mouth, eye, tail = state
    fur = tuple(float(v) for v in dog["fur"])
    dark = tuple(float(v) * 0.6 for v in dog["fur"])
    boxes = {}

    def box(name, points):
        points = np.asarray(points, np.float32)
        low, high = np.clip(points.min(0), 0, size - 1), np.clip(points.max(0), 0, size - 1)
        boxes[name] = [float(low[0]), float(low[1]), float(high[0]), float(high[1])]

    body = (int(cx), int(cy + 1.35 * unit))
    axes = (int(1.0 * unit), int(0.8 * unit))
    cv2.ellipse(canvas, body, axes, 0, 0, 360, dark, -1)
    box("body", [(body[0] - axes[0], body[1] - axes[1]), (body[0] + axes[0], body[1] + axes[1])])
    angle = np.deg2rad(20 - 70 * tail)
    root = np.array([cx + 0.9 * unit, cy + 1.3 * unit])
    tip = root + unit * np.array([np.cos(angle), np.sin(angle)])
    cv2.line(canvas, tuple(map(int, root)), tuple(map(int, tip)), fur, max(2, int(0.18 * unit)))
    box("tail", [root, tip])
    head = (int(0.85 * unit * dog["head"]), int(0.8 * unit))
    cv2.ellipse(canvas, (int(cx), int(cy)), head, 0, 0, 360, fur, -1)
    ears = []
    for side in (-1, 1):
        base = np.array([cx + side * 0.6 * unit, cy - 0.5 * unit])
        theta = np.deg2rad(90 - side * (45 - 50 * ear))
        point = base + dog["ear"] * unit * 0.9 * np.array([np.cos(theta), -np.sin(theta)])
        wing = np.array([side * 0.32 * unit, 0.3 * unit])
        polygon = np.array([base - wing * [1, -0.2], base + wing, point], np.int32)
        cv2.fillPoly(canvas, [polygon], dark)
        ears.append(polygon)
    box("ears", np.concatenate(ears))
    eyes = []
    for side in (-1, 1):
        spot = np.array([cx + side * 0.33 * unit, cy - 0.12 * unit])
        height = max(1, int(0.16 * unit * max(0.1, eye)))
        cv2.ellipse(canvas, tuple(map(int, spot)), (max(1, int(0.12 * unit)), height), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(canvas, tuple(map(int, spot)), max(1, int(0.06 * unit)), (10, 10, 10), -1)
        eyes += [spot - 0.16 * unit, spot + 0.16 * unit]
    box("eyes", eyes)
    muzzle = np.array([cx, cy + 0.42 * unit])
    wide = 0.42 * unit * dog["muzzle"]
    cv2.ellipse(canvas, tuple(map(int, muzzle)), (int(wide), int(0.32 * unit)), 0, 0, 360, tuple(min(255.0, v * 1.2) for v in fur), -1)
    cv2.circle(canvas, (int(cx), int(muzzle[1] - 0.15 * unit)), max(1, int(0.1 * unit)), (15, 15, 15), -1)
    gape = max(1, int(0.24 * unit * max(0.05, mouth)))
    cv2.ellipse(canvas, (int(cx), int(muzzle[1] + 0.12 * unit)), (int(0.6 * wide), gape), 0, 0, 180, (60, 30, 140), -1)
    box("muzzle", [muzzle - [wide, 0.32 * unit], muzzle + [wide, 0.45 * unit]])
    box("head", [(cx - head[0], cy - head[1]), (cx + head[0], cy + head[1])])
    low = [min(b[0] for b in boxes.values()), min(b[1] for b in boxes.values())]
    high = [max(b[2] for b in boxes.values()), max(b[3] for b in boxes.values())]
    area = (high[0] - low[0]) * (high[1] - low[1]) / size ** 2
    return finish(rng, canvas, style), boxes, area


def duplicate(rng, image):
    size = image.shape[0]
    small = cv2.resize(image, (int(size * 0.9), int(size * 0.9)), interpolation=cv2.INTER_AREA)
    return np.clip(cv2.resize(small, (size, size)).astype(np.float32) * rng.uniform(0.95, 1.05), 0, 255).astype(np.uint8)


def state_for(rng, unified, spread=0.35):
    return tuple(float(v) for v in np.array(LATENT[unified]) + rng.normal(0, spread, 4))


def pick_label(rng, classes, index, total, mix):
    if mix:
        return classes[int(rng.choice(len(classes), p=mix))]
    return classes[index * len(classes) // total]


def write_video(path, frames):
    size = frames[0].shape[0]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (size, size))
    for frame in frames:
        writer.write(frame)
    writer.release()


def make_images(ds, base, count, size, labels, rng, pool):
    spec, style = SPEC[ds], STYLE[ds]
    classes = labels.native[ds]["classes"]
    detections, regions = [], []
    kept = {}
    for i in range(count):
        label = pick_label(rng, classes, i, count, spec.get("mix"))
        draw = rng.random()
        name = f"{label}/{ds.lower()}_{i:05d}.jpg"
        found, area, boxes, image = 1, 0.0, {}, None
        if draw < spec["non_dog"]:
            image, found = finish(rng, background(rng, size, style), style), 0
        elif draw < spec["non_dog"] + spec["small"]:
            dog = identity(rng)
            image, boxes, area = draw_dog(rng, size, state_for(rng, labels.to_unified(ds, label)), dog, style, 0.3)
        elif draw < spec["non_dog"] + spec["small"] + spec["dup"] and kept.get(label):
            source, boxes, area = kept[label][int(rng.integers(len(kept[label])))]
            image = duplicate(rng, source)
        else:
            unified = labels.to_unified(ds, label)
            shared = pool.get(unified, [])
            if shared and rng.random() < CROSS_DUPLICATE:
                source, boxes, area = shared[int(rng.integers(len(shared)))]
                image = duplicate(rng, source)
            else:
                seen = unified
                if rng.random() < LABEL_NOISE:
                    seen = labels.unified_classes[int(rng.integers(4))]
                image, boxes, area = draw_dog(rng, size, state_for(rng, seen), identity(rng), style)
            bank = kept.setdefault(label, [])
            if len(bank) < 60:
                bank.append((image, boxes, area))
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        sample = f"{ds}/{name}"
        detections.append([sample, found, 0.9 if found else 0.0, round(area, 4)])
        regions += [[sample, 0, key, *[round(v, 1) for v in value]] for key, value in boxes.items()]
    for label, bank in kept.items():
        pool.setdefault(labels.to_unified(ds, label), []).extend(bank[:20])
    return detections, regions


def make_videos(ds, base, count, size, labels, rng):
    spec, style = SPEC[ds], STYLE[ds]
    classes = labels.native[ds]["classes"]
    dogs = [identity(rng) for _ in range(spec["dogs"])]
    detections, regions, last = [], [], {}
    keys = np.unique(np.linspace(0, FRAMES - 1, 8).round().astype(int)).tolist()
    for i in range(count):
        dog, label = i % spec["dogs"], classes[(i // spec["dogs"]) % 2]
        name = f"{label}/dog{dog:02d}_{i:03d}.mp4"
        if rng.random() < spec["dup"] and (dog, label) in last:
            frames, tracks, area = last[(dog, label)]
            frames = [np.clip(f * 0.98, 0, 255).astype(np.uint8) for f in frames]
        else:
            base_state = np.array(state_for(rng, labels.to_unified(ds, label), 0.4))
            scale = rng.uniform(*style["zoom"])
            center = rng.uniform(0.42, 0.58, 2) * size
            scene = int(rng.integers(1 << 30))
            frames, tracks, area = [], [], 0.0
            for t in range(FRAMES):
                state = tuple(base_state + 0.15 * np.sin(2 * np.pi * (t / 12 + np.arange(4) / 4)))
                shift = size * 0.04 * np.array([np.sin(t / 4), np.cos(t / 5)])
                frame, boxes, area = draw_dog(np.random.default_rng(scene), size, state, dogs[dog], style, scale, tuple(center + shift))
                frames.append(frame)
                tracks.append(boxes)
            last[(dog, label)] = (frames, tracks, area)
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_video(path, frames)
        sample = f"{ds}/{name}"
        detections.append([sample, 1, 0.9, round(area, 4)])
        for position, t in enumerate(keys):
            regions += [[sample, position, key, *[round(v, 1) for v in value]] for key, value in tracks[t].items()]
    return detections, regions


def main():
    args = parser().parse_args()
    cfg = load_config(args.config)
    raw = Layout(cfg).raw
    labels = Labels(cfg["datasets"])
    spec = cfg["standin"]
    pool = {}
    for order, ds in enumerate(spec["datasets"]):
        base = raw / ds
        if base.exists() and any(base.iterdir()):
            if not (base / "SYNTHETIC").exists():
                print(f"{ds}: real files found, left untouched")
                continue
            shutil.rmtree(base)
        base.mkdir(parents=True)
        rng = np.random.default_rng(spec["seed"] * 100 + order)
        count = max(int(round(SPEC[ds]["raw"] * spec["scale"])), SPEC[ds].get("min", 100))
        count = min(count, SPEC[ds]["raw"])
        if ds == "BRE":
            detections, regions = make_videos(ds, base, count, spec["size"], labels, rng)
        else:
            detections, regions = make_images(ds, base, count, spec["size"], labels, rng, pool)
        with open(base / "detections.csv", "w", newline="") as handle:
            csv.writer(handle).writerows([["sample_id", "dogs", "conf", "area"], *detections])
        with open(base / "regions.csv", "w", newline="") as handle:
            csv.writer(handle).writerows([["sample_id", "frame", "region", "x0", "y0", "x1", "y1"], *regions])
        (base / "SYNTHETIC").write_text("procedurally drawn stand-in, not the published dataset\n")
        print(f"{ds}: {count} synthetic samples")


if __name__ == "__main__":
    main()
