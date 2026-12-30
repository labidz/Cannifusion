import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".mts", ".wmv"}
MANIFEST_COLUMNS = ["sample_id", "dataset", "label", "unified", "dog", "cluster", "split", "synthetic"]


def merge(base, extra):
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def read_yaml(path):
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


def load_config(path):
    path = Path(path)
    if not path.exists():
        path = ROOT / path
    return merge(read_yaml(ROOT / "configs" / "base.yaml"), read_yaml(path))


def parser(**kwargs):
    p = argparse.ArgumentParser(**kwargs)
    p.add_argument("--config", default="configs/sample.yaml")
    return p


class Layout:
    def __init__(self, cfg):
        self.work = ROOT / cfg["work"]
        self.raw = ROOT / cfg["raw"]
        self.cache = self.work / "cache"
        self.frames = self.cache / "frames"
        self.manifests = self.work / "manifests"
        self.logs = self.work / "logs"
        self.predictions = self.work / "predictions"
        self.results = self.work / "results"
        self.checkpoints = self.work / "checkpoints"
        self.sweeps = self.work / "sweeps"
        for folder in (self.cache, self.manifests, self.logs, self.predictions, self.results, self.sweeps / "logs"):
            folder.mkdir(parents=True, exist_ok=True)


class Labels:
    def __init__(self, datasets):
        self.datasets = list(datasets)
        self.native = read_yaml(ROOT / "label_maps" / "native.yaml")
        unified = read_yaml(ROOT / "label_maps" / "unified.yaml")
        self.unified_classes = unified["classes"]
        self.unified_map = unified["map"]
        self.offset = {}
        total = 0
        for ds in self.datasets:
            self.offset[ds] = total
            total += len(self.native[ds]["classes"])
        self.joint_size = total

    def resolve(self, ds, name):
        key = name.strip().lower().replace(" ", "_").replace("-", "_")
        key = self.native[ds]["aliases"].get(key, key)
        return key if key in self.native[ds]["classes"] else None

    def to_unified(self, ds, label):
        return self.unified_map[ds][label]

    def unified_available(self, ds):
        present = {u for u in self.unified_map[ds].values() if u}
        return [c for c in self.unified_classes if c in present]

    def size(self, space, ds=None):
        if space == "single":
            return len(self.native[ds]["classes"])
        return self.joint_size if space == "joint" else len(self.unified_classes)

    def target(self, space, ds, label):
        if space == "unified":
            return self.unified_classes.index(self.to_unified(ds, label))
        index = self.native[ds]["classes"].index(label)
        return index + (self.offset[ds] if space == "joint" else 0)

    def allowed(self, space, ds, source=None):
        if space == "unified":
            names = self.unified_available(ds)
            if source:
                shared = set(self.unified_available(source))
                names = [n for n in names if n in shared]
            return [self.unified_classes.index(n) for n in names], names
        names = self.native[ds]["classes"]
        start = self.offset[ds] if space == "joint" else 0
        return [start + i for i in range(len(names))], names


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_manifest(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"dog": str, "unified": str})
