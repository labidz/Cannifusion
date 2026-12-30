import re
import warnings
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from common import IMAGE_EXT, MANIFEST_COLUMNS, ROOT, VIDEO_EXT, Labels, Layout, load_config, parser

BITS = np.array([bin(i).count("1") for i in range(1 << 16)], np.uint8)


class Union:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def groups(self):
        return [self.find(i) for i in range(len(self.parent))]


def index_raw(cfg, layout, labels):
    rows, skipped = [], {}
    pattern = re.compile(cfg["clean"]["dog_regex"])
    for ds in labels.datasets:
        base = layout.raw / ds
        if not base.exists():
            raise SystemExit(f"missing {base}")
        synthetic = int((base / "SYNTHETIC").exists())
        wanted = VIDEO_EXT if ds == "BRE" else IMAGE_EXT
        dogs = {}
        if (base / "dogs.csv").exists():
            table = pd.read_csv(base / "dogs.csv", dtype=str)
            dogs = dict(zip(table["path"], table["dog"]))
        for path in sorted(p for p in base.rglob("*") if p.suffix.lower() in wanted):
            relative = path.relative_to(base)
            label = next((x for x in (labels.resolve(ds, part) for part in reversed(relative.parts[:-1])) if x), None)
            if label is None:
                skipped[ds] = skipped.get(ds, 0) + 1
                continue
            dog = ""
            if ds == "BRE":
                match = pattern.match(path.stem)
                dog = dogs.get(relative.as_posix()) or (match.group(1) if match else path.stem)
            rows.append([f"{ds}/{relative.as_posix()}", ds, label, labels.to_unified(ds, label) or "", dog, synthetic])
    if skipped:
        print("files without a known label folder:", skipped)
    return pd.DataFrame(rows, columns=["sample_id", "dataset", "label", "unified", "dog", "synthetic"])


def frame_paths(layout, sample_id, count):
    folder = layout.frames / Path(sample_id).with_suffix("")
    return [folder / f"{i}.jpg" for i in range(count)]


def extract_frames(video, targets):
    if all(t.exists() for t in targets):
        return True
    capture = cv2.VideoCapture(str(video))
    total = 0
    while capture.grab():
        total += 1
    capture.release()
    if total == 0:
        return False
    wanted = np.linspace(0, total - 1, len(targets)).round().astype(int)
    capture = cv2.VideoCapture(str(video))
    targets[0].parent.mkdir(parents=True, exist_ok=True)
    for position in range(total):
        if not capture.grab():
            break
        hits = np.flatnonzero(wanted == position)
        if len(hits):
            _, frame = capture.retrieve()
            for hit in hits:
                cv2.imwrite(str(targets[hit]), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    capture.release()
    return all(t.exists() for t in targets)


def sample_files(cfg, layout, row):
    if row.dataset == "BRE":
        return frame_paths(layout, row.sample_id, cfg["train"]["frames"])
    return [layout.raw / row.sample_id]


def hash_samples(cfg, layout, table):
    store = layout.cache / "hashes.csv"
    known = {}
    if store.exists():
        cached = pd.read_csv(store, dtype=str, keep_default_na=False)
        known = dict(zip(cached["sample_id"], cached["hashes"]))
    out = []
    for row in table.itertuples():
        if row.sample_id not in known:
            values = []
            try:
                if row.dataset == "BRE" and not extract_frames(layout.raw / row.sample_id, sample_files(cfg, layout, row)):
                    raise OSError(row.sample_id)
                for path in sample_files(cfg, layout, row):
                    with Image.open(path) as image:
                        values.append(str(imagehash.phash(image.convert("RGB"))))
            except (OSError, ValueError):
                values = []
            known[row.sample_id] = " ".join(values)
        out.append(known[row.sample_id])
    pd.DataFrame({"sample_id": table["sample_id"], "hashes": out}).to_csv(store, index=False)
    return out


def near_pairs(table, hashes, limit):
    owner, position, values = [], [], []
    for i, text in enumerate(hashes):
        for j, value in enumerate(text.split()):
            owner.append(i)
            position.append(j)
            values.append(int(value, 16))
    owner, position = np.array(owner), np.array(position)
    codes = np.array(values, np.uint64)
    parts = [((codes >> np.uint64(16 * k)) & np.uint64(0xFFFF)).astype(np.uint16) for k in range(4)]
    video = (table["dataset"] == "BRE").to_numpy()
    lengths = np.array([len(t.split()) for t in hashes])
    direct, aligned = set(), {}
    for start in range(0, len(codes), 1024):
        stop = min(start + 1024, len(codes))
        distance = sum(BITS[p[start:stop, None] ^ p[None, start:]] for p in parts)
        a, b = np.nonzero(distance <= limit)
        a, b = a + start, b + start
        keep = (a < b) & (owner[a] != owner[b])
        for x, y in zip(a[keep], b[keep]):
            i, j = int(owner[x]), int(owner[y])
            if video[i] and video[j]:
                if position[x] == position[y]:
                    key = (min(i, j), max(i, j))
                    aligned[key] = aligned.get(key, 0) + 1
            else:
                direct.add((min(i, j), max(i, j)))
    direct |= {key for key, hits in aligned.items() if hits == lengths[key[0]]}
    return sorted(direct)


def detect(cfg, layout, table):
    store = layout.cache / "detections.csv"
    parts = []
    for ds, group in table.groupby("dataset", sort=False):
        sidecar = layout.raw / ds / "detections.csv"
        if group["synthetic"].iloc[0]:
            parts.append(pd.read_csv(sidecar))
    real = table[table["synthetic"] == 0]
    if len(real) and cfg["clean"]["yolo"]:
        cached = pd.read_csv(store) if store.exists() else pd.DataFrame(columns=["sample_id", "dogs", "conf", "area"])
        todo = real[~real["sample_id"].isin(cached["sample_id"])]
        if len(todo):
            from ultralytics import YOLO

            model = YOLO(cfg["clean"]["yolo"])
            rows = []
            for row in todo.itertuples():
                dogs, conf, area = 0, 0.0, 0.0
                for path in sample_files(cfg, layout, row):
                    result = model.predict(str(path), conf=cfg["clean"]["conf"], classes=[16], verbose=False)[0]
                    if len(result.boxes):
                        dogs = max(dogs, len(result.boxes))
                        conf = max(conf, float(result.boxes.conf.max()))
                        size = result.boxes.xywhn[:, 2] * result.boxes.xywhn[:, 3]
                        area = max(area, float(size.max()))
                rows.append([row.sample_id, dogs, round(conf, 4), round(area, 4)])
            fresh = pd.DataFrame(rows, columns=["sample_id", "dogs", "conf", "area"])
            cached = fresh if cached.empty else pd.concat([cached, fresh])
            cached.to_csv(store, index=False)
        parts.append(cached)
    if not parts:
        return pd.DataFrame(columns=["sample_id", "dogs", "conf", "area"])
    return pd.concat(parts).drop_duplicates("sample_id")


def clean(cfg, table, hashes, pairs, detections):
    rule = cfg["clean"]
    info = detections.set_index("sample_id")
    reason, twin, flagged = [""] * len(table), [""] * len(table), [""] * len(table)
    for i, row in enumerate(table.itertuples()):
        if not hashes[i]:
            reason[i] = "unreadable"
        elif row.sample_id in info.index:
            found = info.loc[row.sample_id]
            if found["dogs"] == 0 or found["conf"] < rule["conf"]:
                flagged[i] = "non_dog"
            elif found["area"] < rule["min_box"]:
                flagged[i] = "unusable"
            if row.synthetic or row.dataset in rule["auto_drop"]:
                reason[i] = flagged[i]
    if rule["manual_review"]:
        review = pd.read_csv(ROOT / rule["manual_review"]).set_index("sample_id")
        for i, sample in enumerate(table["sample_id"]):
            if sample in review.index:
                choice = review.loc[sample]
                reason[i] = "" if choice["decision"] == "keep" else str(choice["reason"])
    datasets = table["dataset"].tolist()
    earlier = {}
    for a, b in pairs:
        if datasets[a] == datasets[b]:
            earlier.setdefault(b, []).append(a)
    for i in range(len(table)):
        if reason[i]:
            continue
        match = next((j for j in earlier.get(i, []) if not reason[j]), None)
        if match is not None:
            reason[i], twin[i] = "duplicate", table["sample_id"].iloc[match]
    out = table.assign(reason=reason, duplicate_of=twin, flagged=flagged)
    label = dict(zip(table["sample_id"], table["label"]))
    out["duplicate_label"] = [label.get(x, "") for x in twin]
    out = out.merge(detections, on="sample_id", how="left")
    return out


def holdout(table, group, folds, seed):
    strata = table["dataset"] + "|" + table["label"]
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [table.index[test] for _, test in splitter.split(table, strata, group.loc[table.index])]


def with_validation(cfg, table, group):
    folds = int(round(1 / cfg["split"]["val"]))
    split = pd.Series("train", index=table.index)
    split.loc[holdout(table, group, folds, cfg["split"]["seed"])[0]] = "val"
    return split


def save(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    order = {"train": 0, "val": 1, "test": 2}
    table = table.assign(rank=table["split"].map(order)).sort_values(["rank", "dataset", "sample_id"])
    table[MANIFEST_COLUMNS].to_csv(path, index=False)
    return table


def original_split(cfg, kept):
    ratio, seed = cfg["split"], cfg["split"]["seed"]
    parts = []
    for _, group in kept.groupby("dataset", sort=False):
        rest, test = train_test_split(group, test_size=ratio["test"], stratify=group["label"], random_state=seed)
        share = ratio["val"] / (ratio["train"] + ratio["val"])
        train, val = train_test_split(rest, test_size=share, stratify=rest["label"], random_state=seed)
        parts += [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    return pd.concat(parts)


def leakage(name, target, table, links):
    train = set(table.index[table["split"] == "train"])
    test = table.index[(table["split"] == "test") & (table["dataset"] == target)]
    hit = sum(1 for i in test if links.get(i, set()) & train)
    dogs = set(table.loc[list(train), "dog"]) - {""}
    shared = table.loc[test, "dog"].isin(dogs).sum()
    return [name, target, len(train), len(test), hit, round(100 * hit / max(len(test), 1), 2), int(shared)]


def main():
    args = parser().parse_args()
    cfg = load_config(args.config)
    layout, labels = Layout(cfg), Labels(cfg["datasets"])
    raw = index_raw(cfg, layout, labels)
    hashes = hash_samples(cfg, layout, raw)
    pairs = near_pairs(raw, hashes, cfg["clean"]["hamming"])
    checked = clean(cfg, raw, hashes, pairs, detect(cfg, layout, raw))
    queue = checked[(checked["flagged"] != "") & (checked["synthetic"] == 0)]
    queue = queue.assign(decision=["drop" if r else "keep" for r in queue["reason"]], reason=queue["flagged"])
    if len(queue):
        queue[["sample_id", "decision", "reason", "conf", "area"]].to_csv(layout.manifests / "review_queue.csv", index=False)
    removed = checked[checked["reason"] != ""]
    columns = ["sample_id", "dataset", "label", "reason", "duplicate_of", "duplicate_label", "dogs", "conf", "area", "synthetic"]
    removed[columns].to_csv(layout.manifests / "removed.csv", index=False)

    kept = raw[(checked["reason"] == "").to_numpy()].copy()
    alive = set(kept.index)
    pairs = [(a, b) for a, b in pairs if a in alive and b in alive]
    links = {}
    for a, b in pairs:
        links.setdefault(a, set()).add(b)
        links.setdefault(b, set()).add(a)
    near = Union(len(raw))
    for a, b in pairs:
        near.join(a, b)
    blocks = Union(len(raw))
    for a, b in pairs:
        blocks.join(a, b)
    first = {}
    for i, dog in kept.loc[kept["dog"] != "", "dog"].items():
        blocks.join(first.setdefault(dog, i), i)
    kept["cluster"] = pd.Series(near.groups()).loc[kept.index]
    group = pd.Series(blocks.groups()).loc[kept.index]
    sizes = kept.groupby("cluster")["sample_id"].transform("size")
    span = kept.groupby("cluster")["dataset"].transform("nunique")
    clusters = kept.assign(size=sizes, datasets=span)[sizes > 1].sort_values(["cluster", "dataset", "sample_id"])
    clusters[["cluster", "sample_id", "dataset", "label", "size", "datasets", "synthetic"]].to_csv(layout.manifests / "duplicates.csv", index=False)

    counts = []
    for ds in labels.datasets:
        part = checked[checked["dataset"] == ds]
        reasons = part["reason"].value_counts()
        counts.append([ds, len(labels.native[ds]["classes"]), len(part), int((part["reason"] == "").sum()), *[int(reasons.get(r, 0)) for r in ("non_dog", "unusable", "duplicate", "unreadable")], int(((part["reason"] == "duplicate") & (part["label"] != part["duplicate_label"])).sum()), int(part["synthetic"].max())])
    pd.DataFrame(counts, columns=["dataset", "classes", "raw", "cleaned", "non_dog", "unusable", "duplicate", "unreadable", "conflicting_duplicates", "synthetic"]).to_csv(layout.results / "table1.csv", index=False)

    audit = []
    original = original_split(cfg, kept)
    for ds in labels.datasets:
        save(original[original["dataset"] == ds], layout.manifests / "original" / f"{ds}.csv")
        audit.append(leakage("original", ds, original, links))

    for number, test in enumerate(holdout(kept, group, cfg["split"]["folds"], cfg["split"]["seed"]), 1):
        table = kept.assign(split="test")
        rest = kept.drop(index=test)
        table.loc[rest.index, "split"] = with_validation(cfg, rest, group)
        for ds in labels.datasets:
            save(table[table["dataset"] == ds], layout.manifests / "folds" / f"{ds}_fold{number}.csv")
            audit.append(leakage(f"fold{number}", ds, table, links))

    usable = kept[kept["unified"] != ""]
    for ds in labels.datasets:
        target = usable[usable["dataset"] == ds].assign(split="test")
        blocked = set(kept.loc[kept["dataset"] == ds, "cluster"])
        for folder, strict in (("lodo", True), ("lodo_original", False)):
            source = usable[usable["dataset"] != ds]
            if source.empty:
                continue
            if strict:
                source = source[~source["cluster"].isin(blocked)]
                source = source.assign(split=with_validation(cfg, source, group))
            else:
                strata = source["dataset"] + "|" + source["label"]
                _, val = train_test_split(source.index, test_size=cfg["split"]["val"], stratify=strata, random_state=cfg["split"]["seed"])
                source = source.assign(split="train")
                source.loc[val, "split"] = "val"
            table = pd.concat([source, target])
            save(table, layout.manifests / folder / f"{ds}.csv")
            audit.append(leakage(folder, ds, table, links))
        for other in labels.datasets:
            if other == ds:
                continue
            shared = set(labels.unified_available(ds)) & set(labels.unified_available(other))
            source = usable[(usable["dataset"] == other) & ~usable["cluster"].isin(blocked)]
            table = pd.concat([source.assign(split=with_validation(cfg, source, group)), target[target["unified"].isin(shared)]])
            save(table, layout.manifests / "transfer" / f"{other}_{ds}.csv")
            audit.append(leakage(f"transfer_{other}", ds, table, links))
    audit = pd.DataFrame(audit, columns=["protocol", "target", "train", "test", "leaked", "leaked_pct", "test_with_seen_dog"])
    audit.to_csv(layout.results / "leakage_audit.csv", index=False)
    print(pd.read_csv(layout.results / "table1.csv").to_string(index=False))
    print(audit[audit["protocol"].isin(["original", "lodo", "lodo_original"])].to_string(index=False))
    grouped = audit[audit["protocol"].str.startswith(("fold", "transfer"))]
    print("folds and transfer: leaked", int(grouped["leaked"].sum()), "seen dogs", int(grouped["test_with_seen_dog"].sum()))


if __name__ == "__main__":
    main()
