import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, Labels, Layout, load_config, parser, read_json
from grid import ABLATIONS, CONTROLLED, EXTRA, REFERENCE

ALL = ["KDE", "DFE", "PAN", "BRE", "POS"]


class Runs:
    def __init__(self, layout):
        self.data = {p.stem: read_json(p) for p in sorted(layout.logs.glob("*.json"))}
        self.synthetic = set()
        for record in self.data.values():
            self.synthetic |= set(record["synthetic_datasets"])

    def f1(self, name, ds):
        record = self.data.get(name)
        return record["test"][ds]["macro_f1"] if record and ds in record["test"] else np.nan


def summary(values):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if not len(values):
        return np.nan, np.nan, 0
    return values.mean(), values.std(ddof=1) if len(values) > 1 else np.nan, len(values)


def grid_rows(datasets, repeats, lookup):
    values = np.array([[lookup(d, r) for d in datasets] for r in repeats], float)
    return values, np.array([row.mean() if not np.isnan(row).any() else np.nan for row in values])


def record_row(datasets, values, means):
    row = {}
    for i, d in enumerate(datasets):
        row[d], row[f"{d}_sd"], _ = summary(values[:, i])
    row["mean"], row["mean_sd"], row["n_runs"] = summary(means)
    return row


def corrected_t(difference, ratio):
    d = difference[~np.isnan(difference)]
    k = len(d)
    if k < 2 or np.isclose(d.std(ddof=1), 0):
        return dict.fromkeys(("mean", "t", "p", "low", "high", "ahead", "k"), np.nan) | {"k": k}
    error = math.sqrt((1 / k + ratio) * d.var(ddof=1))
    t = d.mean() / error
    half = stats.t.ppf(0.975, k - 1) * error
    return {"mean": d.mean(), "t": t, "p": 2 * stats.t.sf(abs(t), k - 1), "low": d.mean() - half, "high": d.mean() + half, "ahead": int((d > 0).sum()), "k": k}


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    args = parser().parse_args()
    cfg = load_config(args.config)
    layout, labels = Layout(cfg), Labels(cfg["datasets"])
    datasets, seed, seeds = cfg["datasets"], cfg["grid"]["seed"], cfg["grid"]["seeds"]
    folds = range(1, cfg["split"]["folds"] + 1)
    runs = Runs(layout)
    flag = " ".join(d for d in datasets if d in runs.synthetic)
    cells = []

    def write(name, rows):
        frame = pd.DataFrame(rows)
        frame["synthetic_datasets"] = flag
        frame.round(4).to_csv(layout.results / f"{name}.csv", index=False)
        return frame

    rows = []
    for backbone in REFERENCE:
        row = {"model": backbone}
        for kind in ("lp", "ft"):
            values = [runs.f1(f"R_{backbone}_{kind}_{d}", d) for d in datasets]
            for d, v in zip(datasets, values):
                row[f"{kind}_{d}"] = v
            row[f"{kind}_mean"] = np.mean(values)
        rows.append(row)
        cells.append(("table2", backbone, "LP", row["lp_mean"], ALL))
        cells += [("table2", backbone, d, row[f"ft_{d}"], [d]) for d in datasets]
        cells.append(("table2", backbone, "mean", row["ft_mean"], ALL))
    write("table2", rows)

    rows, means, per_dataset = [], {}, {}
    protocols = {
        "A": (folds, lambda m: lambda d, k: runs.f1(f"A_{m}_{d}_fold{k}", d)),
        "B": (folds, lambda m: lambda d, k: runs.f1(f"B_{m}_fold{k}", d)),
        "C": (seeds, lambda m: lambda d, s: runs.f1(f"C_{m}_{d}_seed{s}", d)),
    }
    for protocol, (repeats, lookup) in protocols.items():
        for method in [*CONTROLLED, "dinov2_ft_robust"]:
            values, average = grid_rows(datasets, repeats, lookup(method))
            row = {"protocol": protocol, "method": method, **record_row(datasets, values, average)}
            means[protocol, method], per_dataset[protocol, method] = average, values
            if row["n_runs"] == 0:
                continue
            rows.append(row)
            for d in datasets:
                cells.append(("table3", f"{protocol}:{method}", d, row[d], [d] if protocol == "A" else ALL))
            cells.append(("table3", f"{protocol}:{method}", "mean", row["mean"], ALL))
    write("table3", rows)

    rows = []
    for method, k, width in (("single_query", 1, 600), ("k1", 1, 668), ("k2", 2, 447), ("k4", 4, 269), ("canifusion", 6, 192), ("k8", 8, 149)):
        row = {"model": method, "K": k, "width": width}
        _, joint = grid_rows(datasets, folds, protocols["B"][1](method))
        _, lodo = grid_rows(datasets, seeds, protocols["C"][1](method))
        example = runs.data.get(f"B_{method}_fold1")
        row["trainable"] = example["trainable"] if example else np.nan
        row["joint"], row["joint_sd"], row["joint_runs"] = summary(joint)
        row["lodo"], row["lodo_sd"], row["lodo_runs"] = summary(lodo)
        rows.append(row)
        cells += [("table4", method, "joint", row["joint"], ALL), ("table4", method, "lodo", row["lodo"], ALL)]
    write("table4", rows)

    rows, base = [], None
    for method in [*ABLATIONS, *EXTRA]:
        values, average = grid_rows(datasets, seeds, lambda d, s: runs.f1(f"V_{method}_joint_seed{s}", d))
        _, lodo = grid_rows(datasets, seeds, lambda d, s: runs.f1(f"V_{method}_{d}_seed{s}", d))
        row = {"variant": method, **record_row(datasets, values, average)}
        base = row["mean"] if base is None else base
        row["delta"] = row["mean"] - base
        row["lodo"], row["lodo_sd"], row["lodo_runs"] = summary(lodo)
        if row["n_runs"] == 0 and row["lodo_runs"] == 0:
            continue
        rows.append(row)
        cells += [("table5", method, d, row[d], ALL) for d in [*datasets, "mean", "lodo"]]
    write("table5", rows)

    rows = []
    for source in datasets:
        row = {"train": source}
        for d in datasets:
            if d == source:
                row[d] = summary([runs.f1(f"A_canifusion_{d}_fold{k}", d) for k in folds])[0]
            else:
                row[d] = runs.f1(f"T_canifusion_{source}_{d}", d)
                chance = 100 / len(labels.allowed("unified", d, source)[0])
                row[f"{d}_above_chance"] = row[d] - chance
                cells.append(("fig3", source, d, row[d], [source, d]))
        rows.append(row)
    write("fig3", rows)

    ratio = cfg["split"]["test"] / ((1 - cfg["split"]["test"]) * (1 - cfg["split"]["val"]))
    rows = []
    for other in ("dinov2_ft", "dinov2_ft_robust", "single_query"):
        for protocol in ("A", "B"):
            difference = means[protocol, "canifusion"] - means[protocol, other]
            rows.append({"test": "corrected paired t", "protocol": protocol, "against": other, **corrected_t(difference, ratio)})
        gains = np.nanmean(per_dataset["C", "canifusion"], 0) - np.nanmean(per_dataset["C", other], 0) if other != "dinov2_ft_robust" else np.array([])
        gains = gains[~np.isnan(gains)]
        if len(gains) > 1:
            low, high = stats.t.interval(0.95, len(gains) - 1, gains.mean(), stats.sem(gains))
            sign = stats.binomtest(int((gains > 0).sum()), len(gains)).pvalue
            rows.append({"test": "t interval and sign test over datasets", "protocol": "C", "against": other, "mean": gains.mean(), "p": sign, "low": low, "high": high, "ahead": int((gains > 0).sum()), "k": len(gains)})
    write("stats", rows)

    rows = []
    for d in datasets:
        parts = []
        for s in seeds:
            path = layout.predictions / f"C_canifusion_{d}_seed{s}.csv"
            if path.exists():
                parts.append(pd.read_csv(path, keep_default_na=False))
        if not parts:
            continue
        merged = pd.concat(parts)
        overall = 100 * (merged["pred"] == "negative").mean()
        for label, group in merged[merged["unified"] == "negative"].groupby("label"):
            rows.append({"target": d, "native_label": label, "assigned_negative": 100 * (group["pred"] == "negative").mean(), "overall_negative_rate": overall, "chance": 100 / len(labels.unified_available(d)), "n_predictions": len(group)})
    write("negative_class", rows)

    if "BRE" in datasets and (layout.manifests / "lodo" / "BRE.csv").exists():
        table = pd.read_csv(layout.manifests / "lodo" / "BRE.csv", keep_default_na=False)
        truth = (table.loc[table["split"] == "test", "unified"] == "positive").to_numpy()
        rng = np.random.default_rng(seed)
        guess = rng.random((20000, len(truth))) < 0.5
        tp, tn = (guess & truth).sum(1), (~guess & ~truth).sum(1)
        fp, fn = (guess & ~truth).sum(1), (~guess & truth).sum(1)
        scores = 50 * (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fp + fn, 1))
        observed = summary([runs.f1(f"C_canifusion_BRE_seed{s}", "BRE") for s in seeds])[0]
        write("bre_chance", [{"videos": len(truth), "random_mean": scores.mean(), "random_sd": scores.std(), "observed": observed, "share_at_or_above_observed": float((scores >= observed).mean()) if not np.isnan(observed) else np.nan}])

    counts = pd.read_csv(layout.results / "table1.csv")
    for row in counts.itertuples():
        cells += [("table1", row.dataset, "raw", row.raw, [row.dataset]), ("table1", row.dataset, "cleaned", row.cleaned, [row.dataset])]
    real = set(counts.loc[counts["synthetic"] == 0, "dataset"])
    full_model = cfg["model"]["force_backbone"] is None and cfg["model"]["pretrained"]
    ours = pd.DataFrame([(t, r, c, v, int(set(need) <= real and (full_model or t == "table1"))) for t, r, c, v, need in cells], columns=["table", "row", "column", "reproduced", "comparable"])
    paper = pd.read_csv(ROOT / "configs" / "paper_reported.csv")
    merged = paper.merge(ours, on=["table", "row", "column"], how="left")
    merged["comparable"] = merged["comparable"].fillna(0).astype(int)
    merged["difference"] = np.where(merged["comparable"] == 1, merged["reproduced"] - merged["reported"], np.nan)
    merged.round(3).to_csv(layout.results / "comparison.csv", index=False)
    print(f"{len(runs.data)} runs; {int((merged['comparable'] & merged['reproduced'].notna()).sum())} of {len(merged)} paper values comparable; synthetic: {flag or 'none'}")


if __name__ == "__main__":
    main()
