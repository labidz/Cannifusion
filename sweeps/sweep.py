import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from common import Layout, load_config, merge, parser, read_json, read_yaml
from grid import load_methods
from train import run


def candidates(cfg, space):
    out = [({}, "centre", "")]
    for key, values in space.items():
        parent, leaf = key.split(".")
        for value in values:
            if float(value) != float(cfg[parent][leaf]):
                out.append(({parent: {leaf: value}}, key, value))
    return out


def summarise(cfg, layout, scopes, spaces, methods):
    rows, chosen = [], {}
    for scope in scopes:
        for method, space in spaces.items():
            tuned = merge(cfg, methods[method])
            table = {}
            for _, key, value in candidates(tuned, space):
                path = layout.sweeps / "logs" / f"S_{scope}_{method}_{key}_{value}.json"
                if path.exists():
                    table[(key, str(value))] = read_json(path)
            centre = table.get(("centre", ""))
            if centre is None:
                continue
            for key, values in space.items():
                parent, leaf = key.split(".")
                scores = []
                for value in values:
                    record = centre if float(value) == float(tuned[parent][leaf]) else table.get((key, str(value)))
                    if record:
                        scores.append((record["val_f1"], value, record))
                if not scores:
                    continue
                top = max(scores, key=lambda x: x[0])[1]
                for val, value, record in scores:
                    rows.append([scope, method, key, value, round(val, 4), record["best_epoch"], int(value == top), int(float(value) == float(tuned[parent][leaf])), record["run_id"], " ".join(record["synthetic_datasets"])])
                if len(scores) == len(values):
                    chosen.setdefault(scope, {}).setdefault(method, {}).setdefault(parent, {})[leaf] = top
    columns = ["scope", "method", "parameter", "value", "val_macro_f1", "best_epoch", "selected", "paper_setting", "run_id", "synthetic_datasets"]
    pd.DataFrame(rows, columns=columns).to_csv(layout.sweeps / "summary.csv", index=False)
    (layout.sweeps / "selected.yaml").write_text(yaml.safe_dump(chosen, sort_keys=False))


def main():
    p = parser()
    p.add_argument("--scopes", nargs="+", default=None)
    p.add_argument("--shard", default="0/1")
    args = p.parse_args()
    cfg = load_config(args.config)
    layout, methods = Layout(cfg), load_methods()
    spaces = read_yaml(ROOT / "sweeps" / "space.yaml")
    every = ["original", *cfg["datasets"]]
    jobs = []
    for scope in args.scopes or every:
        for method, space in spaces.items():
            tuned = merge(cfg, methods[method])
            for change, key, value in candidates(tuned, space):
                name = f"S_{scope}_{method}_{key}_{value}"
                spec = {"id": name, "method": method, "scope": scope, "change": change, "seed": cfg["grid"]["seed"]}
                if scope == "original":
                    spec.update(space="joint", manifests=[f"original/{d}.csv" for d in cfg["datasets"]])
                else:
                    spec.update(space="unified", manifests=[f"lodo/{scope}.csv"], dataset=scope)
                jobs.append((merge(tuned, change), spec))
    index, count = map(int, args.shard.split("/"))
    for n, (settings, spec) in enumerate(jobs[index::count], 1):
        path = layout.sweeps / "logs" / f"{spec['id']}.json"
        if not path.exists():
            record = run(settings, spec, path, evaluate=False)
            print(f"[{n}/{len(jobs[index::count])}] {spec['id']} val {record['val_f1']:.2f}", flush=True)
    summarise(cfg, layout, every, spaces, methods)


if __name__ == "__main__":
    main()
