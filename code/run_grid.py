import gc
import time
import traceback
from collections import Counter

import torch

from common import Layout, load_config, merge, parser, read_yaml
from grid import build_runs
from train import run


def main():
    p = parser()
    p.add_argument("--tables", nargs="+", default=["2", "3", "4", "fig3", "5"])
    p.add_argument("--only", default="")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--selected", default="")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    cfg = load_config(args.config)
    layout = Layout(cfg)
    selected = read_yaml(args.selected) if args.selected else None
    runs = [r for r in build_runs(cfg, selected) if set(r["tables"]) & set(args.tables) and args.only in r["id"]]
    index, count = map(int, args.shard.split("/"))
    runs = runs[index::count]
    pending = [r for r in runs if args.redo or not (layout.logs / f"{r['id']}.json").exists()]
    print(f"{len(runs)} runs, {len(pending)} pending", dict(Counter(t for r in runs for t in r["tables"])))
    if args.list:
        print("\n".join(r["id"] for r in runs))
        return
    failed = []
    for n, spec in enumerate(pending, 1):
        begin = time.time()
        try:
            record = run(merge(cfg, spec["overrides"]), spec, layout.logs / f"{spec['id']}.json")
            print(f"[{n}/{len(pending)}] {spec['id']} val {record['val_f1']:.2f} test {record['test_mean_f1']:.2f} {time.time() - begin:.0f}s", flush=True)
        except Exception:
            failed.append(spec["id"])
            traceback.print_exc()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"{len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()
