from collections import OrderedDict

from common import ROOT, merge, read_yaml

REFERENCE = ["resnet50", "efficientnetv2_s", "convnextv2_b", "vit_b16", "swinv2_b", "dinov2_vitb14_reg", "clip", "siglip", "vision_mamba"]
CONTROLLED = ["dinov2_ft", "single_query", "canifusion"]
QUERY_COUNTS = ["k1", "k2", "k4", "k8"]
ABLATIONS = ["canifusion", "no_relational", "no_global", "no_diversity", "no_robust", "no_lora"]
INHERIT = {"k1": "canifusion", "k1_unified": "canifusion", "k2": "canifusion", "k4": "canifusion", "k8": "canifusion", "no_relational": "canifusion", "no_global": "canifusion", "no_diversity": "canifusion", "no_robust": "canifusion", "no_lora": "canifusion", "dinov2_ft_robust": "dinov2_ft", "lora_linear": "single_query", "lora_mlp": "single_query"}
EXTRA = ["dinov2_ft", "dinov2_ft_robust", "lora_linear", "lora_mlp"]


def load_methods():
    return read_yaml(ROOT / "configs" / "methods.yaml")


def build_runs(cfg, selected=None):
    methods = load_methods()
    backbones = read_yaml(ROOT / "configs" / "backbones.yaml")
    datasets, folds = cfg["datasets"], range(1, cfg["split"]["folds"] + 1)
    seed, seeds = cfg["grid"]["seed"], cfg["grid"]["seeds"]
    selected = selected or {}
    runs = OrderedDict()

    def add(name, table, method, space, manifests, seed, overrides=None, scope=None, **extra):
        if name in runs:
            runs[name]["tables"].append(table)
            return
        chosen = selected.get(scope, {}).get(INHERIT.get(method, method), {})
        settings = merge(merge(chosen, methods[method]), overrides or {})
        runs[name] = {"id": name, "tables": [table], "method": method, "space": space, "manifests": manifests, "seed": seed, "overrides": settings, **extra}

    for backbone in REFERENCE:
        batch = backbones[backbone].get("batch")
        for d in datasets:
            for kind in ("ft", "lp"):
                if kind == "lp" and backbones[backbone].get("probe") is False:
                    continue
                add(f"R_{backbone}_{kind}_{d}", "2", f"reference_{kind}", "single", [f"original/{d}.csv"], seed, {"model": {"backbone": backbone}}, dataset=d, batch=batch)

    for method in CONTROLLED:
        for k in folds:
            for d in datasets:
                add(f"A_{method}_{d}_fold{k}", "3", method, "single", [f"folds/{d}_fold{k}.csv"], seed, scope="original", dataset=d, fold=k)
            add(f"B_{method}_fold{k}", "3", method, "joint", [f"folds/{d}_fold{k}.csv" for d in datasets], seed, scope="original", fold=k)
        for d in datasets:
            for s in seeds:
                add(f"C_{method}_{d}_seed{s}", "3", method, "unified", [f"lodo/{d}.csv"], s, scope=d, dataset=d)

    for method in ("canifusion", "single_query", *QUERY_COUNTS):
        for k in folds:
            add(f"B_{method}_fold{k}", "4", method, "joint", [f"folds/{d}_fold{k}.csv" for d in datasets], seed, scope="original", fold=k)
    for d in datasets:
        for s in seeds:
            for method in ("canifusion", "single_query"):
                add(f"C_{method}_{d}_seed{s}", "4", method, "unified", [f"lodo/{d}.csv"], s, scope=d, dataset=d)
            add(f"C_k1_{d}_seed{s}", "4", "k1_unified", "unified", [f"lodo/{d}.csv"], s, scope=d, dataset=d)

    for source in datasets:
        for d in datasets:
            if source != d:
                add(f"T_canifusion_{source}_{d}", "fig3", "canifusion", "unified", [f"transfer/{source}_{d}.csv"], seed, scope=d, dataset=d, source=source)

    originals = [f"original/{d}.csv" for d in datasets]
    for method in ABLATIONS:
        for s in seeds:
            keep = method == "canifusion" and s == seed
            add(f"V_{method}_joint_seed{s}", "5", method, "joint", originals, s, scope="original", checkpoint=keep)
            for d in datasets:
                add(f"V_{method}_{d}_seed{s}", "5", method, "unified", [f"lodo_original/{d}.csv"], s, scope=d, dataset=d)
    for method in EXTRA:
        for s in seeds:
            add(f"V_{method}_joint_seed{s}", "extra", method, "joint", originals, s, scope="original")
    for k in folds:
        for d in datasets:
            add(f"A_dinov2_ft_robust_{d}_fold{k}", "extra", "dinov2_ft_robust", "single", [f"folds/{d}_fold{k}.csv"], seed, scope="original", dataset=d, fold=k)
        add(f"B_dinov2_ft_robust_fold{k}", "extra", "dinov2_ft_robust", "joint", [f"folds/{d}_fold{k}.csv" for d in datasets], seed, scope="original", fold=k)
    return [r for r in runs.values() if r["id"][0] in cfg["grid"]["protocols"]]
