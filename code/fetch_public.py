import shutil
import subprocess
import tempfile
from pathlib import Path

from common import Layout, load_config, parser

KDE_SLUG = "devzohaib/dog-emotions-prediction"
DFE_URL = "https://github.com/iamtomyum/DFER-oneAPI"
DFE_FOLDER = "code/TsinghuaDog"


def fetch_kde(target):
    import kagglehub

    source = Path(kagglehub.dataset_download(KDE_SLUG))
    shutil.copytree(source, target, dirs_exist_ok=True)


def fetch_dfe(target):
    with tempfile.TemporaryDirectory() as tmp:
        clone = Path(tmp) / "dfe"
        subprocess.run(["git", "clone", "--depth", "1", DFE_URL, str(clone)], check=True)
        shutil.copytree(clone / DFE_FOLDER, target, dirs_exist_ok=True)


def main():
    args = parser().parse_args()
    cfg = load_config(args.config)
    raw = Layout(cfg).raw
    for name, fetch in (("KDE", fetch_kde), ("DFE", fetch_dfe)):
        target = raw / name
        if name not in cfg["datasets"] or (target.exists() and any(target.iterdir())):
            continue
        target.mkdir(parents=True, exist_ok=True)
        fetch(target)
        print(name, target)


if __name__ == "__main__":
    main()
