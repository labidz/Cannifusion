import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from build_manifests import sample_files


def build_transform(cfg, mean, std, train):
    t = cfg["train"]
    tail = [T.ToTensor(), T.Normalize(mean, std)]
    if train:
        return T.Compose([T.RandomResizedCrop(t["img"]), T.RandomHorizontalFlip(), T.ColorJitter(*t["jitter"]), *tail])
    return T.Compose([T.Resize(t["resize"]), T.CenterCrop(t["img"]), *tail])


class Samples(Dataset):
    def __init__(self, table, cfg, layout, labels, space, transform):
        self.rows = list(table.itertuples(index=False))
        self.files = [sample_files(cfg, layout, row) for row in self.rows]
        self.targets = [labels.target(space, row.dataset, row.label) for row in self.rows]
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        frames = []
        for path in self.files[i]:
            with Image.open(path) as image:
                frames.append(self.transform(image.convert("RGB")))
        return torch.stack(frames), self.targets[i], i


def collate(items):
    owner = torch.cat([torch.full((len(frames),), n) for n, (frames, _, _) in enumerate(items)])
    return torch.cat([x[0] for x in items]), owner, torch.tensor([x[1] for x in items]), torch.tensor([x[2] for x in items])


def build_loader(table, cfg, layout, labels, space, stats, train, seed=0, batch=None):
    dataset = Samples(table, cfg, layout, labels, space, build_transform(cfg, *stats, train))
    workers = cfg["train"]["workers"]
    options = {"collate_fn": collate, "num_workers": workers, "pin_memory": torch.cuda.is_available(), "persistent_workers": workers > 0}
    if not train:
        return DataLoader(dataset, batch_size=cfg["train"]["eval_batch"], shuffle=False, **options)
    generator = torch.Generator().manual_seed(seed)
    batch = batch or cfg["train"]["batch"]
    sizes = table["dataset"].value_counts()
    if len(sizes) == 1:
        return DataLoader(dataset, batch_size=batch, shuffle=True, generator=generator, drop_last=len(dataset) > batch, **options)
    weights = (1.0 / table["dataset"].map(sizes)).to_numpy()
    sampler = WeightedRandomSampler(torch.as_tensor(weights), len(dataset), replacement=True, generator=generator)
    return DataLoader(dataset, batch_size=batch, sampler=sampler, drop_last=len(dataset) > batch, **options)
