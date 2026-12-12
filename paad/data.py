"""Dataset loaders. Images are returned in [0,1]; normalisation is in the model."""
import json
import os
from typing import List, Tuple

import torchvision.transforms as T
from torch.utils.data import DataLoader
import torchvision.datasets as D

TF = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224), T.ToTensor()])

ZERO_SHOT = ["cifar10", "cifar100", "caltech101", "oxfordpets", "flowers102",
             "food101", "stanfordcars", "eurosat", "dtd", "sun397"]  # + imagenet


def _clean(names: List[str]) -> List[str]:
    return [n.replace("_", " ").replace("-", " ").lower() for n in names]


def get_dataset(name: str, root: str, split: str = "test") -> Tuple[object, List[str]]:
    """Return (dataset, class_names). ImageNet must already be on disk."""
    name = name.lower()
    tr = split == "train"
    if name == "imagenet":
        ds = D.ImageNet(os.path.join(root, "imagenet"), split="train" if tr else "val", transform=TF)
        names = [c[0] for c in ds.classes]
    elif name == "cifar10":
        ds = D.CIFAR10(root, train=tr, download=True, transform=TF); names = ds.classes
    elif name == "cifar100":
        ds = D.CIFAR100(root, train=tr, download=True, transform=TF); names = ds.classes
    elif name == "caltech101":
        ds = D.Caltech101(root, download=True, transform=TF); names = ds.categories
    elif name == "oxfordpets":
        ds = D.OxfordIIITPet(root, split="trainval" if tr else "test", download=True, transform=TF)
        names = ds.classes
    elif name == "flowers102":
        ds = D.Flowers102(root, split="train" if tr else "test", download=True, transform=TF)
        path = os.path.join(os.path.dirname(__file__), "..", "class_names", "flowers102.json")
        if os.path.exists(path):
            names = json.load(open(path))
        else:
            print("[warn] class_names/flowers102.json missing -> generic names used")
            names = [f"flower type {i}" for i in range(102)]
    elif name == "food101":
        ds = D.Food101(root, split="train" if tr else "test", download=True, transform=TF); names = ds.classes
    elif name == "stanfordcars":
        ds = D.StanfordCars(root, split="train" if tr else "test", download=True, transform=TF); names = ds.classes
    elif name == "eurosat":
        ds = D.EuroSAT(root, download=True, transform=TF); names = ds.classes
    elif name == "dtd":
        ds = D.DTD(root, split="train" if tr else "test", download=True, transform=TF); names = ds.classes
    elif name == "sun397":
        ds = D.SUN397(root, download=True, transform=TF); names = ds.classes
    else:
        raise ValueError(f"unknown dataset {name}")
    return ds, _clean(list(names))


def get_loader(ds, batch_size=128, shuffle=False, workers=4, subset=None):
    if subset:
        import torch
        idx = torch.randperm(len(ds))[:subset].tolist()
        ds = torch.utils.data.Subset(ds, idx)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=True)
