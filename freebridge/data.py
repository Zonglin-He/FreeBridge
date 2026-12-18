"""Unpaired populations stored as numeric features and Unicode metadata."""

import numpy as np
import torch


class Cells:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as raw:
            features = raw["z"].astype(np.float32)
            self.labels = raw["condition"].astype(str)
            split = raw["split"].astype(str)
            self.moa = (
                raw["moa"].astype(str) if "moa" in raw else np.full(len(split), "")
            )
            if "field" in raw:
                fields = raw["field"]
                if np.intersect1d(
                    fields[split == "train"], fields[split == "test"]
                ).size:
                    raise ValueError("A field occurs in both splits")
        if features.ndim != 2 or not np.isfinite(features).all():
            raise ValueError("Expected finite z[N, D]")
        if any(a.shape != (len(features),) for a in (self.labels, split, self.moa)):
            raise ValueError("Metadata must have one entry per cell")
        if set(split) != {"train", "test"}:
            raise ValueError("Provide train and test splits")
        self.z = torch.from_numpy(features)
        self.train = split == "train"
        self.names = sorted(set(self.labels.tolist()) - {"control"})
        if not self.names or "" in self.names:
            raise ValueError("Provide at least one named perturbation")
        self.groups = {}
        self.classes = {}
        for name in ["control", *self.names]:
            mask = self.labels == name
            for stage in ("train", "test"):
                group = np.flatnonzero(mask & (split == stage))
                if len(group) < (2 if stage == "test" else 1):
                    raise ValueError(f"Insufficient {stage} cells for {name}")
                self.groups[stage, name] = torch.from_numpy(group)
            annotation = set(self.moa[mask & self.train].tolist()) - {""}
            if len(annotation) > 1:
                raise ValueError(f"Ambiguous training MoA for {name}")
            self.classes[name] = next(iter(annotation), None)

    def get(self, stage, name, count=None, generator=None):
        idx = self.groups[stage, name]
        if count is not None:
            idx = idx[torch.randint(len(idx), (count,), generator=generator)]
        return self.z[idx]

    def batch(self, count, device, generator):
        cid = torch.randint(len(self.names), (), generator=generator).item()
        x = self.get("train", "control", count, generator)
        y = self.get("train", self.names[cid], count, generator)
        y = y[torch.randperm(count, generator=generator)]
        c = torch.full((count,), cid, dtype=torch.long, device=device)
        return x.to(device), y.to(device), c


def synthetic(path, seed=0):
    rng = np.random.default_rng(seed)
    z, labels, stages, moa = [], [], [], []
    for stage, size in [("train", 256), ("test", 128)]:
        for i, name in enumerate(["control", "left", "right"]):
            shift = np.array([[0, 0], [-1, 1], [1, 1]])[i]
            z.extend(rng.normal(scale=0.15, size=(size, 2)) + shift)
            stages.extend([stage] * size)
            labels.extend([name] * size)
            moa.extend(["" if not i else name] * size)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, z=z, condition=labels, split=stages, moa=moa)
