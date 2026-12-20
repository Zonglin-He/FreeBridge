"""Unpaired populations stored as numeric features and Unicode metadata."""

import numpy as np
import torch


class Cells:
    """Index real cells by split and treatment. Sorted names define checkpoint IDs."""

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
        self._index_groups(split)

    def _index_groups(self, split):
        """Exclude held-out MoA annotations from the training label map."""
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
        """Return the group or sample count cells with replacement."""
        idx = self.groups[stage, name]
        if count is not None:
            idx = idx[torch.randint(len(idx), (count,), generator=generator)]
        return self.z[idx]

    def batch(self, count, device, generator):
        """Section 2.5. Draw a condition, then two independent populations [B,D]."""
        condition_id = torch.randint(len(self.names), (), generator=generator).item()
        name = self.names[condition_id]
        source = self.get("train", "control", count, generator)
        target = self.get("train", name, count, generator)
        # Random pairing is used for optimization only. No cell identities are shared.
        permutation = torch.randperm(count, generator=generator)
        condition_ids = torch.full(
            (count,), condition_id, dtype=torch.long, device=device
        )
        return source.to(device), target[permutation].to(device), condition_ids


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
