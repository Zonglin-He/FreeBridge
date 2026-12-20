"""Convert a field manifest into fixed single-cell embeddings."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch


def normalize(image):
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Each channel must be a finite 2D image")
    lo, hi = np.percentile(image, (1, 99.8))
    return np.clip((image - lo) / max(hi - lo, 1e-8), 0, 1).astype("float32")


def crops(rgb, masks, size=96):
    """Center on each instance bounding box. Zero neighbors and pad at edges."""
    from scipy.ndimage import find_objects

    if rgb.shape[:2] != masks.shape or masks.dtype.kind not in "biu" or masks.min() < 0:
        raise ValueError("Expected a nonnegative integer instance map aligned with RGB")
    # Relabel noncontiguous IDs before find_objects to bound its allocation.
    ids, indices = np.unique(masks, return_inverse=True)
    labels = indices.reshape(masks.shape) + int(ids[0] != 0)
    half = size // 2
    padded = np.pad(rgb, ((half, half), (half, half), (0, 0)))
    labels = np.pad(labels, half)
    for label, bounds in enumerate(find_objects(labels), start=1):
        if bounds is None:
            continue
        y, x = [(s.start + s.stop - 1) // 2 - half for s in bounds]
        region = np.s_[y : y + size, x : x + size]
        yield padded[region] * (labels[region] == label)[..., None]


def tiles(rgb, size=96):
    h, w = rgb.shape[:2]
    for y in range(0, h - size + 1, size):
        for x in range(0, w - size + 1, size):
            yield rgb[y : y + size, x : x + size]


def encoder(weights, device):
    from torchvision.models import ResNet50_Weights, resnet50

    model = resnet50(weights=None if weights else ResNet50_Weights.IMAGENET1K_V2)
    if weights:
        model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
    model.fc = torch.nn.Identity()
    return model.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def embed(model, samples, device, batch):
    """Encode batches of [H,W,3] crops as frozen [B,2048] features (Eq. 1)."""

    while group := list(itertools.islice(samples, batch)):
        images = torch.from_numpy(np.stack(group)).to(device).permute(0, 3, 1, 2)
        mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        yield model((images - mean) / std).cpu().numpy()


def field_samples(manifest: Path, *, device: str, diameter: float, use_tiles: bool):
    """Yield a CSV row and its crops. Load Cellpose once, only for missing masks."""
    import tifffile

    root = manifest.parent
    segmenter = None
    seen_channels = set()
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            paths = [(root / row[ch]).resolve() for ch in ("red", "green", "blue")]
            if seen_channels.intersection(paths):
                raise ValueError(f"Repeated field channel in manifest: {paths}")
            seen_channels.update(paths)
            channels = [normalize(tifffile.imread(path)) for path in paths]
            rgb = np.stack(channels, axis=2)

            if use_tiles:
                yield row, tiles(rgb)
                continue

            if row.get("mask"):
                mask = tifffile.imread(root / row["mask"])
            else:
                if segmenter is None:
                    from cellpose.models import CellposeModel

                    segmenter = CellposeModel(
                        model_type="cyto3",
                        device=torch.device(device),
                        gpu=device.startswith("cuda"),
                    )
                # Cellpose channels 1 and 3 select red cytoplasm and blue nuclei.
                mask = segmenter.eval(
                    rgb, diameter=diameter, channels=[1, 3], channel_axis=-1
                )[0]
            yield row, crops(rgb, mask)


def export_embeddings(model, fields, output: Path, *, device: str, batch: int):
    """Write one metadata row per encoded cell, preserving field and crop order."""
    vectors = []
    metadata = {"condition": [], "split": [], "moa": [], "field": []}
    for row, samples in fields:
        count = 0
        for features in embed(model, samples, device, batch):
            count += len(features)
            vectors.append(features)
        if count == 0:
            raise ValueError(f"No crops in {row['red']}")
        print(row["red"], count, flush=True)
        metadata["field"].extend([row["red"]] * count)
        metadata["condition"].extend([row["condition"]] * count)
        metadata["split"].extend([row["split"]] * count)
        metadata["moa"].extend([row.get("moa", "")] * count)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, z=np.concatenate(vectors), **metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--weights", type=Path, help="Local torchvision ResNet-50 state dict"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--diameter", type=float, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--tiles", action="store_true", help="Unsegmented ablation")
    args = parser.parse_args()
    model = encoder(args.weights, args.device)
    fields = field_samples(
        args.manifest, device=args.device, diameter=args.diameter, use_tiles=args.tiles
    )
    export_embeddings(model, fields, args.output, device=args.device, batch=args.batch)


if __name__ == "__main__":
    main()
