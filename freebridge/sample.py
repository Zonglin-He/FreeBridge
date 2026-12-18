"""Draw conditional latent trajectories from controls alone."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .bridge import integrate
from .train import restore


@torch.inference_mode()
def sample(model, config, controls, name, *, nfe, seed, device):
    if name not in config["names"]:
        raise ValueError(f"Use one of {config['names']}")
    if nfe < 10 or nfe % 10:
        raise ValueError("Use a positive multiple of 10 for nfe")
    x = torch.as_tensor(controls, dtype=torch.float32, device=device)
    if x.ndim != 2 or x.shape[1] != config["architecture"]["dim"] or not len(x):
        raise ValueError("Expected nonempty controls [N, D] matching the checkpoint")
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite input")
    c = torch.full(
        (len(x),), config["names"].index(name), dtype=torch.long, device=device
    )
    noise = torch.Generator(device=device).manual_seed(seed)
    points = []

    def visit(k, z, u):
        if k % (nfe // 10) == 0:
            points.append(z.cpu())

    last = integrate(
        model, x, c, nfe, config["objective"]["sigma"], generator=noise, visit=visit
    )
    return torch.stack([*points, last.cpu()]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("controls", type=Path, help="Float matrix [N,D] in .npy format")
    parser.add_argument("condition")
    parser.add_argument("output", type=Path)
    parser.add_argument("--nfe", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model, cfg = restore(args.checkpoint, args.device)
    z = sample(
        model,
        cfg,
        np.load(args.controls, allow_pickle=False),
        args.condition,
        nfe=args.nfe,
        seed=args.seed,
        device=args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, z=z, condition=args.condition, times=np.linspace(0, 1, 11))


if __name__ == "__main__":
    main()
