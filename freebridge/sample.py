"""Draw conditional latent trajectories from controls alone."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .dynamics import euler_maruyama
from .train import restore

# We use a uniform grid for the 11 observations reported in Table 2.
OBSERVATION_INTERVALS = 10
OBSERVATION_TIMES = np.linspace(0, 1, OBSERVATION_INTERVALS + 1)


def observation_stride(nfe: int) -> int:
    """Number of integration steps between successive observations."""
    if nfe < OBSERVATION_INTERVALS or nfe % OBSERVATION_INTERVALS:
        raise ValueError(f"Use a positive multiple of {OBSERVATION_INTERVALS} for nfe")
    return nfe // OBSERVATION_INTERVALS


def observed_states(
    model,
    source_latents: Tensor,
    condition_ids: Tensor,
    *,
    nfe: int,
    sigma: float,
    generator: torch.Generator,
) -> Iterator[Tensor]:
    """Yield 11 states [B,D], at t = 0, 0.1, ..., 1, without storing the whole path."""
    stride = observation_stride(nfe)
    path = euler_maruyama(
        model, source_latents, condition_ids, nfe, sigma, generator=generator
    )
    yield source_latents
    for step, interval in enumerate(path, start=1):
        if step % stride == 0:
            yield interval.next_state


@torch.inference_mode()
def sample(model, config, controls, name, *, nfe, seed, device) -> np.ndarray:
    """Sample one trajectory per control cell for a named perturbation."""
    if name not in config["names"]:
        raise ValueError(f"Use one of {config['names']}")
    source = torch.as_tensor(controls, dtype=torch.float32, device=device)
    if (
        source.ndim != 2
        or source.shape[1] != config["architecture"]["dim"]
        or not len(source)
    ):
        raise ValueError("Expected nonempty controls [N, D] matching the checkpoint")
    if not torch.isfinite(source).all():
        raise ValueError("Nonfinite input")
    condition_ids = torch.full(
        (len(source),), config["names"].index(name), dtype=torch.long, device=device
    )
    states = observed_states(
        model,
        source,
        condition_ids,
        nfe=nfe,
        sigma=config["objective"]["sigma"],
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    return torch.stack([state.cpu() for state in states]).numpy()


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
    np.savez(args.output, z=z, condition=args.condition, times=OBSERVATION_TIMES)


if __name__ == "__main__":
    main()
