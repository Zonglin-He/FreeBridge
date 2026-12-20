"""Conditional drift and Euler–Maruyama dynamics shared by training and inference."""

import math
from collections.abc import Callable, Iterator
from typing import NamedTuple

import torch
from torch import Tensor, nn


class Drift(nn.Module):
    """Learn u_theta(z, t, c) in Eq. 11. Count the output as the last affine layer."""

    def __init__(self, dim: int, conditions: int, width: int = 512, layers: int = 6):
        super().__init__()
        if layers < 2 or min(dim, conditions, width) < 1:
            raise ValueError("Invalid drift dimensions")

        # Implementation choices. Keep the buffer and module names for old checkpoints.
        self.condition = nn.Embedding(conditions, 32)
        self.register_buffer("freq", 2 * math.pi * 2 ** torch.arange(6.0))
        time_dim = 1 + 2 * self.freq.numel()
        input_dim = dim + time_dim + self.condition.embedding_dim

        blocks = [nn.Linear(input_dim, width), nn.SiLU()]
        for _ in range(layers - 2):
            blocks.extend([nn.Linear(width, width), nn.SiLU()])
        blocks.append(nn.Linear(width, dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, z: Tensor, t: float, c: Tensor) -> Tensor:
        """Combine latents [B,D], shared time t and condition IDs [B] into drift [B,D]."""
        phase = t * self.freq
        time_features = torch.cat([phase.new_tensor([t]), phase.sin(), phase.cos()])
        inputs = torch.cat(
            [z, time_features.expand(len(z), -1), self.condition(c)], dim=1
        )
        return self.net(inputs)


class BridgeStep(NamedTuple):
    """One interval k of Eq. 11. Each tensor has shape [batch, latent_dim]."""

    state: Tensor  # Z_k
    velocity: Tensor  # u_theta(Z_k, t_k, c)
    next_state: Tensor  # Z_{k+1}


def euler_maruyama(
    drift: Callable,
    source_latents: Tensor,
    condition_ids: Tensor | None,
    steps: int,
    sigma: float,
    *,
    generator: torch.Generator | None = None,
    noise: Tensor | None = None,
    visit: Callable | None = None,
) -> Iterator[BridgeStep]:
    """Stream Eq. 11 over [0, 1]. Supply standard normals [K,B,D] for exact replay."""
    if steps <= 0 or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("steps and sigma must be positive")
    if noise is not None and noise.shape != (steps, *source_latents.shape):
        raise ValueError("Expected noise of shape [steps, batch, dimension]")

    state = source_latents
    noise_scale = sigma / math.sqrt(steps)  # sigma * sqrt(dt), with dt = 1/K
    for k in range(steps):
        velocity = drift(state, k / steps, condition_ids)
        if visit is not None:
            visit(k, state, velocity)
        if noise is None:
            epsilon = torch.randn(
                state.shape, generator=generator, device=state.device, dtype=state.dtype
            )
        else:
            epsilon = noise[k]

        next_state = state + velocity / steps + noise_scale * epsilon
        yield BridgeStep(state, velocity, next_state)
        state = next_state


def integrate(
    drift,
    z: Tensor,
    c: Tensor,
    steps: int,
    sigma: float,
    *,
    generator=None,
    noise: Tensor | None = None,
    visit: Callable | None = None,
) -> Tensor:
    """Return Z_K. The optional observer receives (k, Z_k, u_k) for k=0,...,K-1."""
    path = euler_maruyama(
        drift, z, c, steps, sigma, generator=generator, noise=noise, visit=visit
    )
    terminal = z
    for interval in path:
        terminal = interval.next_state
    return terminal
