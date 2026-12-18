"""Conditional drift, pathwise Euler–Maruyama and the discrete cost (Eqs. 9–12)."""

import math
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor, nn


class Drift(nn.Module):
    """Six affine layers including the output. Time features span 1–32 cycles."""

    def __init__(self, dim: int, conditions: int, width=512, layers=6):
        super().__init__()
        if layers < 2 or min(dim, conditions, width) < 1:
            raise ValueError("Invalid drift dimensions")
        self.condition = nn.Embedding(conditions, 32)
        self.register_buffer("freq", 2 * math.pi * 2 ** torch.arange(6.0))
        blocks = [nn.Linear(dim + 45, width), nn.SiLU()]
        for _ in range(layers - 2):
            blocks.extend([nn.Linear(width, width), nn.SiLU()])
        blocks.append(nn.Linear(width, dim))
        self.net = nn.Sequential(*blocks)

    def forward(self, z: Tensor, t: float, c: Tensor) -> Tensor:
        phase = t * self.freq
        time = torch.cat([phase.new_tensor([t]), phase.sin(), phase.cos()])
        return self.net(
            torch.cat([z, time.expand(len(z), -1), self.condition(c)], dim=1)
        )


def nearest_sq(z: Tensor, bank: Tensor, chunk=4096) -> Tensor:
    """Search with detached indices, differentiate only the selected distances."""
    if not len(bank):
        raise ValueError("Empty support bank")
    with torch.no_grad():
        best = z.new_full((len(z),), torch.inf)
        index = torch.zeros(len(z), dtype=torch.long, device=z.device)
        for start in range(0, len(bank), chunk):
            dist, idx = torch.cdist(z, bank[start : start + chunk]).min(dim=1)
            index = torch.where(dist < best, idx + start, index)
            best = torch.minimum(best, dist)
    return (z - bank.detach()[index]).square().sum(dim=1)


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
    """Visit left endpoints (k, z_k, u_k). Optional standard normals enable replay."""
    if steps <= 0 or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("steps and sigma must be positive")
    if noise is not None and noise.shape != (steps, *z.shape):
        raise ValueError("Expected noise of shape [steps, batch, dimension]")
    scale = sigma / math.sqrt(steps)
    for k in range(steps):
        u = drift(z, k / steps, c)
        if visit is not None:
            visit(k, z, u)
        eps = (
            torch.randn(z.shape, generator=generator, device=z.device, dtype=z.dtype)
            if noise is None
            else noise[k]
        )
        z = z + u / steps + scale * eps
    return z


@dataclass(frozen=True)
class Objective:
    steps: int = 50
    sigma: float = 0.1
    bank_weight: float = 0.5
    end_weight: float = 1.0
    endpoint: str = "paired"

    def __post_init__(self):
        if self.endpoint not in {"paired", "energy"}:
            raise ValueError("Unknown endpoint objective")
        if not all(
            math.isfinite(w) and w >= 0 for w in (self.bank_weight, self.end_weight)
        ):
            raise ValueError("Loss weights must be finite and nonnegative")

    def __call__(self, drift, x, y, c, **kwargs):
        if x.shape != y.shape or x.ndim != 2 or len(c) != len(x):
            raise ValueError(
                "Expected equally sized batches of embeddings and conditions"
            )
        bank = torch.cat([x, y]).detach()
        controls, supports = [], []

        def accumulate(k, state, velocity):
            controls.append(velocity.square().sum(dim=1).mean())
            if self.bank_weight:
                supports.append(nearest_sq(state, bank).mean())

        terminal = integrate(
            drift, x, c, self.steps, self.sigma, visit=accumulate, **kwargs
        )
        control = torch.stack(controls).mean() / (2 * self.sigma**2)
        support = torch.stack(supports).mean() if supports else x.new_zeros(())
        if self.endpoint == "paired":
            # y was independently sampled and shuffled. This term is unspecified in Eq. 12.
            end = (terminal - y).square().sum(dim=1).mean()
        else:
            # Permutation-invariant empirical energy distance for a no-pairing ablation.
            end = (
                2 * torch.cdist(terminal, y).mean()
                - torch.cdist(terminal, terminal).mean()
                - torch.cdist(y, y).mean()
            )
        loss = control + self.bank_weight * support + self.end_weight * end
        return dict(loss=loss, control=control, support=support, endpoint=end)
