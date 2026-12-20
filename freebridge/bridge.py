"""FreeBridge objective in fixed latent coordinates (Eqs. 9–12)."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

# Preserve the original import paths for users of freebridge.bridge.
from .dynamics import Drift, euler_maruyama, integrate

__all__ = ["Drift", "Objective", "endpoint_loss", "integrate", "nearest_sq"]


def nearest_sq(z: Tensor, bank: Tensor, chunk: int = 4096) -> Tensor:
    """Return the squared Eq. 9 distances [B] from queries [B,D] to a bank [M,D]."""
    if not len(bank):
        raise ValueError("Empty support bank")

    # Block the search over the bank. Strict comparison keeps the first match on ties.
    with torch.no_grad():
        best_distance = z.new_full((len(z),), torch.inf)
        nearest_index = torch.zeros(len(z), dtype=torch.long, device=z.device)
        for start in range(0, len(bank), chunk):
            candidates = bank[start : start + chunk]
            distance, index = torch.cdist(z, candidates).min(dim=1)
            closer = distance < best_distance
            nearest_index = torch.where(closer, start + index, nearest_index)
            best_distance = torch.minimum(best_distance, distance)

    # Differentiate the chosen squared distance with respect to the query only.
    nearest_state = bank.detach()[nearest_index]
    return (z - nearest_state).square().sum(dim=1)


def endpoint_loss(generated: Tensor, target: Tensor, mode: str) -> Tensor:
    """Our two choices for L_end in Eq. 12. The paper leaves its formula open."""
    if mode == "paired":
        # The targets were sampled independently and shuffled in Cells.batch.
        return (generated - target).square().sum(dim=1).mean()
    if mode == "energy":
        # Empirical energy distance is invariant to permutations of the target batch.
        cross = torch.cdist(generated, target).mean()
        within_generated = torch.cdist(generated, generated).mean()
        within_target = torch.cdist(target, target).mean()
        return 2 * cross - within_generated - within_target
    raise ValueError(f"Unknown endpoint objective: {mode}")


@dataclass(frozen=True)
class Objective:
    """Discretization and loss weights. Field names also form the checkpoint schema."""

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

    def __call__(
        self,
        drift,
        x: Tensor,
        y: Tensor,
        c: Tensor,
        *,
        generator=None,
        noise: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Evaluate Eq. 12 on source x [B,D], target y [B,D] and condition IDs c [B]."""
        if x.shape != y.shape or x.ndim != 2 or len(c) != len(x):
            raise ValueError(
                "Expected equally sized batches of embeddings and conditions"
            )

        # The support bank contains real endpoints only, never simulated cells.
        support_bank = torch.cat([x, y]).detach()
        path = euler_maruyama(
            drift, x, c, self.steps, self.sigma, generator=generator, noise=noise
        )
        squared_speeds = []
        support_costs = []
        terminal = x
        for interval in path:
            # Left-point quadrature uses Z_0 through Z_{K-1}. Reserve Z_K for L_end.
            squared_speeds.append(interval.velocity.square().sum(dim=1).mean())
            if self.bank_weight:
                support_costs.append(nearest_sq(interval.state, support_bank).mean())
            terminal = interval.next_state

        # Averaging K equally spaced terms includes dt = 1/K exactly once.
        control = torch.stack(squared_speeds).mean() / (2 * self.sigma**2)
        support = (
            torch.stack(support_costs).mean() if support_costs else x.new_zeros(())
        )
        endpoint = endpoint_loss(terminal, y, self.endpoint)
        loss = control + self.bank_weight * support + self.end_weight * endpoint
        return dict(loss=loss, control=control, support=support, endpoint=endpoint)
