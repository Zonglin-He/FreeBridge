"""Endpoint and path diagnostics in the fixed encoder coordinates."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .bridge import nearest_sq
from .sample import (
    OBSERVATION_INTERVALS,
    OBSERVATION_TIMES,
    observation_stride,
    observed_states,
)


def _covariance_overlap(a, b):
    """Compute the cross term in FID from centered, scaled feature matrices.

    The nuclear norm of A Bᵀ equals tr(sqrt(Cx^1/2 Cy Cx^1/2)).
    Choose a factorization by sample count to handle rank-deficient covariances.
    """
    feature_dim = a.shape[1]
    if max(len(a), len(b)) <= feature_dim:
        return np.linalg.svd(a @ b.T, compute_uv=False).sum()

    if len(a) > len(b):
        a, b = b, a
    if len(a) <= feature_dim:
        product = a @ b.T
        middle = product @ product.T
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(a.T @ a)
        factor = eigenvectors * np.sqrt(eigenvalues.clip(0))
        middle = factor.T @ (b.T @ b) @ factor
    return np.sqrt(np.linalg.eigvalsh(middle).clip(0)).sum()


def frechet(x, y):
    """Squared Gaussian W2 with unbiased covariances, including singular ones."""
    x, y = (np.asarray(a, dtype=np.float64) for a in (x, y))
    if min(len(x), len(y)) < 2:
        raise ValueError("Need at least two observations per population")
    mean_x, mean_y = x.mean(0), y.mean(0)
    a = (x - mean_x) / np.sqrt(len(x) - 1)
    b = (y - mean_y) / np.sqrt(len(y) - 1)
    mean_distance = ((mean_x - mean_y) ** 2).sum()
    value = (
        mean_distance + (a * a).sum() + (b * b).sum() - 2 * _covariance_overlap(a, b)
    )
    return max(float(value), 0.0)


def kid(x, y, rng, subset=1000, repeats=10):
    """Raw polynomial-kernel MMD squared (unbiased, possibly negative)."""
    n = min(len(x), len(y), subset)
    if n < 2:
        raise ValueError("KID requires at least two samples")

    def kernel(a, b):
        return (1 + a @ b.T / a.shape[1]) ** 3

    def off_diag(k):
        return (k.sum() - k.trace()) / (n * (n - 1))

    estimates = []
    for _ in range(1 if len(x) == len(y) == n else repeats):
        a, b = (
            pop[rng.choice(len(pop), n, replace=False)].astype(np.float64)
            for pop in (x, y)
        )
        estimates.append(
            off_diag(kernel(a, a)) + off_diag(kernel(b, b)) - 2 * kernel(a, b).mean()
        )
    return float(np.mean(estimates))


def threshold_sq(bank, quantile, block=512):
    """Leave-one-out radius calibrated solely on real training observations."""
    values = []
    if len(bank) < 2:
        raise ValueError("Need at least two samples for calibration")
    for i in range(0, len(bank), block):
        rows = bank[i : i + block]
        best = bank.new_full((len(rows),), torch.inf)
        for j in range(0, len(bank), block):
            dist = torch.cdist(rows, bank[j : j + block])
            if i == j:
                dist.fill_diagonal_(torch.inf)
            best = torch.minimum(best, dist.amin(1))
        values.append(best.square())
    return torch.quantile(torch.cat(values), quantile).item()


def fit_probe(cells):
    """Fit only on real training targets. Omit MoA if class coverage is insufficient."""
    use = cells.train & (cells.labels != "control") & (cells.moa != "")
    if len(set(cells.moa[use])) < 2 or any(not cells.classes[c] for c in cells.names):
        return None
    return LogisticRegression(max_iter=2000).fit(cells.z.numpy()[use], cells.moa[use])


def _simulate_condition(
    model,
    cells,
    condition_id,
    bank,
    *,
    samples,
    batch,
    sigma,
    nfe,
    sampler,
    noise,
    save_paths,
):
    """Collect all endpoints and interior distances, but retain only requested paths."""
    generated, distances, paths = [], [], []
    for start in range(0, samples, batch):
        size = min(batch, samples - start)
        source = cells.get("test", "control", size, sampler).to(bank.device)
        condition_ids = torch.full(
            (size,), condition_id, dtype=torch.long, device=bank.device
        )
        states = observed_states(
            model, source, condition_ids, nfe=nfe, sigma=sigma, generator=noise
        )

        keep = min(size, max(0, save_paths - start))
        saved_states = []
        for index, state in enumerate(states):
            if keep:
                saved_states.append(state[:keep].cpu())
            if 0 < index < OBSERVATION_INTERVALS:
                distances.append(nearest_sq(state, bank).cpu())
            elif index == OBSERVATION_INTERVALS:
                generated.append(state.cpu().numpy())
        if keep:
            paths.append(torch.stack(saved_states).numpy())

    endpoints = np.concatenate(generated)
    interior_distances_sq = torch.cat(distances)
    trajectories = np.concatenate(paths, axis=1) if paths else None
    return endpoints, interior_distances_sq, trajectories


def _condition_scores(real, generated, distances_sq, cutoff_sq, rng):
    """Use only the nine interior states for the two support diagnostics."""
    return dict(
        real_test=len(real),
        generated=len(generated),
        radius=cutoff_sq**0.5,
        fid=frechet(real, generated),
        kid=kid(real, generated, rng),
        r_viol=(distances_sq > cutoff_sq).double().mean().item(),
        e_feas=distances_sq.double().mean().item(),
        interior_count=len(distances_sq),
    )


def _overall_scores(targets, predictions, report, rng):
    """Pool raw endpoints for *_o. Take an equal-weight mean across conditions for *_c."""
    real = np.concatenate(targets)
    generated = np.concatenate(predictions)
    overall = dict(fid_o=frechet(real, generated), kid_o=kid(real, generated, rng))
    for key in ("fid", "kid", "r_viol", "e_feas", "moa"):
        if all(key in scores for scores in report.values()):
            label = key + "_c" if key in ("fid", "kid") else key
            overall[label] = float(np.mean([scores[key] for scores in report.values()]))
    return overall


@torch.inference_mode()
def evaluate(
    model,
    cells,
    output,
    *,
    seed,
    sigma,
    nfe,
    samples,
    batch,
    quantile,
    radius,
    device,
    save_paths=0,
):
    """Calibrate on training cells, simulate from held-out controls and score by condition."""
    observation_stride(nfe)
    if samples < 2 or batch < 1 or save_paths < 0:
        raise ValueError("Need samples >= 2, batch >= 1 and save_paths >= 0")
    if not 0 < quantile <= 1 or (radius is not None and radius < 0):
        raise ValueError("Invalid calibration parameters")
    output.mkdir(parents=True, exist_ok=True)

    # Keep KID, control sampling, and diffusion on independent random streams.
    rng = np.random.default_rng(seed)
    sampler = torch.Generator().manual_seed(seed + 3)
    noise = torch.Generator(device=device).manual_seed(seed + 4)
    probe = fit_probe(cells)
    targets, predictions, report = [], [], {}
    for condition_id, name in enumerate(cells.names):
        # Evaluation uses the entire training bank for this condition, unlike Eq. 9.
        bank = torch.cat([cells.get("train", "control"), cells.get("train", name)]).to(
            device
        )
        cutoff_sq = threshold_sq(bank, quantile) if radius is None else radius**2
        generated, distances_sq, paths = _simulate_condition(
            model,
            cells,
            condition_id,
            bank,
            samples=samples,
            batch=batch,
            sigma=sigma,
            nfe=nfe,
            sampler=sampler,
            noise=noise,
            save_paths=save_paths,
        )
        real = cells.get("test", name).numpy()
        scores = _condition_scores(real, generated, distances_sq, cutoff_sq, rng)
        if probe is not None:
            scores["moa"] = float(
                np.mean(probe.predict(generated) == cells.classes[name])
            )
        if paths is not None:
            np.savez(
                output / f"paths-{condition_id}.npz",
                z=paths,
                times=OBSERVATION_TIMES,
                condition=name,
            )
        report[name] = scores
        targets.append(real)
        predictions.append(generated)

    overall = _overall_scores(targets, predictions, report, rng)
    return dict(
        overall=overall,
        conditions=report,
        seed=seed,
        nfe=nfe,
        sigma=sigma,
        quantile=quantile if radius is None else None,
        batch=batch,
        real_control_test=len(cells.groups["test", "control"]),
    )
