"""Endpoint and path diagnostics in the fixed encoder coordinates."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .bridge import integrate, nearest_sq


def frechet(x, y):
    """Squared Gaussian W2 with unbiased covariances, including singular ones."""
    x, y = (np.asarray(a, dtype=np.float64) for a in (x, y))
    if min(len(x), len(y)) < 2:
        raise ValueError("Need at least two observations per population")
    mx, my = x.mean(0), y.mean(0)
    a, b = (x - mx) / np.sqrt(len(x) - 1), (y - my) / np.sqrt(len(y) - 1)
    # Nuclear norm of A B^T equals tr(sqrt(Cx^1/2 Cy Cx^1/2)).
    if max(len(a), len(b)) <= x.shape[1]:
        cross = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    else:
        if len(a) > len(b):
            a, b = b, a
        if len(a) <= x.shape[1]:
            p = a @ b.T
            middle = p @ p.T
        else:
            w, v = np.linalg.eigh(a.T @ a)
            root = v * np.sqrt(w.clip(0))
            middle = root.T @ (b.T @ b) @ root
        cross = np.sqrt(np.linalg.eigvalsh(middle).clip(0)).sum()
    value = ((mx - my) ** 2).sum() + (a * a).sum() + (b * b).sum() - 2 * cross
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
    use = cells.train & (cells.labels != "control") & (cells.moa != "")
    if len(set(cells.moa[use])) < 2 or any(not cells.classes[c] for c in cells.names):
        return None
    return LogisticRegression(max_iter=2000).fit(cells.z.numpy()[use], cells.moa[use])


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
    if nfe < 10 or nfe % 10:
        raise ValueError(
            "Use a multiple of 10 steps to evaluate 11 equally spaced times"
        )
    if min(samples, batch) < 1 or samples < 2 or save_paths < 0:
        raise ValueError("Need samples >= 2, batch >= 1 and save_paths >= 0")
    if not 0 < quantile <= 1 or (radius is not None and radius < 0):
        raise ValueError("Invalid calibration parameters")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sampler = torch.Generator().manual_seed(seed + 3)
    noise = torch.Generator(device=device).manual_seed(seed + 4)
    probe = fit_probe(cells)
    targets, predictions, report = [], [], {}
    for cid, name in enumerate(cells.names):
        bank = torch.cat([cells.get("train", n) for n in ("control", name)]).to(device)
        cutoff = threshold_sq(bank, quantile) if radius is None else radius**2
        real = cells.get("test", name).numpy()
        generated, distances, paths = [], [], []
        for start in range(0, samples, batch):
            size = min(batch, samples - start)
            x = cells.get("test", "control", size, sampler).to(device)
            condition = torch.full((size,), cid, dtype=torch.long, device=device)
            keep = min(size, max(0, save_paths - start))
            points = []

            def visit(k, z, u):
                if k % (nfe // 10) == 0:
                    if keep:
                        points.append(z[:keep].cpu())
                    if k > 0:
                        distances.append(nearest_sq(z, bank).cpu())

            y = integrate(model, x, condition, nfe, sigma, generator=noise, visit=visit)
            if keep:
                paths.append(torch.stack([*points, y[:keep].cpu()]).numpy())
            generated.append(y.cpu().numpy())
        fake = np.concatenate(generated)
        d2 = torch.cat(distances)
        scores = dict(
            real_test=len(real),
            generated=len(fake),
            radius=cutoff**0.5,
            fid=frechet(real, fake),
            kid=kid(real, fake, rng),
            r_viol=(d2 > cutoff).double().mean().item(),
            e_feas=d2.double().mean().item(),
            interior_count=len(d2),
        )
        if probe is not None:
            scores["moa"] = float(np.mean(probe.predict(fake) == cells.classes[name]))
        if paths:
            np.savez(
                output / f"paths-{cid}.npz",
                z=np.concatenate(paths, axis=1),
                times=np.linspace(0, 1, 11),
                condition=name,
            )
        report[name] = scores
        targets.append(real)
        predictions.append(fake)
    real, fake = np.concatenate(targets), np.concatenate(predictions)
    overall = dict(fid_o=frechet(real, fake), kid_o=kid(real, fake, rng))
    for key in ("fid", "kid", "r_viol", "e_feas", "moa"):
        if key in scores:
            overall[key + "_c" if key in ("fid", "kid") else key] = float(
                np.mean([r[key] for r in report.values()])
            )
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
