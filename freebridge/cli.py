"""Command line for preparing a synthetic fixture, training, and evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .bridge import Objective
from .data import Cells, synthetic
from .metrics import evaluate
from .sample import observation_stride
from .train import restore, train


def write_json(path, values):
    path.write_text(
        json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(reports):
    """Report both means (Table 1) and medians (Table 2) across independent seeds."""
    rows = [r["overall"] for r in reports]
    return {
        key: {
            metric: float(fn([row[key] for row in rows]))
            for metric, fn in (
                ("mean", np.mean),
                ("median", np.median),
                ("std_population", np.std),
            )
        }
        for key in rows[0]
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("synthetic")
    demo.add_argument("output", type=Path)
    demo.add_argument("--seed", type=int, default=0)
    run = sub.add_parser("run", help="Train and evaluate independently per seed")
    run.add_argument("--updates", type=int, required=True)
    run.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    run.add_argument("--width", type=int, default=512)
    run.add_argument("--layers", type=int, default=6)
    run.add_argument("--lr", type=float, default=3e-4)
    run.add_argument(
        "--steps", type=int, default=50, help="Euler–Maruyama steps during training"
    )
    run.add_argument("--sigma", type=float, default=0.1)
    run.add_argument("--bank-weight", type=float, default=0.5)
    run.add_argument("--end-weight", type=float, default=1.0)
    run.add_argument("--endpoint", choices=["paired", "energy"], default="paired")
    test = sub.add_parser("evaluate", help="Load an individual checkpoint")
    test.add_argument("--checkpoint", type=Path, required=True)
    for cmd in (run, test):
        cmd.add_argument("data", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("--batch", type=int, default=256)
        cmd.add_argument(
            "--samples", type=int, default=5000, help="Generated per condition"
        )
        cmd.add_argument(
            "--nfe",
            type=int,
            default=50,
            help="Integration steps during inference (multiple of 10)",
        )
        cmd.add_argument("--quantile", type=float, default=0.95)
        cmd.add_argument(
            "--radius", type=float, help="Fixed support radius, overrides --quantile"
        )
        cmd.add_argument("--save-paths", type=int, default=0, help="Per condition")
        cmd.add_argument("--threads", type=int, default=4)
        cmd.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
    return p


def _record_inputs(args, cells, seeds, config=None):
    info = dict(
        data_sha256=fingerprint(args.data),
        seeds=seeds,
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=args.device,
        threads=args.threads,
        counts={
            f"{split}/{name}": len(group)
            for (split, name), group in cells.groups.items()
        },
    )
    if config is not None:
        info.update(checkpoint_sha256=fingerprint(args.checkpoint), config=config)
    write_json(args.output / "inputs.json", info)


def _evaluate_seed(args, cells, model, seed, sigma):
    folder = args.output / str(seed)
    report = evaluate(
        model,
        cells,
        folder,
        seed=seed,
        sigma=sigma,
        nfe=args.nfe,
        samples=args.samples,
        batch=args.batch,
        quantile=args.quantile,
        radius=args.radius,
        device=args.device,
        save_paths=args.save_paths,
    )
    write_json(folder / "metrics.json", report)
    print(seed, report["overall"], flush=True)
    return report


def _train_and_evaluate(args, cells):
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds")
    objective = Objective(
        steps=args.steps,
        sigma=args.sigma,
        bank_weight=args.bank_weight,
        end_weight=args.end_weight,
        endpoint=args.endpoint,
    )
    _record_inputs(args, cells, args.seeds)
    reports = []
    for seed in args.seeds:
        model = train(
            cells,
            args.output / str(seed),
            objective,
            updates=args.updates,
            batch=args.batch,
            lr=args.lr,
            width=args.width,
            layers=args.layers,
            seed=seed,
            device=args.device,
        )
        reports.append(_evaluate_seed(args, cells, model, seed, objective.sigma))
    return reports


def _evaluate_checkpoint(args, cells):
    model, config = restore(args.checkpoint, args.device)
    if (
        cells.names != config["names"]
        or cells.z.shape[1] != config["architecture"]["dim"]
    ):
        raise ValueError("Checkpoint and input dimensions or condition labels disagree")
    seed = config["seed"]
    sigma = config["objective"]["sigma"]
    _record_inputs(args, cells, [seed], config)
    return _evaluate_seed(args, cells, model, seed, sigma)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "synthetic":
        synthetic(args.output, args.seed)
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            "Select an empty output directory to preserve previous runs"
        )
    observation_stride(args.nfe)
    if args.samples < 2:
        raise ValueError("Use at least two samples per condition")

    cells = Cells(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads, user_api="blas"):
        if args.command == "run":
            reports = _train_and_evaluate(args, cells)
        else:
            reports = [_evaluate_checkpoint(args, cells)]
    write_json(args.output / "summary.json", summarize(reports))


if __name__ == "__main__":
    main()
