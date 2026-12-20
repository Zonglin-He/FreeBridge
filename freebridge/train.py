"""Train one model per seed and serialize the input schema with its parameters."""

import json
from dataclasses import asdict

import torch

from .dynamics import Drift


def train_step(
    model, optimizer, objective, source, target, condition_ids, *, noise, step
):
    """Run one Adam update and return scalar diagnostics without the autograd graph."""
    optimizer.zero_grad(set_to_none=True)
    terms = objective(model, source, target, condition_ids, generator=noise)
    if not torch.isfinite(terms["loss"]):
        raise FloatingPointError(f"Nonfinite objective at step {step}")
    terms["loss"].backward()
    # Infinite threshold checks and reports the norm without clipping finite gradients.
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), float("inf"), error_if_nonfinite=True
    )
    optimizer.step()
    return dict(
        step=step,
        grad_norm=norm.item(),
        **{name: value.item() for name, value in terms.items()},
    )


def train(cells, output, objective, *, updates, batch, lr, width, layers, seed, device):
    """Fit one seed. Keep initialization, endpoint draws and SDE noise independent."""
    if min(updates, batch) < 1:
        raise ValueError("Training requires positive updates and batch size")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed + 1)
    noise = torch.Generator(device=device).manual_seed(seed + 2)
    architecture = dict(
        dim=cells.z.shape[1], conditions=len(cells.names), width=width, layers=layers
    )
    model = Drift(**architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    config = dict(
        architecture=architecture,
        objective=asdict(objective),
        seed=seed,
        names=cells.names,
        updates=updates,
        batch=batch,
        lr=lr,
    )
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, updates + 1):
            source, target, condition_ids = cells.batch(batch, device, sampler)
            record = train_step(
                model,
                optimizer,
                objective,
                source,
                target,
                condition_ids,
                noise=noise,
                step=step,
            )
            print(json.dumps(record), file=log, flush=True)
            if step in (1, updates) or step % 100 == 0:
                print(record, flush=True)
    torch.save(dict(config=config, state=model.state_dict()), output / "bridge.pt")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return model.eval()


def restore(path, device="cpu"):
    """Restore weights, architecture and the name-to-condition mapping for inference."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    model = Drift(**config["architecture"])
    model.load_state_dict(saved["state"])
    return model.eval().to(device), config
