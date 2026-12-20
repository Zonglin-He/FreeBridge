import json

import numpy as np
import pytest
import torch

from freebridge.cli import main
from freebridge.data import Cells
from freebridge.images import crops, tiles
from freebridge.metrics import frechet, kid, threshold_sq
from freebridge.sample import sample
from freebridge.train import restore


@pytest.mark.parametrize("n,d", [(5, 2), (3, 12), (3, 4)])
def test_frechet_singular_and_full(n, d):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n, d))
    assert frechet(x, x + 1) == pytest.approx(d, abs=1e-6)
    y = rng.normal(size=(n + 2, d))
    a, b = np.cov(x.T), np.cov(y.T)
    expected = (
        np.sum((x.mean(0) - y.mean(0)) ** 2)
        + np.trace(a + b)
        - 2 * np.sqrt(np.linalg.eigvals(a @ b).real.clip(0)).sum()
    )
    assert frechet(x, y) == pytest.approx(expected, abs=1e-6)


def test_kid_excludes_same_sample_diagonal():
    x = np.array([[0.0], [1.0]])
    assert kid(x, x, np.random.default_rng()) == pytest.approx(-3.5)


def test_leave_one_out_support():
    bank = torch.tensor([[0.0], [1.0], [5.0]])
    assert threshold_sq(bank, 1.0, block=2) == 16
    assert threshold_sq(bank, 0.5, block=2) == 1


def test_crops_mask_neighbors_and_zero_pad():
    rgb = np.ones((100, 100, 3))
    mask = np.zeros((100, 100), dtype=np.uint16)
    mask[:2, :2] = 3
    mask[3:6, 3:6] = 55
    a, b = list(crops(rgb, mask))
    assert a.shape == b.shape == (96, 96, 3)
    assert a.sum() == 12 and b.sum() == 27
    assert list(tiles(rgb))[0].sum() == 96 * 96 * 3


def test_field_leakage_rejected(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(
        path,
        z=np.zeros((2, 4)),
        condition=["x", "x"],
        split=["test", "train"],
        field=["same", "same"],
    )
    with pytest.raises(ValueError, match="both splits"):
        Cells(path)


def test_multiseed_checkpoint_replay(tmp_path):
    path = tmp_path / "demo.npz"
    main(["synthetic", str(path)])
    output = tmp_path / "training"
    opts = [
        "--samples",
        "17",
        "--nfe",
        "10",
        "--batch",
        "8",
        "--device",
        "cpu",
        "--save-paths",
        "9",
        "--threads",
        "1",
    ]
    main(
        [
            "run",
            str(path),
            str(output),
            "--updates",
            "3",
            "--steps",
            "3",
            "--seeds",
            "1",
            "2",
            "--width",
            "12",
            *opts,
        ]
    )
    saved = output / "1"
    assert (output / "2" / "metrics.json").exists()
    assert (output / "summary.json").exists()
    metrics = json.loads((saved / "metrics.json").read_text())
    assert metrics["conditions"]["right"]["interior_count"] == 9 * 17
    assert "moa" in metrics["overall"]
    replay = tmp_path / "eval"
    main(
        [
            "evaluate",
            str(path),
            str(replay),
            "--checkpoint",
            str(saved / "bridge.pt"),
            *opts,
        ]
    )
    assert (saved / "metrics.json").read_bytes() == (
        replay / "1" / "metrics.json"
    ).read_bytes()
    with np.load(saved / "paths-0.npz") as paths:
        assert paths.files == ["z", "times", "condition"]
        np.testing.assert_array_equal(paths["times"], np.linspace(0, 1, 11))
        assert paths["condition"].item() == "left"
        z = paths["z"]
    assert z.shape == (11, 9, 2)
    model, config = restore(saved / "bridge.pt")
    inputs = z[0, :3]
    drawn = sample(model, config, inputs, "left", nfe=20, seed=42, device="cpu")
    assert drawn.shape == (11, 3, 2)
    np.testing.assert_array_equal(drawn[0], inputs)
    assert not np.array_equal(drawn[-1], inputs)
    with pytest.raises(ValueError):
        sample(model, config, inputs, "unknown", nfe=20, seed=42, device="cpu")
    np.testing.assert_array_equal(z, np.load(replay / "1" / "paths-0.npz")["z"])
