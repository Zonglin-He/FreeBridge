"""Check that the committed short-run evidence is internally consistent."""

import json
from pathlib import Path

import numpy as np
import pytest

from freebridge.cli import summarize


def test_bbbc_records():
    root = Path(__file__).resolve().parents[1] / "validation" / "bbbc"

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    inputs = read(root / "inputs.json")
    records = []
    for seed in inputs["seeds"]:
        folder = root / str(seed)
        cfg = read(folder / "config.json")
        result = read(folder / "metrics.json")
        assert cfg["seed"] == result["seed"] == seed
        assert set(cfg["names"]) == result["conditions"].keys()
        logs = (folder / "train.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(logs) == cfg["updates"]
        for i, line in enumerate(logs, 1):
            row = json.loads(line)
            assert row["step"] == i
            expected = (
                row["control"]
                + cfg["objective"]["bank_weight"] * row["support"]
                + cfg["objective"]["end_weight"] * row["endpoint"]
            )
            assert row["loss"] == pytest.approx(expected)
            assert np.isfinite(row["grad_norm"])
        for name, scores in result["conditions"].items():
            assert scores["real_test"] == inputs["counts"]["test/" + name]
            assert scores["interior_count"] == 9 * scores["generated"]
        records.append(result)
    for key, stats in read(root / "summary.json").items():
        assert summarize(records)[key] == pytest.approx(stats)
