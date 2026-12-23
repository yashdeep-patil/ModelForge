"""Candidate experiment provenance checks."""
import json
from pathlib import Path

import pytest

from scripts.run_candidates import run


def test_rejects_dataset_hash_mismatch(tmp_path: Path) -> None:
    dataset = tmp_path / "data.csv"
    dataset.write_text("feature,target\n" + "".join(f"{i},{i % 2}\n" for i in range(40)))
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"dataset_hash": "wrong", "split_hash": "wrong"}))
    with pytest.raises(ValueError, match="hash"):
        run(dataset, baseline, tmp_path / "report.json")
