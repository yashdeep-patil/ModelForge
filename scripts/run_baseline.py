"""Run development-only reproducible DummyClassifier baselines."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from modelforge.config import AppConfig, load_config
from modelforge.data import load_and_validate_csv
from modelforge.split import split_dataset
from modelforge.train import create_stratified_folds, run_dummy_cross_validation, save_fold_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "baseline"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _versions() -> dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "modelforge": importlib.metadata.version("modelforge")}


def run_baseline(dataset_path: str | Path, *, dataset_name: str, output_dir: str | Path = DEFAULT_OUTPUT_DIR,
                 config: AppConfig = AppConfig()) -> tuple[dict[str, Any], Path]:
    """Save a development-only baseline report; the holdout is never scored here."""

    validated = load_and_validate_csv(dataset_path, target_column="target", config=config)
    dataset_split = split_dataset(validated, config=config)
    folds = create_stratified_folds(dataset_split.development, target_column="target",
                                    row_ids=dataset_split.manifest["development_row_ids"], config=config)
    output = Path(output_dir)
    stem = f"{dataset_name}_{validated.dataset_hash[:12]}_{dataset_split.manifest['split_hash'][:12]}"
    folds_path = output / f"{stem}.folds.json"
    save_fold_manifest(folds, folds_path)
    report: dict[str, Any] = {
        "report_version": 1, "dataset_name": dataset_name, "dataset_hash": validated.dataset_hash,
        "split_hash": dataset_split.manifest["split_hash"], "cv_fold_hash": folds["cv_fold_hash"],
        "fold_manifest": folds_path.name, "configuration": asdict(config), "dependency_versions": _versions(),
        "git_commit": _git_commit(),
        "development": {"rows": len(dataset_split.development), "class_counts": dataset_split.manifest["development_class_counts"]},
        "holdout": {"rows": len(dataset_split.holdout), "class_counts": dataset_split.manifest["holdout_class_counts"], "used_for_model_selection": False},
        "baseline": run_dummy_cross_validation(dataset_split.development, target_column="target", fold_manifest=folds),
    }
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / f"{stem}.baseline.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adult-path", type=Path, default=PROJECT_ROOT / "data" / "processed" / "adult_demo_clean.csv")
    parser.add_argument("--wdbc-path", type=Path, default=PROJECT_ROOT / "data" / "raw" / "wdbc.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    results = []
    for name, path in (("adult_demo", args.adult_path), ("wdbc", args.wdbc_path)):
        report, report_path = run_baseline(path, dataset_name=name, output_dir=args.output_dir, config=config)
        results.append({"dataset": name, "report": str(report_path), "cv_fold_hash": report["cv_fold_hash"]})
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
