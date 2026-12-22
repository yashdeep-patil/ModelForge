"""Download and document ModelForge's immutable raw benchmark datasets.

Only source-format normalization happens here: question-mark sentinels become
nulls and target labels are canonicalized.  This module deliberately does not
impute, encode, scale, split, or train on either dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from ucimlrepo import fetch_ucirepo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_README = PROJECT_ROOT / "data" / "README.md"


@dataclass(frozen=True)
class DatasetSpec:
    """The source-specific checks that prevent accidental dataset substitution."""

    key: str
    uci_id: int
    expected_labels: frozenset[str]
    expected_rows: int
    expected_columns: int
    citation: str
    url: str
    doi: str
    requires_identifier_check: bool = False


ADULT = DatasetSpec(
    key="adult",
    uci_id=2,
    expected_labels=frozenset({"<=50K", ">50K"}),
    expected_rows=48_842,
    expected_columns=15,
    citation="Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository.",
    url="https://archive.ics.uci.edu/dataset/2/adult",
    doi="https://doi.org/10.24432/C5XW20",
)

WDBC = DatasetSpec(
    key="wdbc",
    uci_id=17,
    expected_labels=frozenset({"B", "M"}),
    expected_rows=569,
    expected_columns=31,
    citation=(
        "Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). "
        "Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository."
    ),
    url="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
    doi="https://doi.org/10.24432/C5DW2B",
    requires_identifier_check=True,
)


def normalize_target(target: pd.Series) -> pd.Series:
    """Return a nullable string target with surrounding space and final dots removed."""

    return target.astype("string").str.strip().str.rstrip(".")


def replace_question_marks(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace only question-mark missing-value sentinels; do not impute values."""

    return frame.replace(r"^\s*\?\s*$", pd.NA, regex=True)


def _single_target(targets: pd.DataFrame) -> pd.Series:
    if targets is None or targets.shape[1] != 1:
        raise ValueError("UCI dataset must provide exactly one target column")
    return normalize_target(targets.iloc[:, 0]).rename("target")


def _validate_wdbc_identifiers(dataset: Any) -> list[str]:
    """Verify WDBC's identifiers from UCI metadata before excluding them."""

    variables = dataset.variables
    if not {"name", "role"}.issubset(variables.columns):
        raise ValueError("UCI metadata does not expose variable names and roles")

    identifier_columns = variables.loc[
        variables["role"].eq("ID"), "name"
    ].tolist()
    if identifier_columns != ["ID"]:
        raise ValueError(f"Unexpected WDBC identifier metadata: {identifier_columns!r}")

    ids = dataset.data.ids
    if ids is None or list(ids.columns) != identifier_columns:
        raise ValueError("WDBC identifier data does not match UCI metadata")
    return identifier_columns


def prepare_dataset(dataset: Any, spec: DatasetSpec) -> pd.DataFrame:
    """Validate and combine UCI feature and target partitions into one raw table."""

    if spec.requires_identifier_check:
        identifier_columns = _validate_wdbc_identifiers(dataset)
    else:
        identifier_columns = []

    features = replace_question_marks(dataset.data.features.copy())
    if set(identifier_columns).intersection(features.columns):
        raise ValueError("Identifier columns must not be included in saved features")

    target = _single_target(dataset.data.targets)
    labels = frozenset(target.dropna().unique().tolist())
    if labels != spec.expected_labels:
        raise ValueError(
            f"Unexpected {spec.key} target labels: {sorted(labels)!r}; "
            f"expected {sorted(spec.expected_labels)!r}"
        )

    prepared = features.assign(target=target)
    if prepared.shape != (spec.expected_rows, spec.expected_columns):
        raise ValueError(
            f"Unexpected {spec.key} shape: {prepared.shape!r}; "
            f"expected {(spec.expected_rows, spec.expected_columns)!r}"
        )
    if "target" not in prepared or set(identifier_columns).intersection(prepared.columns):
        raise ValueError("Prepared dataset has an invalid target or identifier column")
    return prepared


def sha256_file(path: Path) -> str:
    """Calculate the SHA-256 digest of the final CSV bytes."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def profile_dataset(frame: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Build JSON-serializable provenance and integrity metadata for a CSV."""

    try:
        display_path = path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        display_path = str(path)
    return {
        "path": display_path,
        "sha256": sha256_file(path),
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "dtypes": {name: str(dtype) for name, dtype in frame.dtypes.items()},
        "class_distribution": {
            str(label): int(count)
            for label, count in frame["target"].value_counts(dropna=False).sort_index().items()
        },
        "missing_values": {name: int(count) for name, count in frame.isna().sum().items()},
    }


def write_data_readme(report: dict[str, Any], retrieved_on: date) -> None:
    """Record the exact retrieval, source, license, transformations, and profiles."""

    lines = [
        "# ModelForge raw datasets",
        "",
        "The CSVs in `data/raw/` are source datasets for later development work. "
        "They are ignored by Git and are recreated with `python scripts/download_datasets.py`.",
        "",
        "## Retrieval and provenance",
        "",
    ]
    for spec in (ADULT, WDBC):
        profile = report[spec.key]
        lines.extend(
            [
                f"### {spec.key.upper()}",
                "",
                f"- Official UCI source: {spec.url}",
                f"- Citation: {spec.citation}",
                f"- DOI: {spec.doi}",
                "- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
                f"- Retrieved: {retrieved_on.isoformat()}",
                f"- CSV: `{profile['path']}`",
                f"- SHA-256: `{profile['sha256']}`",
                f"- Shape: {profile['rows']} rows x {profile['columns']} columns",
                f"- Dtypes: `{json.dumps(profile['dtypes'], sort_keys=True)}`",
                f"- Class distribution: `{json.dumps(profile['class_distribution'], sort_keys=True)}`",
                f"- Missing values: `{json.dumps(profile['missing_values'], sort_keys=True)}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Transformations applied during retrieval",
            "",
            "- Combined UCI-provided feature and target partitions, renaming the target to `target`.",
            "- Stripped target-label whitespace and trailing periods.",
            "- Converted literal question-mark missing-value sentinels to null values; no imputation was performed.",
            "- Verified Adult targets are `<=50K` and `>50K` and WDBC targets are `B` and `M`.",
            "- Verified WDBC metadata declares `ID` as an identifier and excluded it from the saved CSV.",
            "- No imputation, encoding, scaling, train/test splitting, exploratory analysis, or model training was performed.",
            "",
        ]
    )
    DATA_README.write_text("\n".join(lines), encoding="utf-8")


def download_all() -> dict[str, Any]:
    """Fetch, validate, save, profile, and document both official UCI datasets."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for spec in (ADULT, WDBC):
        dataset = fetch_ucirepo(id=spec.uci_id)
        frame = prepare_dataset(dataset, spec)
        output = RAW_DATA_DIR / f"{spec.key}.csv"
        frame.to_csv(output, index=False)
        report[spec.key] = profile_dataset(frame, output)

    write_data_readme(report, date.today())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(download_all(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
