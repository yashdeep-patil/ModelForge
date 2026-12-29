"""Coordinate dashboard analysis with split reservations in the local API."""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import HTTPException
from sqlalchemy import select

from modelforge.config import AppConfig
from modelforge.data import ValidationError, load_and_validate_csv
from modelforge.database import Dataset, Experiment
from modelforge.split import split_dataset


def read_upload(root, dataset):
    if dataset.path != dataset.id + ".csv":
        raise HTTPException(500, "Invalid stored dataset path")
    path = root / "uploads" / dataset.path
    if path.is_symlink() or not path.is_file():
        raise HTTPException(409, "Stored dataset is unavailable")
    limit = AppConfig().max_csv_bytes
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit or hashlib.sha256(payload).hexdigest() != dataset.sha256:
        raise HTTPException(409, "Stored dataset integrity check failed")
    return payload


def split_upload(payload, target_column, excluded_columns, task_type):
    dataset = load_and_validate_csv(payload, target_column=target_column,
                                    excluded_columns=excluded_columns, task_type=task_type)
    if task_type == "classification" and any(
        isinstance(label, float) and not math.isfinite(label) for label in dataset.target.unique().tolist()
    ):
        raise ValidationError("Classification target labels must be finite when numeric")
    return dataset, split_dataset(dataset)


class HoldoutReservations:
    """Persist only split digests, under the API's existing single-worker contract."""

    def __init__(self, root):
        self.directory = root / "holdout-reservations"
        self.lock = threading.RLock()

    def path(self, dataset_hash):
        if not re.fullmatch(r"[a-f0-9]{64}", dataset_hash):
            raise HTTPException(409, "Stored dataset digest is invalid")
        return self.directory / f"{dataset_hash}.txt"

    def recorded_split(self, dataset_hash):
        try:
            with self.path(dataset_hash).open("r", encoding="ascii") as stream:
                digest = stream.read(65)
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError) as exc:
            raise HTTPException(409, "The dataset's holdout reservation cannot be read") from exc
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise HTTPException(409, "The dataset's holdout reservation is invalid")
        return digest

    def reserve_profile(self, session, dataset_hash, payload, split_hash, configuration):
        """Check legacy and in-flight runs before recording a reservation."""
        with self.lock:
            recorded = self.recorded_split(dataset_hash)
            if recorded is not None:
                if recorded != split_hash:
                    raise HTTPException(409, "This CSV already has a different reserved holdout. Use the original split settings.")
                return

            checked = {configuration: split_hash}
            past = session.scalars(
                select(Experiment).join(Dataset).where(Dataset.sha256 == dataset_hash)
            )
            for experiment in past:
                try:
                    if experiment.status == "completed":
                        previous = json.loads(experiment.result_json or "{}")["split_hash"]
                    else:
                        config = json.loads(experiment.config_json)
                        key = (config["target_column"], tuple(sorted(set(config.get("excluded_columns", [])))),
                               config.get("task_type", "classification"))
                        if key not in checked:
                            _, split = split_upload(payload, *key)
                            checked[key] = split.manifest["split_hash"]
                        previous = checked[key]
                except (KeyError, TypeError, ValueError) as exc:
                    raise HTTPException(409, "An earlier experiment's holdout could not be verified for this CSV.") from exc
                if previous != split_hash:
                    raise HTTPException(409, "An experiment for this CSV uses a different holdout. Development analysis is unavailable for these split settings.")

            self.directory.mkdir(exist_ok=True)
            temporary = None
            try:
                with NamedTemporaryFile(mode="w", encoding="ascii", dir=self.directory, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(split_hash)
                temporary.replace(self.path(dataset_hash))
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
