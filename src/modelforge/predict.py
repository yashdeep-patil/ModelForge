"""Batch inference on a verified, trusted local model bundle."""
from __future__ import annotations

import math
import time
import pandas as pd
from .data import ValidationError
from .preprocess import FeatureSchema, validate_inference_features


def prepare_inference_frame(bundle: dict, rows: list[dict]) -> pd.DataFrame:
    """Validate and normalize raw input identically for inference and explanation."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100 or not all(isinstance(row, dict) for row in rows):
        raise ValidationError("Request must contain between 1 and 100 row objects")
    schema_data = bundle["schema"]
    expected = set(schema_data["feature_names"])
    for row in rows:
        if set(row) != expected:
            raise ValidationError("Each row must contain exactly the required features")
        for key, kind in schema_data["feature_kinds"]:
            value = row[key]
            if value is None:
                continue
            if kind == "numeric":
                try:
                    finite = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                except OverflowError:
                    finite = False
                if not finite:
                    raise ValidationError(f"Invalid numeric value for {key}")
            if kind == "categorical" and not isinstance(value, str):
                raise ValidationError(f"Invalid categorical value for {key}")
            if kind == "boolean" and not isinstance(value, bool):
                raise ValidationError(f"Invalid boolean value for {key}")
    frame = pd.DataFrame(rows)
    for name, kind in schema_data["feature_kinds"]:
        if kind == "boolean":
            frame[name] = frame[name].astype("boolean")
        elif kind == "numeric":
            frame[name] = pd.to_numeric(frame[name]).astype(float)
    schema = FeatureSchema(tuple(schema_data["feature_names"]), tuple(tuple(x) for x in schema_data["feature_kinds"]))
    return validate_inference_features(frame, schema)


def predict_batch(bundle: dict, rows: list[dict]) -> dict:
    """Predict up to 100 raw rows without persisting input data."""
    frame = prepare_inference_frame(bundle, rows)
    schema_data = bundle["schema"]
    pipeline = bundle["pipeline"]
    if schema_data.get("task_type", "classification") == "regression":
        started = time.perf_counter()
        predictions = pipeline.predict(frame)
        return {"predictions": [float(value) for value in predictions], "duration_ms": (time.perf_counter() - started) * 1000, "task_type": "regression"}
    mapping = schema_data["label_mapping"]
    inverse = {v: k for k, v in mapping.items()}
    positive = mapping[schema_data["positive_class"]]
    original_labels = schema_data.get("original_labels")
    if original_labels is not None:
        if len(original_labels) != 2:
            raise ValueError("Invalid original class labels")
        inverse = dict(enumerate(original_labels))
    classes = list(pipeline.classes_)
    if len(classes) != 2 or set(classes) != set(inverse) or positive not in classes:
        raise ValueError("Model class mapping is inconsistent")
    started = time.perf_counter()
    labels = pipeline.predict(frame)
    probabilities = pipeline.predict_proba(frame)[:, classes.index(positive)]
    elapsed = (time.perf_counter() - started) * 1000
    return {"predictions": [{"label": inverse[int(label)], "positive_probability": float(probability)} for label, probability in zip(labels, probabilities)], "positive_class": inverse[positive], "duration_ms": elapsed}
