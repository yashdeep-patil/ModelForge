"""Bounded SHAP explanations for trusted, already-fitted model bundles.

Contributions explain model output, not causation. Binary logistic and XGBoost
outputs are log-odds; random forest outputs are probabilities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBClassifier, XGBRegressor, DMatrix

from .preprocess import FeatureSchema, validate_inference_features


def feature_mapping(transformer):
    """Map transformed columns to raw inputs using fitted encoder output counts."""
    names = transformer.get_feature_names_out().tolist()
    mapping = []
    for name, pipeline, columns in transformer.transformers_:
        if name == "remainder":
            continue
        if name == "numeric":
            mapping.extend(columns)
        elif name == "categorical":
            encoder = pipeline.named_steps["onehot"]
            for column, count in zip(columns, encoder._n_features_outs):
                mapping.extend([column] * count)
        else:
            raise ValueError(f"Unsupported transformer {name}")
    if len(mapping) != len(names):
        raise ValueError("Transformed feature mapping mismatch")
    return names, mapping


def aggregate(values, mapping):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != len(mapping):
        raise ValueError("SHAP dimensions do not match transformed features")
    keys = list(dict.fromkeys(mapping))
    return keys, np.column_stack([values[:, [i for i, item in enumerate(mapping) if item == key]].sum(axis=1) for key in keys])


def explain(bundle, background, samples):
    """Explain at most 100 background and 200 sample rows in model output space."""
    if not 1 <= len(background) <= 100 or not 1 <= len(samples) <= 200:
        raise ValueError("Background must contain 1–100 rows and samples 1–200 rows")
    schema = bundle["schema"]
    contract = FeatureSchema(tuple(schema["feature_names"]), tuple(tuple(x) for x in schema["feature_kinds"]))
    pipeline = bundle["pipeline"]
    prep, model = pipeline.named_steps["preprocess"], pipeline.named_steps["estimator"]
    names, mapping = feature_mapping(prep)
    bg = prep.transform(validate_inference_features(background, contract))
    x = prep.transform(validate_inference_features(samples, contract))
    if x.shape[1] != len(names) or bg.shape[1] != len(names):
        raise ValueError("Preprocessed feature order or dimensions are inconsistent")
    regression = schema.get("task_type", "classification") == "regression"
    if regression:
        pos = 1
    else:
        classes = list(model.classes_)
        positive = schema["label_mapping"][schema["positive_class"]]
        if len(classes) != 2 or positive not in classes:
            raise ValueError("Invalid positive-class mapping")
        pos = classes.index(positive)
    if isinstance(model, (XGBClassifier, XGBRegressor)):
        # Preserve sparse missing-value semantics used by the fitted pipeline.
        booster = model.get_booster()
        if booster.num_features() != len(names):
            raise ValueError("Booster feature count does not match preprocessing")
        if booster.feature_names is not None and booster.feature_names != names:
            raise ValueError("Booster feature ordering does not match preprocessing")
        matrix = DMatrix(x, feature_names=booster.feature_names)
        contributions = np.asarray(booster.predict(matrix, pred_contribs=True))
        margins = np.asarray(booster.predict(matrix, output_margin=True))
        if contributions.shape != (len(samples), len(names) + 1) or margins.shape != (len(samples),):
            raise ValueError("Unexpected binary contribution or margin dimensions")
        direction = 1 if pos == 1 else -1
        values, base = direction * contributions[:, :-1], direction * contributions[:, -1]
        expected_output = direction * margins
        output_space = "prediction" if regression else "log_odds"
        if not regression:
            expected_probability = 1.0 / (1.0 + np.exp(-expected_output))
            if not np.allclose(expected_probability, model.predict_proba(x)[:, pos], atol=1e-6, rtol=1e-5):
                raise ValueError("Positive-class probability orientation mismatch")
    elif isinstance(model, (LogisticRegression, Ridge)):
        bg = bg.toarray() if sparse.issparse(bg) else np.asarray(bg)
        x = x.toarray() if sparse.issparse(x) else np.asarray(x)
        engine = shap.LinearExplainer(model, bg)
        output_space = "prediction" if regression else "log_odds"
        expected_output = np.asarray(model.predict(x) if regression else model.decision_function(x)) * (1 if pos == 1 else -1)
    elif isinstance(model, (RandomForestClassifier, RandomForestRegressor)):
        bg = np.asarray(bg.toarray() if sparse.issparse(bg) else bg, dtype=np.float32)
        x = np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=np.float32)
        engine = shap.TreeExplainer(model, model_output="raw") if regression else shap.TreeExplainer(model, data=bg, model_output="raw")
        output_space = "prediction" if regression else "probability"
        expected_output = np.asarray(model.predict(x) if regression else model.predict_proba(x)[:, pos])
    else:
        raise ValueError("Unsupported estimator for SHAP")
    if not isinstance(model, (XGBClassifier, XGBRegressor)):
        explanation = engine(x, check_additivity=False) if isinstance(model, (RandomForestClassifier, RandomForestRegressor)) else engine(x)
        values, base = np.asarray(explanation.values), np.asarray(explanation.base_values)
        if values.ndim == 3:
            values = values[:, :, pos]
            if base.ndim == 2:
                base = base[:, pos]
        elif pos == 0:
            values, base = -values, -base
    base = np.broadcast_to(base, (x.shape[0],))
    error = float(np.max(np.abs(base + values.sum(axis=1) - expected_output)))
    if not np.allclose(base + values.sum(axis=1), expected_output, atol=1e-4, rtol=1e-4):
        raise ValueError(f"SHAP additivity check failed: {error}")
    raw_names, aggregated = aggregate(values, mapping)
    return {"feature_names": names, "feature_mapping": mapping, "values": values, "base_values": base, "transformed": x.toarray() if sparse.issparse(x) else np.asarray(x), "original_features": raw_names, "aggregated_values": aggregated, "output_space": output_space, "positive_class": schema.get("positive_class"), "max_additivity_error": error}
