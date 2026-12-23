"""Model factories shared by reproducible ModelForge training runs."""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

DEFAULT_PARAMETERS = {"logistic_regression": {"C": 1.0, "class_weight": None}, "random_forest": {"n_estimators": 100, "max_depth": 15}, "xgboost": {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1}}


def make_classifier(algorithm: str, parameters: dict):
    """Build a seeded CPU classifier with at most two training threads."""
    if algorithm == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=42, **parameters)
    if algorithm == "random_forest":
        return RandomForestClassifier(random_state=42, n_jobs=2, **parameters)
    if algorithm == "xgboost":
        return XGBClassifier(random_state=42, n_jobs=2, device="cpu", tree_method="hist", **parameters)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def make_most_frequent_dummy() -> DummyClassifier:
    """Create the feature-agnostic baseline classifier used by MF-05."""

    return DummyClassifier(strategy="most_frequent")
