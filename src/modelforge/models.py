"""Model factories shared by reproducible ModelForge training runs."""

from sklearn.dummy import DummyClassifier


def make_most_frequent_dummy() -> DummyClassifier:
    """Create the feature-agnostic baseline classifier used by MF-05."""

    return DummyClassifier(strategy="most_frequent")
