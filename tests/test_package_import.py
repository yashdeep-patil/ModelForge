"""Packaging smoke tests for ModelForge."""

import modelforge


def test_modelforge_imports() -> None:
    assert modelforge.__version__ == "0.1.0"
