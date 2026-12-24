import pytest

from modelforge.data import ValidationError, load_and_validate_csv
from modelforge.models import make_regressor


def test_regression_validation_rejects_constant_and_nonfinite():
    with pytest.raises(ValidationError, match="constant"):
        load_and_validate_csv(b"x,y\n1,2\n2,2\n3,2\n4,2\n5,2\n6,2\n7,2\n", target_column="y", task_type="regression")
    with pytest.raises(ValidationError, match="finite"):
        load_and_validate_csv(b"x,y\n1,inf\n2,3\n", target_column="y", task_type="regression")


def test_regression_target_and_factory():
    data = load_and_validate_csv(b"x,y\n1,1.5\n2,2.5\n3,3.5\n4,4.5\n5,5.5\n6,6.5\n7,7.5\n", target_column="y", task_type="regression")
    assert data.target.iloc[0] == 1.5
    assert make_regressor("dummy", {}).strategy == "mean"
    assert make_regressor("random_forest", {}).n_jobs == 2
