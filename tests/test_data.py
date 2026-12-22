import io

import pytest

from modelforge.config import AppConfig, load_config
from modelforge.data import ValidationError, load_and_validate_csv


def _csv(rows: str) -> bytes:
    return ("id,feature,target\n" + rows).encode()


def test_csv_validation_rejects_invalid_target_and_headers() -> None:
    with pytest.raises(ValidationError, match="target column"):
        load_and_validate_csv(_csv("1,a,A\n2,b,B\n" * 3), target_column="missing")
    with pytest.raises(ValidationError, match="duplicate column"):
        load_and_validate_csv(b"feature,feature,target\na,b,A\n", target_column="target")
    with pytest.raises(ValidationError, match="UTF-8"):
        load_and_validate_csv(b"x,target\n\xff,A\n", target_column="target")


def test_csv_limits_and_explicit_exclusions(tmp_path) -> None:
    config = AppConfig(max_csv_bytes=20, max_rows=5, max_columns=3)
    with pytest.raises(ValidationError, match="byte upload"):
        load_and_validate_csv(_csv("1,a,A\n2,b,B\n"), target_column="target", config=config)
    valid = _csv(
        "1,a,A\n2,b,A\n3,c,A\n4,d,A\n5,e,A\n"
        "6,f,B\n7,g,B\n8,h,B\n9,i,B\n10,j,B\n"
    )
    with pytest.raises(ValidationError, match="row limit"):
        load_and_validate_csv(valid, target_column="target", config=AppConfig(max_rows=5))
    data = load_and_validate_csv(valid, target_column="target", excluded_columns=["id"])
    assert "id" not in data.feature_columns
    assert "id" in load_and_validate_csv(valid, target_column="target").feature_columns


def test_empty_malformed_missing_targets_and_no_features() -> None:
    with pytest.raises(ValidationError, match="empty"):
        load_and_validate_csv(b"", target_column="target")
    with pytest.raises(ValidationError, match="Malformed"):
        load_and_validate_csv(b"x,target\n\"bad,A", target_column="target")
    with pytest.raises(ValidationError, match="missing labels"):
        load_and_validate_csv(b"x,target\na,A\nb,\nc,B\nd,A\ne,B\nf,A\ng,B\nh,A\ni,B\nj,A\n", target_column="target")
    with pytest.raises(ValidationError, match="No usable"):
        load_and_validate_csv(
            b"id,target\n1,A\n2,A\n3,A\n4,A\n5,A\n6,B\n7,B\n8,B\n9,B\n10,B\n",
            target_column="target",
            excluded_columns=["id"],
        )


def test_config_loader(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("random_seed: 42\nholdout_fraction: 0.2\ncv_folds: 5\nmax_csv_bytes: 100\nmax_rows: 10\nmax_columns: 3\n")
    assert load_config(path) == AppConfig(42, 0.2, 5, 100, 10, 3)
