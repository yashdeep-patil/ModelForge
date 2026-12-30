"""Local file-backed SQLite runtime configuration."""
from pathlib import Path
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


def sqlite_url(path: Path) -> str:
    return f"sqlite:///{Path(path).resolve().as_posix()}?timeout=30"


def validate_runtime_databases(application: str | None, tracking: str | None, *, isolated_test: bool = False) -> None:
    del isolated_test
    if not application or not tracking:
        raise ValueError("Application and tracking SQLite URLs are required")
    paths = []
    for value in (application, tracking):
        try:
            url = make_url(value)
        except ArgumentError as exc:
            raise ValueError("Invalid SQLite database URL") from exc
        if url.drivername not in {"sqlite", "sqlite+pysqlite"} or not url.database or url.database == ":memory:" or set(url.query) - {"timeout"}:
            raise ValueError("Runtime databases must be separate local file-backed SQLite URLs")
        if "timeout" in url.query:
            try:
                if not 1 <= float(url.query["timeout"]) <= 60:
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError("SQLite timeout must be between 1 and 60 seconds") from None
        paths.append(Path(url.database).resolve())
    if paths[0] == paths[1] or (paths[0].exists() and paths[1].exists() and paths[0].samefile(paths[1])):
        raise ValueError("Application and MLflow databases must be separate")
