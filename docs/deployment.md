# SQLite deployment

MF-15D supersedes MF-15C. SQLite is the only supported runtime database
technology. MSSQL databases, backups and past integration evidence are retained
as historical material and are not accessed or modified by the new runtime.

```mermaid
flowchart LR
  UI[Streamlit] --> API[FastAPI single worker]
  API --> APP[(SQLite application metadata)]
  API --> MLF[(SQLite MLflow metadata)]
  API --> ART[Trusted artifact storage]
  UI -. optional UI .-> MLFLOW[MLflow server]
  MLFLOW --> MLF
  MLFLOW --> ART
```

Both stores default to `runtime/modelforge.db` and `runtime/mlflow.db`, and the
trusted uploads, models and artifacts remain under `runtime/`. To change the
location set `MODELFORGE_RUNTIME_ROOT`; optional individual database URLs must
be separate local file-backed SQLite URLs. The API uses WAL, foreign keys and a
30-second busy timeout. SQLite permits concurrent readers but serializes writers;
WAL needs a local filesystem and is unsuitable for shared network filesystems.
Run exactly one API process. MLflow and application updates are not a single
transaction. Neither service provides authentication: bind to loopback and do
not expose this local demonstration to untrusted users or networks.

## Native Windows

Use Python 3.12 and `.venv312`. Before migrations make consistent SQLite online
backups of both stores and preserve the corresponding artifact directory. From
the repository root run `.venv312\Scripts\python.exe -m alembic current` then
`.venv312\Scripts\python.exe -m alembic upgrade head`. For an existing MLflow
store verify its migration head before upgrading; do not initialize over it.
For a new empty store, `.venv312\Scripts\python.exe -m modelforge.init_mlflow`
initializes it and refuses existing tables. Start the API with
`.\scripts\start_backend.ps1`, the dashboard with
`.\scripts\start_dashboard.ps1`, and optionally MLflow with
`.venv312\Scripts\python.exe -m modelforge.mlflow_server` in separate terminals.
Stop foreground processes with Ctrl+C. Keep all local configuration and secrets
out of Git. The current security audit still reports unresolved advisories.

## Docker Compose

The Linux AMD64 image uses the existing Linux lock and runs as a non-root user.
Docker Desktop must be running. Compose uses one persistent named volume for
both distinct database files and trusted artifacts; it does not start an external
database service. The API and MLflow share a network namespace with Streamlit,
and the published ports are bound to 127.0.0.1. Review backups before migration.
The current Windows and Linux lock files have had the unused `pyodbc` entry
removed but have not yet been regenerated and verified in clean environments.
The MF-18 advisory findings remain unresolved; do not treat this as a
security-accepted release.
For a new empty volume, after building the image:

```powershell
docker compose config --quiet
docker compose build
docker compose run --rm --no-deps api python -m alembic upgrade head
docker compose run --rm --no-deps api python -m modelforge.init_mlflow
docker compose up -d
```

For an existing volume, back up both databases and artifacts, inspect the MLflow
schema, and never run the empty-store initializer on existing data. Stop services
with `docker compose down` without `-v`. A new volume does not import native
Windows stores, existing models, or MLflow metadata. Do not copy or overwrite
historical artifacts without separately verifying their references and checksums.
The image excludes private reports, datasets and model binaries. Existing
historical benchmark cards are not embedded in the image. Docker build and live
container health must be verified when the engine is available; base image and
OS package versions are not digest pinned.

## CI and limitations

Portable CI runs with isolated SQLite test stores. The old MSSQL integration
workflow is archived and not active; its test evidence is retained. SQLite
concurrency is limited to a single writer, and crash recovery or alias updates
across the two databases may require manual reconciliation. Keep backups,
restrict runtime file access, and do not treat joblib checksums as a defense
against an untrusted artifact writer.
