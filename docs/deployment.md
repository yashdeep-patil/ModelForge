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

The Linux AMD64 image uses the hash-locked Linux dependencies and a
digest-pinned Python 3.12 base. Runtime services use UID 10001, read-only
root filesystems, temporary storage under `/tmp`, and a writable runtime
volume where needed.
Docker Desktop must be running. Compose uses one persistent named volume for
both distinct database files and trusted artifacts; it does not start an external
database service. The API and MLflow share a network namespace with Streamlit,
and the published ports are bound to 127.0.0.1. Review backups before migration.
Run the explicit migration service with the API and MLflow stopped. It
upgrades the application schema and initializes only a genuinely empty
MLflow database. For an existing MLflow database it runs the versioned
MLflow migration command. Back up the two databases, model artifacts, and
holdout reservations before migrating an existing volume.

```powershell
docker compose config --quiet
docker compose build
docker compose run --rm --no-deps migrate
docker compose up -d --wait
```

For an existing volume, back up both databases and artifacts, inspect the MLflow
schema, and never run the empty-store initializer on existing data. Stop services
with `docker compose down` without `-v`. A new volume does not import native
Windows stores, existing models, or MLflow metadata. Do not copy or overwrite
historical artifacts without separately verifying their references and checksums.
The image excludes private reports, datasets and model binaries. Existing
historical benchmark cards are not embedded in the image. OS packages are
resolved from the base image's Debian repositories at build time.

Run the synthetic smoke check from Linux or Windows with Docker and the
platform lock installed:

```bash
python scripts/smoke_compose.py
```

It builds a uniquely named project, allocates loopback-only ports, checks
all three services, trains and predicts on synthetic data, and recreates
the containers to verify persistence. The script stops its own project and
keeps its isolated volume.

## CI and limitations

Portable CI uses Ubuntu 24.04 and Python 3.12.16. The official Actions
Python build manifest lists this exact x64 combination. A fixed Ubuntu
release prevents the `ubuntu-latest` runner transition from breaking
interpreter setup.

CI uses the hash-locked Linux dependencies, records JUnit and
coverage artifacts, scans both platform locks, and verifies the Compose
stack with isolated SQLite stores. The old MSSQL integration
workflow is archived and not active; its test evidence is retained. SQLite
concurrency is limited to a single writer, and crash recovery or alias updates
across the two databases may require manual reconciliation. Keep backups,
restrict runtime file access, and do not treat joblib checksums as a defense
against an untrusted artifact writer.
