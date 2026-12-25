# Local API and database

The API is a local, single-user demonstration. Install the pinned dependencies,
set `MODELFORGE_DATABASE_URL`, run `.venv312\Scripts\python.exe -m alembic upgrade head`,
then run `.venv312\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000`.
SQLite (`sqlite:///runtime/modelforge.db`) is the default. Create the runtime
directory before running migrations. Interactive endpoint documentation is at `/docs`.

When `MODELFORGE_DATABASE_URL` is unset, both the API and Alembic use the
default SQLite file; a running SQL Server is not selected automatically.
Back up an existing database, then run `python -m alembic current` and
`python -m alembic upgrade head` in the same environment and working directory
used to start Uvicorn. `/ready` compares the recorded Alembic revision with
the migration heads and returns HTTP 503 when a migration is required. This
revision check cannot detect manual schema changes made outside Alembic.

For Microsoft SQL Server, install Microsoft ODBC Driver 18 (matching Python's
architecture) and configure a `mssql+pyodbc` SQLAlchemy URL via the environment.
Windows integrated authentication uses `Trusted_Connection=yes`; require
`Encrypt=yes` and a valid certificate. A local self-signed development server
can use `TrustServerCertificate=yes` only with localhost, a loopback address,
or the current computer's hostname. Do not use this exception for remote servers. URL-encode ODBC
connection strings, for example using `urllib.parse.quote_plus`. Never commit
database URLs containing credentials or machine-specific settings.
Linux also needs the Microsoft ODBC Driver 18 package and unixODBC installed at
the operating-system level; installing pyodbc alone does not install the driver.

For example, in the backend PowerShell terminal, replace the placeholders and
set the URL before running Alembic and Uvicorn:

```powershell
$odbc = 'DRIVER={ODBC Driver 18 for SQL Server};SERVER=<SERVER>\<INSTANCE>;DATABASE=<DATABASE>;Trusted_Connection=yes;Encrypt=yes'
$env:MODELFORGE_DATABASE_URL = 'mssql+pyodbc:///?odbc_connect=' + [uri]::EscapeDataString($odbc)
.venv312\Scripts\python.exe -m alembic current
.venv312\Scripts\python.exe -m alembic upgrade head
.venv312\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

For a local self-signed server only, append `;TrustServerCertificate=yes` to the
ODBC string. The Streamlit terminal does not need database credentials.

Upload CSV with multipart form field `file`, then submit its dataset ID, target,
task type and run configuration to `/v1/experiments`. Poll the experiment until
it completes; use its model ID with `/v1/predict`. Raw prediction rows are not
stored in prediction events. Training evaluates a newly uploaded dataset's
holdout once through the existing engine; it does not revisit earlier runs.

The `active_experiment` singleton row is acquired in the same transaction as the
queued experiment. SQL constraints enforce a single active slot. BackgroundTasks
is in-process and non-durable: run exactly one server worker, and do not start a
second API process against the same database. Startup marks queued/running jobs
interrupted and releases the slot. A process crash can leave an unpublished or
orphaned file, requiring administrator cleanup. This API has no authentication;
do not expose it to an untrusted network. Protect runtime directories and model
bundles from untrusted modification. Checksums do not make joblib safe to load
from an untrusted source. Uploaded model binaries are not accepted.

## MLflow tracking and registry

The API tracks new runs in a separate SQLite database at `runtime/mlflow.db`
and writes local artifacts beneath `runtime/mlflow-artifacts`. Set
`MODELFORGE_MLFLOW_TRACKING_URI` to a different local SQLite URI or a loopback
MLflow server. Do not reuse the application database. The standalone
`run_automl` function accepts an `MLflowTracker` through its `tracker` argument;
without one, it preserves its existing untracked behavior.

To inspect the default store, start a local server (from the repository root):

```
.venv312\Scripts\python.exe -m mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///runtime/mlflow.db --default-artifact-root ./runtime/mlflow-artifacts
```

Tracking stores numeric summaries, hyperparameters, hashes and provenance,
but not CSV files, prediction inputs, target labels or feature names in
reports. A bounded development-only explanation records sample counts, output
space and additivity error; it may be marked failed or skipped. MLflow's saved
sklearn model necessarily contains learned statistics and categories, which
can be sensitive even without raw rows. Restrict access to the MLflow database,
artifact directory and server; neither the API nor MLflow is authenticated.

`GET /v1/experiments/{id}/tracking` returns a run reference and
`GET /v1/registry/versions` lists verified registered versions. Set a
candidate with `POST /v1/registry/{name}/candidate`; promote or roll back a
champion with `/promote` or `/rollback`, each using `{"model_id": "..."}`.
For alias inference, send `registry_name` and `alias` instead of `model_id` to
`/v1/predict`. Both paths still load the existing trusted bundle. Every
registered version is checked against independently stored bundle and MLflow
model checksums; out-of-band changes fail verification. MLflow itself permits
administrators to mutate artifacts and tags, so filesystem access controls are
required; checksum enforcement detects changes but does not make pickle safe.

The Streamlit dashboard uses `GET /v1/overview`, `GET /v1/services`, `GET /v1/datasets`, dataset
`/structure` and `/profile` views, `GET /v1/models/{id}/schema`,
`GET /v1/registry/aliases`, and `POST /v1/models/{id}/explain`. Profiling and
explanation reconstruct the deterministic split and use development rows only;
explanation checks the saved dataset and split hashes before loading samples.
`GET /v1/benchmarks` exposes recorded MF-09 and MF-12 summaries without rerunning
holdouts, and the residual-plot endpoint serves a recorded regression plot.
The overview counts all models known to the application database. The service
health check reports MLflow availability separately from API/database status.

MLflow and the application database cannot share a transaction. The application
records the MLflow run ID early and only marks an experiment complete after
registration and application-database persistence succeed. A crash or database
error can leave a failed experiment, orphan bundle, orphan registry version, or
an alias present in only one store. The registry listing rejects unmatched
versions; alias operations and alias predictions reject disagreements. Stop the
single API worker, inspect the run ID, version, bundle manifest and hashes, and
reconcile the stores under administrator control before retrying. Never repair
by simply trusting an unverified model. Back up both databases and artifact
directories together. No automatic orphan deletion or distributed rollback is
attempted.

For an alias disagreement, compare `registry_aliases` and its referenced
`model_artifacts` row with the corresponding MLflow alias. Verify the bundle,
registered version, run ID and both recorded checksums first. An administrator
can then restore the MLflow alias to the application database's verified
version and retry. For an orphan version, inspect its run and bundle and decide
whether to restore the application reference or remove the orphan under a
documented administrative procedure; do not discard evidence automatically.
