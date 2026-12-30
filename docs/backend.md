# Local API and SQLite databases

MF-15D supersedes the earlier MSSQL-only architecture. The local single-user
application now uses SQLAlchemy and separate file-backed SQLite databases:
`runtime/modelforge.db` for application metadata and `runtime/mlflow.db` for
MLflow tracking and registry. SQLite is appropriate for this local portfolio
workflow, but it has one writer at a time and is not a multi-host database.
Use one API worker; background tasks are in-process and non-durable.

`MODELFORGE_RUNTIME_ROOT` changes the default runtime directory. Optional
`MODELFORGE_DATABASE_URL` and `MODELFORGE_MLFLOW_TRACKING_URI` must name
separate local file-backed SQLite URLs. Application connections enable foreign
keys, WAL, and a 30-second busy timeout. MLflow server connections have their
own SQLite connection lifecycle; WAL is persistent but connection-level settings
must not be assumed identical. Keep the runtime directory on a local filesystem.

Back up both databases with SQLite's online backup API before migrations; copy
trusted artifacts and preserve the association between metadata and artifacts.
Run `python -m alembic current` and `python -m alembic upgrade head` for the
application store. MLflow has an independent migration history. For a genuinely
new, empty tracking store use `python -m modelforge.init_mlflow`; the initializer
refuses a store containing tables or views. For an existing store, verify its
backup and revision before `python -m mlflow db upgrade <tracking-url>`.
Never initialize over an existing database. `/ready` compares both schema heads.

The API, Streamlit, and MLflow are local demonstrations without authentication;
do not expose them to untrusted users or networks. Trusted model bundles and
MLflow artifacts must be protected from untrusted writers. Checksums do not make
pickle/joblib safe for untrusted model files. Prediction inputs are not logged.
Model monitoring aggregates can reveal sensitive patterns and may lose pending
counts on restart; see [monitoring.md](monitoring.md).

Dataset profiling records a holdout split digest in the runtime
`holdout-reservations` directory before returning any analysis. Back up this
directory alongside the application database and uploads. Both profile formats
share the reservation, including byte-identical re-uploads. Profiles and new
experiments that would use a different split return HTTP 409. For uploads with
older experiments, profiling must agree with their splits before a reservation
can be created. The profile request and response formats otherwise stay the
same, and the reservation stores no row values or indices.

MLflow and application database updates are not one distributed transaction.
A crash can leave an orphaned bundle, registry version, or alias mismatch.
Stop the worker, inspect independent hashes and run references, and reconcile
under administrator control; never silently delete evidence. The locally
excluded engineering diary and prior MSSQL reports remain historical evidence.

`scripts/smoke_dashboard.py` checks read-only contracts against a running local
API; it does not prove database identity or run training. `scripts/capture_dashboard.py`
captures page headings to ignored private reports and requires Node and Edge on
Windows. Screenshots may contain private data; review before sharing.

## Dashboard cross-validation

ModelForge uses five development folds for both task types. The API uses the
default `AppConfig`, and Experiment Studio displays the fixed fold count.
Candidate and Optuna scores use the same development folds. Final evaluation
uses the reserved holdout after the configuration is frozen.

A configurable fold count would need an optional, bounded field shared by
profiling and experiment requests, with five as the default for existing
clients. Dataset validation and splitting would need to check development
size, classification class and group support, and regression fold feasibility
for the requested count. Candidate training, the dummy baseline, and both
Optuna paths would need to consume the same validated folds, including removal
of the classification tuner’s exact-five guard. Persist the setting in the
experiment configuration, split and fold manifests, and tracked provenance
so their hashes reflect the chosen folds. Existing artifacts should remain
readable under their original manifests. Test backward compatibility, invalid
counts, reproducibility, class and group isolation, rare-class failures,
regression fold sizes, manifest hashes, and holdout exclusion before exposing
the setting in the dashboard.
