# ModelForge

ModelForge is a local AutoML workspace for binary classification and regression.
Its Streamlit dashboard talks to a FastAPI service, which validates uploaded
CSV files, reserves a holdout, compares models on development folds, and
publishes verified bundles for inference. MLflow records experiments and model
versions. The dashboard displays recorded results and bounded SHAP explanations.

## Run locally

For container deployment, SQLite prerequisites, and CI limitations, see
[docs/deployment.md](docs/deployment.md). Docker and live SQLite acceptance are
environment-dependent and must be verified before use.
Dependency advisories, infrastructure checks, coverage and release criteria
remain under review; the current working tree is not yet accepted for release.

Use Python 3.12 and install the pinned dependencies from `requirements.in`.
On Windows, using the existing `.venv312` environment:

```powershell
.venv312\Scripts\python.exe -m pip install -r requirements.in
.venv312\Scripts\python.exe -m pip install --no-deps -e .
# Back up existing stores, then apply application migrations.
.venv312\Scripts\python.exe -m alembic upgrade head
# For a new, empty MLflow store only; never initialize over existing data:
# .venv312\Scripts\python.exe -m modelforge.init_mlflow
.\scripts\start_backend.ps1
```

In a second terminal:

```powershell
.\scripts\start_dashboard.ps1
```

The runtime uses separate local SQLite databases for application metadata and
MLflow, by default `runtime/modelforge.db` and `runtime/mlflow.db`. Back up both
databases before running either migration system. Configuration, the local tracking server,
and registry recovery are documented in [docs/backend.md](docs/backend.md).
The former MSSQL architecture is superseded; its historical evidence remains
untouched. Set
`MODELFORGE_API_URL` to a loopback API URL if it is not on port 8000.
Uploaded filenames and optional display names are kept only for the current
dashboard session; existing datasets use generic date-based labels because the
API does not retain filenames. For a workspace containing synthetic examples,
set `MODELFORGE_DEMO_MODE=synthetic` to show an illustrative-data banner.

## Workflow

1. Upload a CSV and select its target and any excluded columns.
2. Validate and profile the development partition after the holdout is reserved.
3. Configure classification or regression candidates and optional bounded tuning.
4. Follow the background run, inspect CV results and the frozen holdout evaluation.
5. Review explanations, register aliases, and predict with a verified model.

Recorded Adult, WDBC and Auto MPG benchmark results are labelled as historical evidence.
The monitoring page shows aggregate operational statistics and model-specific
feature drift; its assumptions and limitations are in
[docs/monitoring.md](docs/monitoring.md). The local API and MLflow server have no authentication and
must not be exposed to an untrusted network. The background worker is
single-process and non-durable. Model bundles and MLflow artifacts must be
access-controlled; checksums do not make untrusted serialized models safe.

## Repository layout

- `ui/` — API-backed Streamlit pages and shared presentation components.
- `api/` — FastAPI endpoints and dashboard views.
- `src/modelforge/` — validation, training, evaluation, artifacts and inference.
- `migrations/` — versioned application database migrations.
- `tests/` — synthetic unit and integration tests.
- `reports/` — recorded experiment evidence and dashboard screenshots.

The original legacy modules remain in the repository for attribution and
historical context; the dashboard does not call their training workflow.

## Acknowledgements

ModelForge is a derivative work based on [AutoML-Platform](https://github.com/ashikaas/AutoML-Platform) by Ashika Srivastava. We acknowledge the original author for the foundational structure of this application.

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE).
