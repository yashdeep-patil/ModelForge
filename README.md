# ModelForge

ModelForge is a local AutoML workspace for binary classification and regression.
Its Streamlit dashboard talks to a FastAPI service, which validates uploaded
CSV files, reserves a holdout, compares models on development folds, and
publishes verified bundles for inference. MLflow records experiments and model
versions. The dashboard displays recorded results and bounded SHAP explanations.

## Run locally

Use Python 3.12 and install the pinned dependencies from `requirements.in`.
On Windows, using the existing `.venv312` environment:

```powershell
.venv312\Scripts\python.exe -m pip install -r requirements.in
.venv312\Scripts\python.exe -m pip install --no-deps -e .
New-Item -ItemType Directory -Force runtime
.venv312\Scripts\python.exe -m alembic current
.venv312\Scripts\python.exe -m alembic upgrade head
.venv312\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
.venv312\Scripts\python.exe -m streamlit run app.py
```

The API and Alembic default to `runtime/modelforge.db` when
`MODELFORGE_DATABASE_URL` is unset. Run Alembic in the same terminal and with
the same database URL as the API; back up existing databases before upgrading.
An online SQL Server instance is not selected automatically. Optional SQL Server configuration, the
separate MLflow store, the local tracking server, registry recovery, and ODBC
requirements are documented in [docs/backend.md](docs/backend.md). Set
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
The monitoring page shows available operational statistics; drift detection is
not implemented. The local API and MLflow server have no authentication and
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
