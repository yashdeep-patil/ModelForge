# ModelForge

**An end-to-end AutoML workbench for tabular machine learning — from CSV data to monitored predictions.**

ModelForge brings binary classification and regression into one local ML engineering workspace. It combines a Streamlit dashboard, FastAPI, scikit-learn, CPU-only XGBoost, Optuna, SHAP and MLflow. The objective is to make model development reproducible, explainable and easier to audit, not merely to maximize a score.

> **Project status:** Active development preview for trusted, single-user workspaces. A stable release and public live-training deployment have not been approved. See the [release checklist](RELEASE_CHECKLIST.md) and [dependency security review](docs/dependency-security.md).

**[Architecture](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [API guide](docs/api.md) · [Deployment](docs/deployment.md) · [Portfolio and interview guide](docs/portfolio.md)**

## Features

| Workspace | What it does |
| --- | --- |
| Overview | Summarizes workspace readiness and recorded benchmark evidence. |
| Dataset Intelligence | Validates CSVs, reserves a holdout, and profiles only the development partition. |
| Experiment Studio | Compares candidate models on fixed five-fold development CV and optionally tunes a selected candidate using bounded Optuna trials. |
| Evaluation | Displays frozen holdout metrics, confusion matrices, calibration and regression diagnostics. |
| Explainability | Shows global and individual SHAP explanations in the model output space. |
| Model Registry | Tracks MLflow versions, explicit promotion and eligible rollback. |
| Predictions | Supports single-row and batch inference from verified model bundles. |
| Monitoring | Shows aggregate inference statistics and model-specific feature drift. |

Classification candidates: Logistic Regression, Random Forest and XGBoost. Regression candidates: Ridge, Random Forest and XGBoost. Preprocessing is fitted within development folds, with numeric and categorical handling in pipelines. A dummy baseline provides a comparison point.

## Architecture

```mermaid
flowchart LR
  User[Local user] --> UI[Streamlit dashboard]
  UI --> API[FastAPI single worker]
  API --> Engine[ML training and inference]
  API --> Meta[(Application SQLite)]
  Engine --> Optuna[Bounded Optuna]
  Engine --> Bundle[Verified model bundles]
  Engine --> Tracking[(MLflow SQLite)]
  Engine --> Artifacts[MLflow artifacts]
  Engine --> SHAP[SHAP explanations]
  API --> Monitoring[Aggregate monitoring]
```

The holdout reservation is persisted, candidate selection and tuning use development folds only, and the selected configuration is frozen before holdout evaluation. See the [architecture guide](docs/architecture.md) for the complete data flow and storage boundaries.

## Historical benchmark results

| Dataset | Task | Selected model | Holdout rows | Accuracy / R² | Macro F1 / RMSE | ROC AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Adult](reports/evaluation/adult-92f157f65cb130b7.json) | Classification | XGBoost | 9,756 | 0.8729 | 0.8160 | 0.9249 |
| [WDBC](reports/evaluation/wdbc-eccb75ea42bea414.json) | Classification | Logistic Regression | 114 | 0.9825 | 0.9812 | 0.9977 |
| [Auto MPG](reports/benchmarks/auto_mpg.json) | Regression | Random Forest | 80 | 0.9143 | 2.1467 mpg | — |

These are recorded results from the original frozen holdouts, not new evaluations or claims about production performance. WDBC's small holdout limits precision and is not evidence of clinical suitability. See [benchmark methodology](docs/benchmarks.md).

## Engineering validation

- **155 portable tests passed** in the MF-22 Windows validation; Linux CI also passed the portable suite during MF-21.
- **88.18% statement coverage** (2,954 / 3,350) of the engine, API and UI in the recorded MF-22 Windows run.
- Hash-locked Windows and Linux AMD64 dependencies; repeatable synthetic tests; Docker Compose smoke testing and restart persistence validated during MF-21.
- Strict dependency audits remain enabled. One unsuppressed Pillow advisory is still a stable-release blocker; the full CI gate is not green.

See [testing and reproducibility](docs/testing.md) for scope, commands and limitations.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Interface and API | Streamlit, FastAPI, Pydantic |
| Data and modelling | Python 3.12, pandas, NumPy, scikit-learn, XGBoost CPU |
| Optimization and interpretation | Optuna, SHAP |
| Tracking and storage | MLflow, SQLite, SQLAlchemy, Alembic |
| Deployment and quality | Docker Compose, GitHub Actions, pytest, Ruff |

## Dashboard walkthrough

The eight workspaces follow the lifecycle from data inspection through monitoring. The [portfolio guide](docs/portfolio.md) contains a reproducible synthetic demo sequence. Published screenshots and a hosted demo link will be added after they have been captured and reviewed; no live public training endpoint is advertised yet.

## Run locally

ModelForge is intended for a trusted local workspace. Stable release approval
is pending because of the [Pillow advisory](docs/dependency-security.md).
See the [release checklist](RELEASE_CHECKLIST.md) for acceptance criteria.

Use Python 3.12 and the hash-locked file for your operating system. On Windows
AMD64, run these commands from the repository root for a new local workspace.
For existing databases, follow the [backup and migration instructions](docs/deployment.md#native-windows) first.

```powershell
py -3.12 -m venv .venv312
.venv312\Scripts\python.exe -m pip install --require-hashes --only-binary=:all: -r requirements.windows.lock
.venv312\Scripts\python.exe -m pip install --no-deps -e .
.venv312\Scripts\python.exe -m pip check
.venv312\Scripts\python.exe -m alembic upgrade head
# New, empty MLflow store only:
.venv312\Scripts\python.exe -m modelforge.init_mlflow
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
API does not retain filenames. Set
`MODELFORGE_DEMO_MODE=synthetic` in the dashboard process when working with
synthetic examples. It adds an illustrative-data banner. The recorded benchmark
cards still display historical results.

Open `http://127.0.0.1:8501`. See [deployment](docs/deployment.md) for Linux and
Docker startup, Codespaces port forwarding, and existing-store migrations.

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

See [architecture](docs/architecture.md), the [HTTP API](docs/api.md),
[testing and reproducibility](docs/testing.md), [troubleshooting](docs/troubleshooting.md),
and the [changelog](CHANGELOG.md). [Historical benchmark methodology](docs/benchmarks.md)
covers measured holdout results and their limitations.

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
