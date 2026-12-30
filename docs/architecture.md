# Architecture

ModelForge runs as a local, single-user AutoML workspace. Streamlit calls a
single-worker FastAPI process that admits experiments, tracks job status and
runs inference. MLflow has independent SQLite metadata and artifact storage.

```mermaid
flowchart LR
    Browser[Local browser] --> Streamlit
    Streamlit --> API[FastAPI]
    API --> AppDB[(Application SQLite)]
    API --> CSV[Uploads and holdout reservations]
    API --> Engine[Training and inference]
    Engine --> Bundles[Verified bundles]
    Engine --> Tracking[(MLflow SQLite)]
    Engine --> Artifacts[MLflow artifacts]
    Browser --> MLflow[Optional MLflow server and UI]
    MLflow --> Tracking
    MLflow --> Artifacts
```

```mermaid
flowchart TD
    Input[UTF-8 CSV] --> Split[Validate and reserve split]
    Split --> Dev[Development partition]
    Split --> Holdout[Reserved holdout]
    Dev --> Analytics[Preview, distributions and correlations]
    Dev --> CV[Cross-validation and bounded Optuna]
    CV --> Freeze[Freeze configuration]
    Freeze --> Score[Final evaluation]
    Holdout --> Score
    Score --> Register[Register verified bundle]
    Register --> Predict[Predict]
    Predict --> Monitor[Aggregate monitoring]
```

Reservations are keyed by upload digest and persist across restarts.
Profiling and experiment creation reject incompatible split settings.
Shutting down an active worker leaves interrupted jobs that must be submitted
again. Application and tracking updates use independent transactions.
Back up both databases with their uploads, reservations and artifacts. See
[deployment and migration instructions](deployment.md).
