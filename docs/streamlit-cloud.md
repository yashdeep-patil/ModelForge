# Streamlit Community Cloud demo

MF-24 provides a separate synthetic demo entry point for Community Cloud.
The full workspace still runs through FastAPI, Streamlit, SQLite and MLflow
using the [local and Docker deployment guide](deployment.md).

## Proposed configuration

| Setting | Value |
| --- | --- |
| GitHub repository | `yashdeep-patil/ModelForge` |
| Branch | `deploy/streamlit-cloud` |
| Main file path | `public_demo/streamlit_app.py` |
| Python version | 3.12 in Advanced settings |
| Dependencies | `public_demo/requirements.txt`, the hashed Linux AMD64 wheel set |
| Secrets and service credentials | None |
| Browser title | ModelForge \| AutoML and MLOps Demo |

Use the free Community Cloud tier with the required GitHub and Streamlit
accounts. The demo requires no paid service, external API key or payment
details. Select the branch and entry point only after the change is approved
and the [publication gates](#publication-gates) pass. The entry point
directory's requirements take precedence over the full-stack files.
[Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) ·
[Dependency file discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

The browser title and visible description identify the project and its
synthetic scope. Community Cloud controls the public URL and hosting metadata.
A reachable public URL and search indexing require a separate post-approval
check.

## Local preview and verification

Use a Python 3.12 environment on Linux AMD64. The app can start from the
repository root without installing ModelForge's package or its backend
services.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r public_demo/requirements.txt
python -m pip check
python -m streamlit run public_demo/streamlit_app.py --server.address 127.0.0.1
```

The repository's full test environment also runs the demo tests. After
installing the full-stack platform lock, run the following from the root.

```bash
python -m pytest tests/test_public_demo.py -q -ra
ruff check public_demo tests/test_public_demo.py
git diff --check
```

Regenerate the demo lock with uv 0.11.16 after reviewing changes to its inputs
or the full-stack dependency constraints.

```bash
uv pip compile public_demo/requirements.in --constraint requirements.lock \
  --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
  --only-binary :all: --generate-hashes --no-header --no-annotate \
  -o public_demo/requirements.txt
```

## Local acceptance evidence

MF-24 passed local functional acceptance on 2026-12-31. Linux AMD64
(Python 3.12.13) installed all 62 demo packages from hash-verified binary
wheels. The separate full-stack Linux environment passed all 159 portable
tests, including the four demo tests. Ruff, pip check, and git diff --check
passed. All 26 protected file hashes matched the local baseline.

A private loopback browser test exercised classification, regression, two
Optuna trials per task, SHAP, single and batch prediction, and drift
monitoring. Two independent sessions retained separate models. Concurrent
training was rejected, and the four-attempt cap applied only to the session
that reached it. The guarded run recorded zero accesses to protected paths
or SQLite. The Linux Streamlit process peaked at 354.2 MiB RSS in this
two-session run.

## Public demo limits

- Each task uses 160 generated rows and three synthetic features. The app
  previews up to ten development rows and reports final holdout metrics
  separately from tuning and prediction. Historical reports and private
  datasets are outside the demo.
- Logistic regression and ridge use the existing five-fold training
  workflow. Optional Optuna tuning allows two trials within a 20-second soft
  budget. An active estimator fit, dependency import, or artifact operation
  can outlast the budget. One training or SHAP job runs per process,
  with no queue and at least ten seconds between admissions.
- Each browser session can attempt four training runs and keeps one model.
  Each model can attempt one SHAP calculation with 16 development background
  rows and eight development samples. Each model accepts up to 12 requests
  for one or 32 generated prediction rows. Feature drift uses aggregate
  counts and displays insufficient data below the existing 30-row threshold.
- All controls select fixed presets. The demo has no upload widget, raw
  data entry, model import, artifact download, database connection, or
  MLflow registry controls. It reloads only the bundle made during its own
  training in a temporary directory, which is removed before returning the
  model to session memory. State is ephemeral and can be lost on disconnect
  or restart. Only work admission is shared across sessions.
- Limits constrain app-level work per process and session. They provide no
  per-visitor identity or platform-level traffic control. Community Cloud
  may throttle, sleep or restart the app under load.

## Publication gates

The demo lock includes Pillow 13.0.0. On 2026-12-31 local time, PyPI still
listed 13.0.0. The maintainers identify 13.1.0 as the fix for
GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940). The demo accepts no images and does
not call ImageMath. Regression diagnostics use only images generated
internally from synthetic data. The dependency finding remains active.
Strict audits each reported this one finding in the demo, Linux full-stack,
and Windows full-stack locks. Publication approval remains pending.
[PyPI](https://pypi.org/project/Pillow/#history) ·
[GitHub advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)

Before publishing, verify a compatible patched wheel, regenerate and audit
the demo lock without exclusions, and run a clean Linux installation.
Exercise both tasks in a private review environment and check startup
memory, cold-start time, concurrent requests and session isolation. Obtain
approval before setting a public URL or submitting it for indexing. The
[release checklist](../RELEASE_CHECKLIST.md) tracks the full-stack release.
