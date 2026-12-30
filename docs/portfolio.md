# ModelForge portfolio and interview guide

This guide describes the implemented workspace, a reproducible private demonstration and the remaining publication gates. The project is derived from [AutoML-Platform by Ashika Srivastava](https://github.com/ashikaas/AutoML-Platform); see the repository README and license.

## One-minute explanation

ModelForge is a local AutoML and MLOps workbench for classification and regression. Instead of manually repeating preprocessing, training, model selection and deployment steps, users can upload a CSV and follow a controlled workflow. The system reserves the holdout before development analysis, compares candidate pipelines on the same five folds, optionally tunes the selected candidate using Optuna, then evaluates the frozen configuration on the holdout. FastAPI serves verified models for prediction; MLflow tracks experiments and model versions. SHAP explanations and feature-drift monitoring help users understand model behavior and input changes. It is a single-user engineering workspace, not a multi-tenant production service.

## Demonstration sequence

Use a private Codespace or local isolated runtime, following [deployment instructions](deployment.md). Use synthetic inputs; never import historical holdouts or confidential data into the demo.

| Step | Show | Explain |
| --- | --- | --- |
| 1 | Overview and Dataset Intelligence | CSV schema, target, development-only profiling and reserved holdout |
| 2 | Experiment Studio | Same five development folds, dummy baseline, model comparison, bounded Optuna trials |
| 3 | Evaluation | Frozen holdout results, classification metrics or regression residuals |
| 4 | Explainability | Global and row-level SHAP, output-space interpretation, not causation |
| 5 | Model Registry | Explicit promotion and eligible rollback, verified artifacts |
| 6 | Predictions | Single-row and feature-only CSV inference |
| 7 | Monitoring | Request/row counts, inference duration, feature drift and sample thresholds |
| 8 | MLflow | Recorded experiments, metrics and registered versions through private access |

Repeat the sequence with a small synthetic regression dataset if time permits. Show the existing frozen benchmark reports separately rather than retraining them. The historical figures are linked in [benchmark methodology](benchmarks.md).

### Screenshot publication checklist

- Start a disposable synthetic workspace and enable the synthetic-data banner.
- Capture populated views at the actual current revision: dataset profile, experiment leaderboard, evaluation, SHAP, registry, predictions and monitoring.
- The existing `scripts/capture_dashboard.py` is a read-only heading capture tool, not a populated-state or acceptance check. It writes to the private capture directory. Review every screenshot manually.
- Crop browser chrome and remove account details, private URLs, local paths, credentials, identifiers and personal data.
- Only publish approved synthetic images under a dedicated public documentation directory; add accurate alt text and captions to the README. Do not unignore private reports wholesale.
- Do not upload the private audit files, model bundles, runtime databases, uploaded datasets or historical holdout rows.

## Interview discussion

| Question | Talking point |
| --- | --- |
| Why use a separate holdout? | Development CV is used for model selection and tuning; the reserved holdout is for final evaluation after configuration freeze. |
| How do you avoid leakage? | Split before feature profiling and fit preprocessing inside development cross-validation folds. Persist and validate the reservation. |
| Why several estimators? | Linear models are useful baselines, while random forests and boosted trees can capture nonlinear relationships. Select by the task metric rather than by assumption. |
| Why Optuna? | Bounded trials search hyperparameters using development CV and a soft budget; holdout results are not selection criteria. |
| Why macro F1 or RMSE? | Macro F1 weights class-level F1 equally; RMSE measures regression errors in target units and penalizes large errors. |
| What does SHAP tell you? | How features contribute to a prediction relative to a reference. It is not a causal intervention or necessarily a probability-space change. |
| What is feature drift? | Input distributions changing relative to a reference. It is not proof of worse prediction performance, particularly without outcome labels. |
| Why MLflow and SQLite? | Experiment and model tracking with simple local persistence; independent stores, single-writer constraints and backup/recovery requirements. |
| What would you change for a public service? | Authentication, authorization, tenant isolation, durable jobs, quotas, network boundaries, secure artifact storage, backups, observability and a cleared dependency audit. |

## Portfolio copy

Suggested resume bullets (verify that you can explain each contribution):

- Extended an AutoML workspace into a reproducible classification and regression pipeline using FastAPI, Streamlit, scikit-learn, XGBoost and five-fold development cross-validation with reserved holdouts.
- Integrated bounded Optuna tuning, SHAP explanations, MLflow model versioning and aggregate feature-drift monitoring; recorded historical ROC-AUC of 0.9249 on Adult and 0.9977 on WDBC.
- Validated the workspace with 155 passing portable tests and 88.18% statement coverage across the core engine, API and UI in the recorded MF-22 Windows run; verified Docker-based synthetic inference and restart persistence in MF-21.

Suggested LinkedIn project description: ModelForge is an end-to-end local AutoML and MLOps workspace for tabular classification and regression. It connects data validation, leakage-aware model selection, bounded hyperparameter optimization, frozen holdout evaluation, explainability, model registration, inference and drift monitoring. The project includes reproducible benchmark evidence, API and deployment documentation, and automated validation. GitHub: https://github.com/yashdeep-patil/ModelForge. Public live deployment is not yet available.

## Public hosting preparation

The intended public portfolio surface is a static, read-only project page with approved screenshots, recorded aggregate metrics and links to the repository. It can use a free hosting subdomain, or a student domain if eligible. Do not describe static recorded results as live training. Configure descriptive titles, text content, canonical URL, sitemap and robots rules for the actual deployed URL; request indexing in Search Console after verifying ownership. Search visibility is not guaranteed.

The separate full application can be evaluated on an Oracle Cloud Always Free VM if the account is eligible and capacity is available. The documented Compose and dependency locks target AMD64. Ampere A1 is ARM64: do not assume that the existing digest-pinned image or hash-locked wheels are compatible. Before selecting it, verify all binary wheels and image manifests for ARM64, generate a separate reviewed lock if required, and run clean installation, dependency audit, portable tests and isolated Compose smoke/persistence tests. Do not weaken dependency checks or overwrite the existing AMD64 locks.

### Deployment gates

1. Create an Always Free account and confirm that the planned VM, storage and networking stay within the free allocation; do not upgrade to paid billing for this portfolio plan.
2. Verify platform compatibility with disposable synthetic data. Provision persistent local storage, restricted SSH, firewall controls and backups; keep API, MLflow and Streamlit bound to loopback for private access.
3. Resolve the open dependency advisory and complete the [release checklist](../RELEASE_CHECKLIST.md).
4. Before exposing any live application externally, implement authentication, authorization, rate and upload limits, resource quotas, secret management and session/data isolation appropriate to the public threat model. Keep FastAPI and MLflow private behind the application boundary. Do not expose untrusted model serialization paths.
5. Separately deploy a read-only portfolio site, verify HTTPS and public visibility, and submit its actual URL for indexing.

No cloud resource, DNS record, public demo or stable release is represented as deployed by this document.
