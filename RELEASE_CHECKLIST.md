# Release checklist

**Stable release approval is pending.** Both platform locks contain Pillow
13.0.0. See the [security review](docs/dependency-security.md) for the
advisory and acceptance gate.

## Automated checks

- [ ] Record final portable tests, Ruff, `pip check`, `git diff --check`
  and statement coverage for the reviewed revision.
- [ ] Verify clean Windows and Linux installs, Docker build, Compose smoke,
  and container restart persistence for the release candidate.
- [ ] Verify preserved benchmark records, model bundles, runtime databases
  and five private audit files.
- [ ] Verify a compatible patched Pillow release, regenerate both platform
  locks and pass both strict audits without exclusions.

## Manual Codespaces checks

Use private forwarded ports and disposable synthetic datasets and stores.
Use [deployment instructions](docs/deployment.md) to start services.

- [ ] Overview shows readiness and explicitly labels synthetic data.
- [ ] Dataset Intelligence shows development-only preview, distributions
  and correlations. Switching datasets clears stale target selection.
- [ ] Experiment Studio runs classification and regression and records
  bounded Optuna trials.
- [ ] Evaluation follows the selected experiment and renders both task types.
- [ ] Explainability renders global and row-level SHAP outputs where supported.
- [ ] Model Registry shows MLflow records, asks for explicit confirmation,
  and only permits eligible rollback to an earlier version.
- [ ] Predictions accepts a single row and a batch for each task type.
- [ ] Monitoring reports insufficient samples before the threshold and drift
  after sufficient deliberately shifted synthetic inputs.
- [ ] Restart the disposable stack and confirm experiment state, aliases,
  model inference and persisted monitoring. Verify the frozen benchmark cards.

Record evidence and obtain review before tagging or publishing.
