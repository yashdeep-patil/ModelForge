# Troubleshooting

| Symptom | Check |
| --- | --- |
| API readiness fails | Confirm both SQLite paths and migration heads. Back up both stores before migration. Use the MLflow initializer only with an empty tracking store. |
| Dashboard cannot reach the API | Check `http://127.0.0.1:8000/health` and verify `MODELFORGE_API_URL` from the Streamlit process. |
| Dataset profile returns 409 | Use the original target, task and exclusions for that CSV. Preserve uploads and their holdout reservations. |
| Run was interrupted | Verify single-worker operation. Review the persisted status, then submit the experiment again with the original split. |
| Registry or bundle verification fails | Stop alias writes and compare the application and MLflow records and artifact hashes before reconciling from trusted storage. |
| Drift sample is insufficient | Verify the selected model and the count of usable feature values. Pending feature counts are persisted after at least 30 successful rows. |
| Compose state is missing | Check the Compose project and named volume. Use `docker compose down` without `-v` to preserve the volume. |
| Strict audit fails | Read the advisory ID and compare it with the [security review](dependency-security.md). The Pillow finding keeps stable release approval pending. |

See [deployment](deployment.md) for migration, backup and startup commands.
