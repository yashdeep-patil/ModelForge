# Local HTTP API

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.
The schema is at `/openapi.json`. The API assumes a trusted local caller.

| Workflow | Endpoints |
| --- | --- |
| Status | `GET /health`, `GET /ready`, `GET /v1/services`, `GET /v1/overview` |
| Dataset | `POST /v1/datasets` with multipart field `file`, `GET /v1/datasets`, `GET /v1/datasets/{dataset_id}`, `GET /v1/datasets/{dataset_id}/structure` |
| Analytics | `POST /v1/datasets/{dataset_id}/profile` with target and split settings. Use `include_intelligence` to request development preview and chart data. |
| Experiment | `POST /v1/experiments` returns 202 after admission. Poll `GET /v1/experiments/{experiment_id}` and check its `/tracking` resource. |
| Evaluation and explanation | `GET /v1/benchmarks`, `GET /v1/experiments/{experiment_id}/residual-plot`, `POST /v1/models/{model_id}/explain` |
| Registry | `GET /v1/registry/versions`, `GET /v1/registry/aliases`, and one of `POST /v1/registry/{name}/candidate`, `/v1/registry/{name}/promote`, or `/v1/registry/{name}/rollback` |
| Predictions | `GET /v1/models/{model_id}/schema`, `POST /v1/predict` |
| Monitoring | `GET /v1/monitoring/{model_id}` |

Supply `positive_class` for a classification experiment. A conflicting
holdout reservation returns 409. Structured error responses include a
request ID. Alias updates accept `model_id`. The dashboard requires explicit
confirmation, and the API only accepts rollback to an earlier verified
version in the same registry as an existing champion.

Send 1–100 feature objects in the prediction request's `rows` field. Select
a model using `model_id` or using `registry_name` together with the
`candidate` or `champion` alias. Use the schema endpoint for feature names
and types. Batch CSVs in the dashboard are converted to JSON rows.
See [monitoring](monitoring.md) for thresholds and data handling.

## Synthetic request examples

For a synthetic uploaded CSV with feature columns `x` and `kind` and a
numeric target named `target`, submit this JSON to
`POST /v1/datasets/{dataset_id}/profile`. Use the ID returned by the upload.

```json
{
  "target_column": "target",
  "task_type": "regression",
  "include_intelligence": true
}
```

After training a regression model with that feature schema and promoting it
in `modelforge-regression`, submit this batch to `POST /v1/predict`.
A single-row request uses the same body with one array element.

```json
{
  "registry_name": "modelforge-regression",
  "alias": "champion",
  "rows": [
    {"x": 10, "kind": "a"},
    {"x": 12, "kind": "b"}
  ]
}
```
