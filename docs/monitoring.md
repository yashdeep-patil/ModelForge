# Model monitoring

Each registered model version has a reference built from the validated,
hash-verified development partition and its saved feature schema. The reference
does not use target values or fit on the holdout. Existing models are profiled
on first monitoring use if their source dataset and split remain available.
Bundles are not modified. Run the application Alembic migration before use.

`GET /v1/monitoring/{model_id}` reports per-model requests, successfully
processed rows, inference p50/p95, errors, daily activity, and aggregate drift.
For identifiable models it counts inference/validation and registry-verification
failures; malformed HTTP bodies and requests with unknown models cannot be
attributed to a model. Successful inference latency measures model prediction,
not full HTTP latency. No input rows are logged or persisted.

Feature statistics are fixed-bin counts rather than raw inputs. To avoid storing
single-request feature distributions, a single application worker buffers counts
until at least 30 successful rows are accumulated, then persists an aggregate.
Pending counts are lost if that worker restarts or crashes. The dashboard's
feature sample count therefore can lag the processed-row count. Aggregates,
reference categories, and model artifacts may still reveal sensitive patterns;
restrict database and artifact access. There is no retention policy yet.

Numerical bins use development quantiles (constant features have separate bins
around the constant) with open-ended tails. PSI compares smoothed reference and
current bin proportions. The displayed KS is the maximum difference between
the two empirical cumulative distributions at those bin boundaries: a binned
approximation, not the exact two-sample statistic or a p-value. Categorical
features use reference categories plus an unseen bucket. Missing rates are
compared separately. All-missing or too-small nonmissing samples are explicitly
marked insufficient unless a missing-rate alert already applies.

Defaults are at least 30 reference and current rows; PSI warning/critical
thresholds 0.10/0.25, binned KS 0.10/0.20, absolute missing-rate change
0.10/0.20, and unseen-category proportion 0.05/0.20. Override via the endpoint's
`min_samples`, `psi_warning`, `psi_critical`, `ks_warning`, `ks_critical`,
`missing_warning`, `missing_critical`, `unseen_warning` and `unseen_critical`
query parameters. These are heuristic defaults, not universal statistical
significance levels. Daily alerts use aggregates persisted on that date;
the main feature report uses all persisted observations for that model.

Drift identifies changes in input distributions; it does not establish a loss
of accuracy, prove causality, or trigger retraining. Actual performance requires
reliable labels and a separate evaluation process.
