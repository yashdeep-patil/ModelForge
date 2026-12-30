# Historical benchmark evidence

The dashboard reads frozen benchmark evidence recorded before MF-22.
Use the linked reports for the recorded configuration and scores.

| Dataset | Holdout rows | Frozen winner | Recorded holdout result |
| --- | ---: | --- | --- |
| [Adult](../reports/evaluation/adult-92f157f65cb130b7.json) | 9,756 | XGBoost | ROC AUC 0.9249, average precision 0.8241 |
| [WDBC](../reports/evaluation/wdbc-eccb75ea42bea414.json) | 114 | Logistic regression | ROC AUC 0.9977, average precision 0.9966 |
| [Auto MPG](../reports/benchmarks/auto_mpg.json) | 80 | Random forest | RMSE 2.1467 mpg, MAE 1.5767 mpg, R² 0.9143 |

The workflow uses development folds for candidate comparison and tuning.
The configuration is frozen before holdout evaluation. The Adult and WDBC
reports include the dummy baseline, label mapping, and split and fold hashes.
Their subgroup summaries are descriptive and suppress groups below 30 records.
WDBC's small holdout limits precision. Auto MPG reports error on historical
vehicle records in the target's units.

The results apply to the original datasets, splits and model versions. They
provide no evidence of performance on other populations or production traffic.
Synthetic dashboard data, portable test fixtures and the Compose smoke check
exercise workflow behavior. The historical reports should be read directly
without retraining or rescoring their holdouts.
