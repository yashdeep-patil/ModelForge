"""UCI Auto MPG (ID 9), CC BY 4.0; DOI: 10.24432/C5859H."""
from pathlib import Path
import json
from ucimlrepo import fetch_ucirepo
from modelforge.service import RunConfig, run_automl

ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = fetch_ucirepo(id=9)
    frame = dataset.data.features.copy()
    frame["target"] = dataset.data.targets.iloc[:, 0]
    path = ROOT / "data/raw/auto_mpg.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    result = run_automl(path, target_column="target", config=RunConfig(task_type="regression", candidates=("ridge", "random_forest", "xgboost"), tune=True, tuning_trials=3, budget_seconds=600), run_root=ROOT / "runtime/runs", model_root=ROOT / "runtime/models")
    print(json.dumps({"run_id": result["run_id"], "selected": result["selected"], "evaluation": result["evaluation"], "tuning": result["tuning"]}, indent=2))


if __name__ == "__main__":
    main()
