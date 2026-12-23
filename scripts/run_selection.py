"""Generate provisional CV leaderboards without touching holdout scores."""
import json
from pathlib import Path

from modelforge.data import load_and_validate_csv
from modelforge.selection import rank_candidates
from modelforge.split import split_dataset
from modelforge.train import _canonical_hash

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    for name, data, baseline_name in [("adult", "data/processed/adult_demo_clean.csv", "adult_demo_16bfe613109e_13697ec5abaa.baseline.json"), ("wdbc", "data/raw/wdbc.csv", "wdbc_f0c6e9cfd653_522968664eaa.baseline.json")]:
        baseline_path = ROOT / "reports/baseline" / baseline_name
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        candidates = json.loads((ROOT / "reports/candidates" / f"{name}.json").read_text(encoding="utf-8"))
        dataset = load_and_validate_csv(ROOT / data, target_column="target")
        split = split_dataset(dataset)
        folds = json.loads((baseline_path.parent / baseline["fold_manifest"]).read_text(encoding="utf-8"))
        fold_hash = folds.pop("cv_fold_hash")
        if dataset.dataset_hash != baseline["dataset_hash"] or split.manifest["split_hash"] != baseline["split_hash"] or _canonical_hash(folds) != fold_hash or fold_hash != baseline["cv_fold_hash"] or folds["development_row_ids"] != split.manifest["development_row_ids"]:
            raise ValueError("Dataset, split or fold provenance verification failed")
        report = rank_candidates(baseline, candidates)
        report["limitation"] = "Provisional default candidates; tuning must precede final model freeze."
        report["experiment_provenance"] = candidates.get("provenance")
        report["experiment_configuration_hash"] = candidates.get("configuration_hash")
        destination = ROOT / "reports/selection" / f"{name}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(name, report["selected"], flush=True)


if __name__ == "__main__":
    main()
