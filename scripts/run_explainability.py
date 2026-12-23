"""Explain published models using bounded development samples and synthetic rows."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from modelforge.artifacts import load_bundle
from modelforge.data import load_and_validate_csv
from modelforge.explain import explain
from modelforge.train import _canonical_hash

ROOT = Path(__file__).resolve().parents[1]


def run(name, model_id, dataset_path, baseline_name):
    started = time.perf_counter()
    bundle = load_bundle(ROOT / "runtime/models", model_id)
    dataset = load_and_validate_csv(ROOT / dataset_path, target_column="target")
    baseline_path = ROOT / "reports/baseline" / baseline_name
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    folds = json.loads((baseline_path.parent / baseline["fold_manifest"]).read_text(encoding="utf-8"))
    fold_hash = folds.pop("cv_fold_hash")
    if dataset.dataset_hash != bundle["manifest"]["dataset_hash"] or baseline["dataset_hash"] != dataset.dataset_hash or baseline["split_hash"] != bundle["manifest"]["split_hash"] or _canonical_hash(folds) != fold_hash or baseline["cv_fold_hash"] != fold_hash:
        raise ValueError("Dataset, split or fold provenance mismatch")
    positions = pd.Series(range(len(dataset.row_ids)), index=dataset.row_ids.to_numpy())
    dev_ids = folds["development_row_ids"]
    if len(set(dev_ids)) != len(dev_ids) or not set(dev_ids).issubset(positions.index):
        raise ValueError("Invalid development row identifiers")
    rng = np.random.default_rng(42)
    selected = rng.choice(len(dev_ids), size=min(300, len(dev_ids)), replace=False)
    chosen = dataset.frame.iloc[positions.loc[[dev_ids[i] for i in selected]].to_numpy()].drop(columns=["target"]).reset_index(drop=True)
    background, sample = chosen.iloc[:100], chosen.iloc[100:300]
    global_result = explain(bundle, background, sample)
    synthetic = pd.DataFrame([{key: (0.0 if kind == "numeric" else False if kind == "boolean" else "synthetic-unseen") for key, kind in bundle["schema"]["feature_kinds"]}])
    local = explain(bundle, background, synthetic)
    output = ROOT / "reports/explainability"; output.mkdir(parents=True, exist_ok=True)
    importance = np.abs(global_result["aggregated_values"]).mean(axis=0)
    ranking = sorted(zip(global_result["original_features"], importance.tolist()), key=lambda item: -item[1])
    plt.figure(); shap.summary_plot(global_result["values"], global_result["transformed"], feature_names=global_result["feature_names"], show=False); plt.tight_layout(); plt.savefig(output / f"{name}-summary.png", bbox_inches="tight"); plt.close()
    explanation = shap.Explanation(values=local["values"][0], base_values=local["base_values"][0], data=local["transformed"][0], feature_names=local["feature_names"])
    plt.figure(); shap.plots.waterfall(explanation, show=False); plt.tight_layout(); plt.savefig(output / f"{name}-synthetic-waterfall.png", bbox_inches="tight"); plt.close()
    report = {"model_id": model_id, "dataset_hash": dataset.dataset_hash, "split_hash": baseline["split_hash"], "cv_fold_hash": fold_hash, "model_checksum": bundle["manifest"]["checksums"]["pipeline.joblib"], "seed": 42, "background_rows": len(background), "global_rows": len(sample), "global_importance_mean_absolute_aggregated": dict(ranking), "transformed_feature_names": global_result["feature_names"], "transformed_to_original": global_result["feature_mapping"], "output_space": global_result["output_space"], "positive_class": global_result["positive_class"], "global_max_additivity_error": global_result["max_additivity_error"], "local_synthetic": {"description": "All numeric features 0, categorical features synthetic-unseen, boolean features false", "base_value": float(local["base_values"][0]), "original_feature_contributions": dict(zip(local["original_features"], local["aggregated_values"][0].tolist())), "max_additivity_error": local["max_additivity_error"]}, "duration_seconds": time.perf_counter() - started, "limitations": ["Feature attributions describe model behavior, not causation.", "Log-odds contributions are not probability changes.", "Synthetic local example is illustrative and may be unrealistic."]}
    report["explanation_method"] = "xgboost_native_pred_contribs_tree_path_dependent" if name == "adult" else "shap_linear_interventional"
    report["background_used_by_explainer"] = name != "adult"
    if name == "adult":
        report["limitations"].append("Native XGBoost contributions use tree path-dependent expectations; the sampled background is not used by the explainer.")
    (output / f"{name}.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(name, ranking[:5], report["output_space"], report["duration_seconds"], flush=True)


if __name__ == "__main__":
    run("adult", "adult-92f157f65cb130b7", "data/processed/adult_demo_clean.csv", "adult_demo_16bfe613109e_13697ec5abaa.baseline.json")
    run("wdbc", "wdbc-eccb75ea42bea414", "data/raw/wdbc.csv", "wdbc_f0c6e9cfd653_522968664eaa.baseline.json")
