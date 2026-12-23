"""Publish trusted MF-09 checkpoints, without fitting or evaluating models."""
import json
from pathlib import Path

from modelforge.artifacts import publish_bundle

ROOT = Path(__file__).resolve().parents[1]


def main():
    for name, suffix in (("adult", "92f157f65cb130b7"), ("wdbc", "eccb75ea42bea414")):
        tuning = json.loads((ROOT / "reports/tuning" / f"{name}.json").read_text(encoding="utf-8"))
        provenance = tuning["provenance"]
        model_id = f"{name}-{suffix}"
        result = publish_bundle(ROOT / "runtime/models", model_id, ROOT / "artifacts/evaluation" / f"{name}-{suffix}.joblib", ROOT / "reports/evaluation" / f"{name}-{suffix}.json", {"git_commit": provenance["git_commit"], "git_dirty": provenance["git_dirty"], "source_hashes": provenance["source_sha256"], "dependency_versions": provenance["dependency_versions"]})
        print(result, flush=True)


if __name__ == "__main__":
    main()
