"""Run a synthetic regression smoke test against an already running local API."""
import argparse
import math
import time
import httpx

BASE = "http://127.0.0.1:18765"


def train_synthetic(client):
    csv = "value,kind,target\n" + "".join(f"{i},{'a' if i % 2 else 'b'},{i * 2}\n" for i in range(60))
    client.get("/ready").raise_for_status()
    dataset = client.post("/v1/datasets", files={"file": ("synthetic.csv", csv, "text/csv")}).raise_for_status().json()
    profile = client.post(f"/v1/datasets/{dataset['id']}/profile", json={
        "target_column": "target", "task_type": "regression", "include_intelligence": True,
    }).raise_for_status().json()
    if profile["scope"] != "development" or profile["development_rows"] != 48:
        raise RuntimeError("Synthetic profile did not return the expected development partition")
    job = client.post("/v1/experiments", json={
        "dataset_id": dataset["id"], "target_column": "target", "task_type": "regression",
        "candidates": ["ridge"], "budget_seconds": 120,
    }).raise_for_status().json()
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        experiment = client.get(f"/v1/experiments/{job['id']}").raise_for_status().json()
        if experiment["status"] == "completed":
            return experiment
        if experiment["status"] in {"failed", "interrupted"}:
            raise RuntimeError(f"Synthetic experiment {experiment['status']}: {experiment.get('error')}")
        time.sleep(1)
    raise TimeoutError("Synthetic experiment did not finish")


def verify_prediction(client, experiment):
    reference = client.get(f"/v1/experiments/{experiment['id']}/tracking").raise_for_status().json()
    model_id = experiment["result"]["model_id"]
    if reference["model_id"] != model_id:
        raise RuntimeError("Tracking reference differs from the trained model")
    result = client.post("/v1/predict", json={
        "model_id": model_id, "rows": [{"value": 12, "kind": "a"}],
    }).raise_for_status().json()
    prediction, = result["predictions"]
    if not math.isclose(prediction, 24, rel_tol=0, abs_tol=1):
        raise RuntimeError("Synthetic prediction is outside the expected range")
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=BASE)
    args = parser.parse_args()
    with httpx.Client(base_url=args.base_url, timeout=15) as client:
        experiment = train_synthetic(client)
        print(f"Synthetic experiment completed. Prediction {verify_prediction(client, experiment):.3f}")


if __name__ == "__main__":
    main()
