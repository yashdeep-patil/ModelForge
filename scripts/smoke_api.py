"""Run a synthetic regression smoke test against an already running local API."""
import time
import httpx

BASE = "http://127.0.0.1:18765"


def main():
    csv = "value,kind,target\n" + "".join(f"{i},{'a' if i % 2 else 'b'},{i * 2}\n" for i in range(60))
    with httpx.Client(base_url=BASE, timeout=15) as client:
        response = client.get("/ready"); response.raise_for_status()
        response = client.post("/v1/datasets", files={"file": ("synthetic.csv", csv, "text/csv")}); response.raise_for_status()
        dataset_id = response.json()["id"]
        response = client.post("/v1/experiments", json={"dataset_id": dataset_id, "target_column": "target", "task_type": "regression", "candidates": ["ridge"], "budget_seconds": 120}); response.raise_for_status()
        experiment_id = response.json()["id"]
        print("accepted", response.status_code, "experiment", experiment_id, flush=True)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            response = client.get(f"/v1/experiments/{experiment_id}"); response.raise_for_status()
            experiment = response.json()
            if experiment["status"] in {"completed", "failed", "interrupted"}:
                break
            time.sleep(1)
        else:
            raise TimeoutError("Experiment did not finish")
        if experiment["status"] != "completed":
            raise RuntimeError(experiment.get("error"))
        model_id = experiment["result"]["model_id"]
        response = client.post("/v1/predict", json={"model_id": model_id, "rows": [{"value": 12, "kind": "a"}]}); response.raise_for_status()
        print("status", experiment["status"], "model", model_id, "prediction", response.json(), flush=True)


if __name__ == "__main__":
    main()
