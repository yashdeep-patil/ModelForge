"""Run isolated local services and exercise the dashboard with synthetic data."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import httpx


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_ready(url, process, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Service exited while waiting for {url}")
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(f"Service did not start: {url}")


def main():
    repo = Path(__file__).resolve().parents[1]
    root = repo / "runtime" / ("mf15-smoke-" + uuid.uuid4().hex[:8])
    root.mkdir(parents=True)
    screenshot_root = repo / "reports" / "screenshots" / root.name
    screenshot_root.mkdir(parents=True)
    mlflow_port, api_port, ui_port = free_port(), free_port(), free_port()
    api_url = f"http://127.0.0.1:{api_port}"
    env = os.environ.copy()
    env["MODELFORGE_RUNTIME_ROOT"] = str(root)
    env["MODELFORGE_DATABASE_URL"] = f"sqlite:///{(root / 'app.db').as_posix()}"
    env["MODELFORGE_MLFLOW_TRACKING_URI"] = f"http://127.0.0.1:{mlflow_port}"
    env["MODELFORGE_API_URL"] = api_url
    env["MODELFORGE_DEMO_MODE"] = "synthetic"
    env["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
    artifacts = root / "mlflow-artifacts"
    artifacts.mkdir()
    store = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    processes, logs = [], []
    def start(name, arguments):
        log = (root / f"{name}.log").open("w", encoding="utf-8")
        logs.append(log)
        proc = subprocess.Popen([sys.executable, *arguments], cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        processes.append(proc)
        return proc
    try:
        subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=repo, env=env, check=True, creationflags=flags)
        server = start("mlflow", ["-m", "mlflow", "server", "--host", "127.0.0.1", "--port", str(mlflow_port), "--workers", "1", "--backend-store-uri", store, "--default-artifact-root", artifacts.as_uri()])
        wait_ready(f"http://127.0.0.1:{mlflow_port}/health", server)
        api = start("api", ["-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(api_port)])
        wait_ready(api_url + "/ready", api)
        ui = start("streamlit", ["-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1", "--server.port", str(ui_port), "--server.headless", "true"])
        wait_ready(f"http://127.0.0.1:{ui_port}/_stcore/health", ui)
        with httpx.Client(base_url=api_url, timeout=120) as client:
            def upload(task):
                rows = "id,x,kind,target\n" + "".join(f"{i},{i},{'a' if i % 2 else 'b'},{('yes' if i % 2 else 'no') if task == 'classification' else i * 2.5}\n" for i in range(60))
                response = client.post("/v1/datasets", files={"file": ("synthetic.csv", rows, "text/csv")}); response.raise_for_status()
                dataset = response.json()["id"]
                profile = client.post(f"/v1/datasets/{dataset}/profile", json={"target_column": "target", "excluded_columns": ["id"], "task_type": task}); profile.raise_for_status()
                return dataset, profile.json()
            def train(dataset, task, algorithm):
                body = {"dataset_id": dataset, "target_column": "target", "excluded_columns": ["id"], "task_type": task, "candidates": [algorithm], "budget_seconds": 120}
                if task == "classification":
                    body["positive_class"] = "yes"
                response = client.post("/v1/experiments", json=body); response.raise_for_status()
                experiment_id = response.json()["id"]
                deadline = time.monotonic() + 240
                while time.monotonic() < deadline:
                    response = client.get(f"/v1/experiments/{experiment_id}"); response.raise_for_status()
                    experiment = response.json()
                    if experiment["status"] == "completed":
                        return experiment
                    if experiment["status"] in {"failed", "interrupted"}:
                        raise RuntimeError(experiment.get("error"))
                    time.sleep(2)
                raise TimeoutError("Experiment did not finish")
            class_data, class_profile = upload("classification")
            class_one = train(class_data, "classification", "logistic_regression")
            class_two = train(class_data, "classification", "logistic_regression")
            regression_data, regression_profile = upload("regression")
            regression = train(regression_data, "regression", "ridge")
            class_ids = [class_one["result"]["model_id"], class_two["result"]["model_id"]]
            regression_id = regression["result"]["model_id"]
            for action, model_id in (("candidate", class_ids[1]), ("promote", class_ids[0]), ("promote", class_ids[1]), ("rollback", class_ids[0])):
                response = client.post(f"/v1/registry/modelforge-classification/{action}", json={"model_id": model_id}); response.raise_for_status()
            predictions = {}
            for task, model_id in (("classification", class_ids[0]), ("regression", regression_id)):
                response = client.post("/v1/predict", json={"model_id": model_id, "rows": [{"x": 12, "kind": "a"}]}); response.raise_for_status()
                predictions[task] = response.json()
            explanations = {}
            for kind, body in (("global", {}), ("local", {"rows": [{"x": 12, "kind": "a"}]})):
                response = client.post(f"/v1/models/{regression_id}/explain", json=body); response.raise_for_status()
                explanations[kind] = {key: response.json()[key] for key in ("scope", "output_space", "max_additivity_error")}
            aliases = client.get("/v1/registry/aliases"); aliases.raise_for_status()
            overview = client.get("/v1/overview"); overview.raise_for_status()
        edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
        screenshots = []
        if edge.exists():
            pages = {"Overview": "Recorded benchmarks", "Dataset Intelligence": "Exclude columns", "Experiment Studio": "Development leaderboard", "Evaluation": "Development baseline", "Model Registry": "Verified versions", "Predictions": "Batch CSV", "Explainability": "Global importance", "Monitoring": "Mean inference time"}
            for page, expected in pages.items():
                path = screenshot_root / (page.lower().replace(" ", "-") + ".png")
                args = ["node", str(repo / "scripts" / "capture_dashboard.cjs"), f"http://127.0.0.1:{ui_port}/?page={quote(page)}", str(path), expected, str(root / ('edge-' + page.replace(' ', '-'))), str(free_port())]
                if page == "Explainability":
                    args.append("explain")
                shot = subprocess.run(args, capture_output=True, timeout=180, creationflags=flags)
                if shot.returncode == 0 and path.is_file():
                    screenshots.append(str(path))
        output = {"overview": overview.json(), "classification_model_ids": class_ids, "regression_model_id": regression_id, "classification_profile": {"development_rows": class_profile["development_rows"], "split_hash": class_profile["split_hash"]}, "regression_profile": {"development_rows": regression_profile["development_rows"], "split_hash": regression_profile["split_hash"]}, "predictions": predictions, "explanations": explanations, "aliases": aliases.json(), "screenshots": screenshots, "root": str(root)}
        (root / "smoke-result.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(json.dumps(output, indent=2))
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, creationflags=flags)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
