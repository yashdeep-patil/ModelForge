"""Synthetic local MLflow server and unified-service smoke test."""
import json
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

from modelforge.service import RunConfig, run_automl
from modelforge.tracking import MLflowTracker


def main():
    root = (Path("runtime") / ("mf14-smoke-" + uuid.uuid4().hex[:8])).resolve()
    root.mkdir(parents=True)
    artifacts = root / "mlflow-artifacts"
    artifacts.mkdir()
    store = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    uri = f"http://127.0.0.1:{port}"
    with (root / "server.log").open("w", encoding="utf-8") as output:
        process = subprocess.Popen([sys.executable, "-m", "mlflow", "server", "--host", "127.0.0.1", "--port", str(port), "--workers", "1", "--backend-store-uri", store, "--default-artifact-root", artifacts.as_uri()], stdout=output, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"MLflow server exited: {root / 'server.log'}")
                try:
                    if httpx.get(uri + "/health", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"MLflow server did not start: {root / 'server.log'}")
            tracker = MLflowTracker(uri, artifacts)
            data = ("x,kind,target\n" + "".join(f"{i},{'a' if i % 2 else 'b'},{i * 2}\n" for i in range(50))).encode()
            result = run_automl(data, target_column="target", config=RunConfig(task_type="regression", candidates=("ridge",), tune=True, tuning_trials=1, budget_seconds=120), run_root=root / "runs", model_root=root / "models", tracker=tracker)
            ref = {"model_id": result["model_id"], **result["tracking"]}
            tracker.verify(ref, root / "models")
            ui = httpx.get(uri + "/", timeout=10)
            ui.raise_for_status()
            run = tracker.client.get_run(ref["run_id"])
            assert run.info.status == "FINISHED" and "holdout.rmse" in run.data.metrics
            browser = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
            rendered = None
            if browser.exists():
                url = f"{uri}/#/experiments/{run.info.experiment_id}/runs/{ref['run_id']}"
                output = subprocess.run([str(browser), "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check", f"--user-data-dir={root / 'browser'}", "--virtual-time-budget=20000", "--dump-dom", url], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                rendered = {"exit_code": output.returncode, "metric_visible": "holdout.rmse" in output.stdout, "run_visible": ref["run_id"] in output.stdout}
            print(json.dumps({"ui_http": ui.status_code, "ui_contains_html": "<html" in ui.text.lower(), "browser": rendered, "run_id": ref["run_id"], "registry_name": ref["registry_name"], "registry_version": ref["registry_version"], "holdout_rmse": run.data.metrics["holdout.rmse"], "explainability": result.get("explainability"), "root": str(root)}, indent=2))
        finally:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            else:
                process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()


if __name__ == "__main__":
    main()
