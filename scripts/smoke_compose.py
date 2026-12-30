"""Build and exercise a disposable Compose project without deleting volumes."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import uuid

import httpx

from smoke_api import train_synthetic, verify_prediction


def main():
    project = f"modelforge-smoke-{uuid.uuid4().hex[:12]}"
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, MODELFORGE_IMAGE=f"modelforge:{project}", MODELFORGE_API_PORT="0",
               MODELFORGE_DASHBOARD_PORT="0", MODELFORGE_MLFLOW_PORT="0")
    print(f"Isolated Compose project {project}", flush=True)

    def compose(*args, capture=False, check=True, timeout=600):
        return subprocess.run(["docker", "compose", "-f", str(root / "compose.yaml"), "-p", project, *args],
                              cwd=root, env=env, check=check, text=True, capture_output=capture, timeout=timeout)

    def start_services():
        compose("up", "-d", "--wait", "--wait-timeout", "180", "api", "mlflow", "dashboard")

    def api_client():
        address = compose("port", "api", "8000", capture=True).stdout.strip()
        if not address.startswith("127.0.0.1:"):
            raise RuntimeError("Unexpected API port binding in smoke project")
        return httpx.Client(base_url=f"http://{address}", timeout=15)

    try:
        compose("config", "--quiet")
        compose("build", "api")
        compose("run", "--rm", "--no-deps", "--entrypoint", "python", "api", "-c",
                "import os, xgboost, sklearn, shap; from pathlib import Path; "
                "assert os.getuid() == 10001; "
                "assert all(not Path('/app', item).exists() for item in "
                "('.git', '.env', 'data', 'reports', '.venv312', '.streamlit/secrets.toml'))")
        compose("run", "--rm", "--no-deps", "migrate")
        start_services()
        with api_client() as client:
            experiment = train_synthetic(client)
            prediction = verify_prediction(client, experiment)
        compose("down")
        compose("run", "--rm", "--no-deps", "migrate")
        start_services()
        with api_client() as client:
            persisted = client.get(f"/v1/experiments/{experiment['id']}").raise_for_status().json()
            if persisted["status"] != "completed" or verify_prediction(client, persisted) != prediction:
                raise RuntimeError("Experiment or prediction changed after container recreation")
        print("API, Streamlit, and MLflow healthy. Synthetic training and restart persistence passed.")
    except Exception:
        try:
            compose("ps", "-a", check=False, timeout=20)
            compose("logs", "--tail", "80", "api", "mlflow", "dashboard", check=False, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            print("Docker diagnostics were unavailable.", flush=True)
        raise
    finally:
        compose("down", check=False)


if __name__ == "__main__":
    main()
