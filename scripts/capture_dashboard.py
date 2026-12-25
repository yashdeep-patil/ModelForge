"""Capture rendered dashboard pages for an existing synthetic smoke workspace."""
from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote
from smoke_dashboard import free_port, wait_ready


def main():
    repo = Path(__file__).resolve().parents[1]
    root = Path(sys.argv[1]).resolve()
    if not root.is_dir() or root.parent != (repo / "runtime").resolve() or not root.name.startswith("mf15-smoke-"):
        raise ValueError("Expected an existing MF-15 synthetic smoke workspace")
    screenshot_name = os.environ.get("MODELFORGE_SCREENSHOT_SET", root.name)
    if not screenshot_name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid screenshot set name")
    screenshots = repo / "reports" / "screenshots" / screenshot_name
    screenshots.mkdir(parents=True, exist_ok=True)
    size = os.environ.get("MODELFORGE_SCREENSHOT_SIZE", "1440,1000")
    if not __import__("re").fullmatch(r"\d{3,4},\d{3,4}", size):
        raise ValueError("Invalid screenshot size")
    mlflow_port, api_port, ui_port = free_port(), free_port(), free_port()
    env = os.environ.copy()
    env.update(MODELFORGE_RUNTIME_ROOT=str(root), MODELFORGE_DATABASE_URL=f"sqlite:///{(root / 'app.db').as_posix()}", MODELFORGE_MLFLOW_TRACKING_URI=f"http://127.0.0.1:{mlflow_port}", MODELFORGE_API_URL=f"http://127.0.0.1:{api_port}", MODELFORGE_DEMO_MODE="synthetic")
    artifacts = root / "mlflow-artifacts"
    store = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    processes, logs = [], []
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    def start(name, args):
        log = (root / f"capture-{name}.log").open("w", encoding="utf-8")
        logs.append(log)
        proc = subprocess.Popen([sys.executable, *args], cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        processes.append(proc)
        return proc
    try:
        server = start("mlflow", ["-m", "mlflow", "server", "--host", "127.0.0.1", "--port", str(mlflow_port), "--workers", "1", "--backend-store-uri", store, "--default-artifact-root", artifacts.as_uri()])
        wait_ready(f"http://127.0.0.1:{mlflow_port}/health", server)
        api = start("api", ["-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(api_port)])
        wait_ready(f"http://127.0.0.1:{api_port}/ready", api)
        ui = start("streamlit", ["-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1", "--server.port", str(ui_port), "--server.headless", "true"])
        wait_ready(f"http://127.0.0.1:{ui_port}/_stcore/health", ui)
        pages = {"Overview": "Recorded benchmarks", "Dataset Intelligence": "Exclude columns", "Experiment Studio": "Development leaderboard", "Evaluation": "Development baseline", "Model Registry": "Verified versions", "Predictions": "Batch CSV", "Explainability": "Global importance", "Monitoring": "Mean inference time"}
        for page, expected in pages.items():
            if len(sys.argv) > 2 and page not in sys.argv[2:]:
                continue
            screenshot = screenshots / (page.lower().replace(" ", "-") + ".png")
            profile = root / ("capture-edge-" + page.replace(" ", "-"))
            command = ["node", str(repo / "scripts" / "capture_dashboard.cjs"), f"http://127.0.0.1:{ui_port}/?page={quote(page)}", str(screenshot), expected, str(profile), str(free_port())]
            command.extend(["explain" if page == "Explainability" else "predict" if page == "Predictions" else "", size])
            subprocess.run(command, cwd=repo, env=env, check=True, timeout=180, creationflags=flags)
            print(screenshot, flush=True)
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, creationflags=flags)
                else:
                    process.terminate()
                process.wait(timeout=15)
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
