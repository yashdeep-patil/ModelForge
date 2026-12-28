"""Capture read-only views from an already running local dashboard."""
from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path
from urllib.parse import quote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.smoke_dashboard import check_services, free_port
from ui.client import Client


PAGES = {
    "Overview": "A clearer view of your ML work",
    "Dataset Intelligence": "Understand your dataset",
    "Experiment Studio": "Train with confidence",
    "Evaluation": "Evaluate the frozen model",
    "Explainability": "See what drives predictions",
    "Model Registry": "Manage model versions",
    "Predictions": "Make a prediction",
    "Monitoring": "Model monitoring",
}


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    ui_url = os.environ.get("MODELFORGE_DASHBOARD_URL", "http://127.0.0.1:8501").rstrip("/")
    parsed = urlparse(ui_url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ValueError("Dashboard URL must be a local HTTP URL without credentials or query")
    check_services(Client())
    suffix = uuid.uuid4().hex[:12]
    screenshots = repo / "reports" / "private" / "dashboard-captures" / suffix
    screenshots.mkdir(parents=True, exist_ok=False)
    profiles = repo / "runtime" / "dashboard-captures" / suffix
    profiles.mkdir(parents=True, exist_ok=False)
    for page, expected in PAGES.items():
        output = screenshots / (page.lower().replace(" ", "-") + ".png")
        args = ["node", str(repo / "scripts" / "capture_dashboard.cjs"), f"{ui_url}/?page={quote(page)}", str(output), expected, str(profiles / page.replace(" ", "-")), str(free_port()), "", "1920,1080"]
        subprocess.run(args, cwd=repo, check=True, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if not output.is_file():
            raise RuntimeError(f"Screenshot was not created for {page}")
        print(output, flush=True)
    print("Heading captures only; page actions and populated states were not independently verified.")


if __name__ == "__main__":
    main()
