import os,tempfile,uuid
from pathlib import Path
import pytest

base=Path(tempfile.gettempdir()) / ('modelforge-tests-'+uuid.uuid4().hex)
os.environ['MODELFORGE_DATABASE_URL']=f"sqlite:///{(base / 'app.db').as_posix()}"
os.environ['MODELFORGE_MLFLOW_TRACKING_URI']=f"sqlite:///{(base / 'tracking.db').as_posix()}"

@pytest.fixture(autouse=True)
def isolated_tracking_store(tmp_path, monkeypatch):
    monkeypatch.setenv('MODELFORGE_MLFLOW_TRACKING_URI', f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}")
