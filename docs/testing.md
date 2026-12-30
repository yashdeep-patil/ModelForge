# Testing and reproducibility

Use the hash-locked installation for your platform and synthetic fixtures.
Linux CI runs on Ubuntu 24.04 AMD64 with CPython 3.12.16. The test job verifies
wheel hashes and runs `pip check`, portable tests and the configured Ruff
rules. The image job exercises the isolated Compose stack. Each strict audit
scans a platform lock independently.

From an activated environment with the project installed:

```bash
python -m pip install --only-binary=:all: ruff==0.11.13 coverage==7.8.2
python -m pip check
python -m pytest -q -ra
ruff check --select E9,F63,F7,F82 api src ui migrations scripts tests
git diff --check
```

The MF-22 Windows AMD64 Python 3.12.10 validation passed all 155 portable
tests. Coverage.py 7.8.2 measured **88.18% statement coverage** (2,954 of
3,350 statements) across `src/modelforge`, `api`, and `ui`. Branch coverage,
root-level legacy modules, and container and browser behavior were outside
that measurement.

Keep local coverage outputs in the ignored runtime directory. The XML can
contain absolute source paths.

```bash
mkdir -p runtime/validation
export COVERAGE_FILE=runtime/validation/.coverage
python -m coverage run --source=modelforge,api,ui -m pytest -q -ra --junitxml=runtime/validation/junit.xml
python -m coverage report -m
python -m coverage xml -o runtime/validation/coverage.xml
```

In PowerShell use `New-Item -ItemType Directory -Force runtime/validation`
and `$env:COVERAGE_FILE = 'runtime/validation/.coverage'` before the three
Python commands. Record the revision, platform, source scope and whether
branches were measured. Streamlit AppTest exercises page behavior outside a
browser. Use the [release checklist](../RELEASE_CHECKLIST.md) for live
browser, forwarded ports and restart checks.
