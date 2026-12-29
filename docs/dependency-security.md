# MF-21 dependency security

## Scan results

On 2026-12-29 UTC, pip-audit 2.9.0 queried the PyPI advisory service for
both platform locks. The baseline used exact versions and the replacement
scan used exact versions with distribution hashes. These are advisory
counts for the Python dependency graphs. They do not cover the operating
system, build tools, or packages installed outside those graphs.

| Dependency | Baseline | Resolved pin | Baseline advisory IDs |
| --- | --- | --- | ---: |
| Cryptography | 46.0.7 | 50.0.0 | 4 |
| MLflow | 3.5.1 | 3.18.1 | 25 |
| Pillow | 12.3.0 | 13.0.0 | 43 |
| PyArrow | 21.0.0 | 23.0.1 | 1 |
| pytest | 8.4.2 | 9.0.3 | 1 |
| python-multipart | 0.0.20 | 0.0.31 | 6 |
| Starlette | 0.50.0 | 1.11.2 | 5 |
| Streamlit | 1.51.0 | 1.69.0 | 2 |

The final review re-scanned the baseline locks from Git and both revised
locks. Both platforms reported the same 87 unique IDs before and the same
one after. Counting each lock separately would give 174 entries before and
two after. FastAPI 0.170.2 allows the patched Starlette release. Streamlit
1.69.0 accommodates Pillow 13, and MLflow pins its skinny and tracing
packages together. The resolver retained NumPy, scikit-learn, CPU-only
XGBoost, SHAP, SQLAlchemy, Alembic and Pydantic when their constraints
allowed. The [advisory inventory](mf21-advisories.json) records aliases,
affected versions, upstream fixes and platform membership.

**Remaining finding.** Pillow 13.0.0 is affected by CVE-2026-137940.
The GitHub Advisory Database rates it moderate and pip-audit reports no
fixed version. The Pillow maintainers identify 13.1.0 as the fix, but
PyPI still lists 13.0.0 as the latest release as of 2026-12-29. ModelForge
accepts CSV uploads, serves locally generated diagnostic images, and
keeps its unauthenticated services on loopback. These controls limit
exposure and do not constitute a dependency fix. Re-scan after 13.1.0 is
published, regenerate both locks, and recheck Streamlit and
Matplotlib before lifting the release gate. The CI scanner reports an
advisory exit status without exceptions. [GitHub advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) ·
[Pillow maintainer advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9) ·
[PyPI release history](https://pypi.org/project/Pillow/#history)

The MF-20 baseline warnings came from dependencies. It reported 909
NumPy type deprecations called from SHAP, three SHAP/Matplotlib colormap
deprecations, and one Starlette/AnyIO test client deprecation. The final
Windows MF-21 review passed 155 tests and produced 913 warnings. The 912
SHAP-related warnings persisted, and Starlette now warns that its test
client prefers HTTPX2. None of those warnings were suppressed.

New MLflow exports use Skops with a fixed list of reviewed types from
ModelForge's preprocessing and supported estimators. Inference continues
to use the locally verified model bundle. Existing registered artifacts
remain readable by the independent checksum verifier.

The clean Windows installation passed `pip check`. Two existing
classification bundles and one regression bundle passed prediction and
SHAP additivity checks with synthetic inputs. Two maintenance runs on
the same isolated SQLite stores left the API ready.

## MF-22 release security check

On 2026-12-30 local time, PyPI listed Pillow 13.0.0 as its latest release.
The maintainer advisory names 13.1.0 as the fix. The GitHub Advisory Database
shows no patched version. The MF-22 strict scans each reported the same
finding on the Linux and Windows locks, `GHSA-rr9w-vmjp-9cg9` (`CVE-2026-137940`), with an empty
fixed-version list. Stable release approval remains pending.
[PyPI release history](https://pypi.org/project/Pillow/#history) ·
[Maintainer advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9) ·
[GitHub Advisory Database](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)

The issue affects Pillow's ImageMath integer division or modulo on image
pixels. The dataset upload path decodes UTF-8 CSV, batch prediction parses CSV
into feature objects, and evaluation displays locally generated diagnostics.
No ImageMath call or flow from a user-supplied image into ImageMath was
identified in these paths. Restrict access to runtime files and keep the
services private. Pillow remains installed and the strict audit continues
to report the advisory.

Once PyPI has a compatible patched wheel for each platform, regenerate the
locks and repeat the strict scans, clean installs, portable tests, dashboard
validation and Compose smoke before release approval.

## Regenerating and checking the locks

Use uv 0.11.16. Run these commands in their respective platform
environments. Keep the previous output file in place to retain eligible
pins. Change a pin or explicitly request an upgrade when an advisory
requires it.

```bash
# Linux AMD64, Python 3.12
uv pip compile requirements.in --python "$(command -v python3.12)" \
  --only-binary :all: --generate-hashes --no-header --no-annotate -o requirements.lock
python3.12 -m venv .venv312
. .venv312/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements.lock
python -m pip check
```

```powershell
# Windows AMD64, Python 3.12
py -3.12 -m venv .venv312
uv pip compile requirements.in --python .venv312/Scripts/python.exe --only-binary :all: --generate-hashes --no-header --no-annotate -o requirements.windows.lock
.venv312/Scripts/python.exe -m pip install --require-hashes --only-binary=:all: -r requirements.windows.lock
.venv312/Scripts/python.exe -m pip check
```

Install the package with `python -m pip install --no-deps .` in the chosen
environment and run `python -m pytest -q -ra`. To reproduce the dependency
scan, install pip-audit in a separate environment and run
`pip-audit --strict --disable-pip --require-hashes -r requirements.lock`
and the equivalent command for the Windows lock. See
[Docker validation](deployment.md#docker-compose) for the isolated build
and restart smoke. [pip-audit documentation](https://github.com/pypa/pip-audit)
