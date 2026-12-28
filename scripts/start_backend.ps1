$ErrorActionPreference = 'Stop'
if ($env:MODELFORGE_ISOLATED_TESTING -eq '1') {
    throw 'Isolated SQLite test mode must not be used to start the runtime backend.'
}
Set-Location (Split-Path -Parent $PSScriptRoot)
& .\.venv312\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
exit $LASTEXITCODE
