$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
& .\.venv312\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
exit $LASTEXITCODE
