$ErrorActionPreference = "Stop"

$python = Join-Path $PSScriptRoot "r_venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Project virtual environment not found at $python. Create it first, then install requirements.txt."
}

& $python -m streamlit run (Join-Path $PSScriptRoot "application.py")