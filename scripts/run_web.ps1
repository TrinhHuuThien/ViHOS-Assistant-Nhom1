$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Chua co .venv. Hay chay scripts\setup_windows.ps1" }
& $Python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

