$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
& $Python -m pytest -q
& $Python -m compileall -q app src
& $Python -m src.evaluation.build_comparison --root .
Write-Host "Kiem tra tinh hoan tat." -ForegroundColor Green

