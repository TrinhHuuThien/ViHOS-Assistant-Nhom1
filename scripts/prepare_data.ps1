$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) { throw "Chua co .venv. Hay chay scripts\setup_windows.ps1" }
& $Python -m src.data.build_hard_negatives --output-dir data\hard_negatives
if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed.' }
Write-Host "Da tao hard-negative va challenge set." -ForegroundColor Green

