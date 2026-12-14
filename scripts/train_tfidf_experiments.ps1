$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Chua co moi truong ao tai .venv. Hay chay setup_windows.ps1 truoc."
}

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  HUAN LUYEN VA SO SANH TOAN BO BIEN THE TF-IDF" -ForegroundColor Cyan
Write-Host "  (LinearSVC, Logistic Regression, PyVi Tokenizer, N-grams)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

& $Python -m src.baselines.compare_tfidf_variants `
    --data-dir data\raw\vihos `
    --output-dir models\baselines `
    --report-file outputs\tfidf_benchmark_summary.md

if ($LASTEXITCODE -ne 0) { throw "Thuc nghiem TF-IDF that bai." }
Write-Host "`nHoan tat thuc nghiem! Ket qua da luu tai outputs\tfidf_benchmark_summary.md va outputs\runs\model_comparison.json" -ForegroundColor Green

