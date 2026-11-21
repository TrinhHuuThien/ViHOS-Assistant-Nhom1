$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
& $Python -m src.baselines.tfidf --data-dir data\raw\vihos --output-dir models\baselines
if ($LASTEXITCODE -ne 0) { throw 'Huan luyen TF-IDF that bai.' }
& $Python -m src.baselines.crf --data-dir data\raw\vihos --output-dir models\baselines
if ($LASTEXITCODE -ne 0) { throw 'Huan luyen CRF that bai.' }
& $Python -m src.evaluation.build_comparison --root .
if ($LASTEXITCODE -ne 0) { throw 'Tong hop so lieu that bai.' }

