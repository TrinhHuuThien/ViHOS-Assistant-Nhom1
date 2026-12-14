param(
    [string]$Source = '',
    [switch]$BaselineOnly,
    [switch]$CheckOnly,
    [switch]$FullTest,
    [string]$PythonExe = ''
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$Python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
function Invoke-VihosPython {
    & $Python @args
    if ($LASTEXITCODE -ne 0) { throw "Python failed ($LASTEXITCODE). See log above." }
}
if (-not $BaselineOnly) {
    $options = @('scripts/import_final.py')
    if ($Source) { $options += @('--source', $Source) }
    if ($PythonExe) { & $PythonExe @options }
    elseif (Test-Path -LiteralPath $Python) { & $Python @options }
    else { & py -3.12 @options }
    if ($LASTEXITCODE -ne 0) { throw 'Final checkpoint unavailable. Use -Source D:\xlnntn_nhom1_final or -BaselineOnly.' }
}
$mode = if ($BaselineOnly) { 'baseline' } else { 'full' }
$stamp = ".venv\vihos-$mode-v1.ok"
if (!(Test-Path -LiteralPath $Python) -or !(Test-Path -LiteralPath $stamp)) {
    & "$PSScriptRoot\setup_windows.ps1" -PythonExe $PythonExe -BaselineOnly:$BaselineOnly
    Invoke-VihosPython -m pip check
    Set-Content -LiteralPath $stamp -Value 'ok'
}
$env:PYTHONUTF8='1'
$env:VIHOS_BASELINE_ONLY=if ($BaselineOnly) { '1' } else { '0' }
if (!(Test-Path 'models\baselines\crf.joblib') -or @(Get-ChildItem models\baselines\tfidf_*.joblib -ErrorAction SilentlyContinue).Count -ne 10) {
    throw 'Missing baselines. Use the full ZIP or run scripts/train_baselines.ps1.'
}
$oldTest=$env:VIHOS_TEST_WEIGHTS
try {
    $env:VIHOS_TEST_WEIGHTS=if ($BaselineOnly) { '0' } else { '1' }
    Invoke-VihosPython -m pytest -q
} finally { $env:VIHOS_TEST_WEIGHTS=$oldTest }
if (Get-Command node -ErrorAction SilentlyContinue) {
    $nodeMajor = [int](& node -p "process.versions.node.split('.')[0]")
    if ($nodeMajor -ge 18) { & node --test tests/extension_core.test.cjs }
    else { & node tests/extension_core.test.cjs }
    if ($LASTEXITCODE -ne 0) { throw 'JavaScript tests failed.' }
} else { Write-Warning 'Node.js not installed. JS tests skipped.' }
$evalArgs=@('-m','src.evaluation.eval_challenge_100','--check','--sets','challenge_100','challenge_20')
if ($FullTest) { $evalArgs+='vihos_test'; Invoke-VihosPython -m src.evaluation.check_baselines }
if ($BaselineOnly) { $evalArgs+='--crf-only' }
Invoke-VihosPython @evalArgs
if (!$CheckOnly) {
    Write-Host 'Open http://127.0.0.1:8000 after startup'
    Invoke-VihosPython -m uvicorn app.main:app --host 127.0.0.1 --port 8000
}
