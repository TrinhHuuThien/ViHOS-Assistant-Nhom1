param(
    [ValidateSet("base", "hard-negative", "both")]
    [string]$Experiment = "both",
    [int]$Epochs = 3
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Shared = @(
    "-m", "src.transformer.train",
    "--data-dir", "data\raw\vihos",
    "--challenge-dev", "data\hard_negatives\dev.csv",
    "--challenge-test", "data\hard_negatives\test.csv",
    "--epochs", "$Epochs",
    "--batch-size", "2",
    "--gradient-accumulation-steps", "8",
    "--max-length", "128"
)
if ($Experiment -in @("base", "both")) {
    & $Python @Shared --output-dir models\visobert_base
    if ($LASTEXITCODE -ne 0) { throw 'Base training failed.' }
}
if ($Experiment -in @("hard-negative", "both")) {
    & $Python @Shared --output-dir models\visobert_hard_negative --hard-negative-train data\hard_negatives\train.csv
    if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }
}
& $Python -m src.evaluation.build_comparison --root .

