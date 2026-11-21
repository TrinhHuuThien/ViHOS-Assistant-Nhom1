$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$Stage = Join-Path $ProjectRoot "dist\ViHOS_Assistant_$Stamp"
New-Item -ItemType Directory -Path $Stage | Out-Null
foreach ($Name in @('app','src','scripts','configs','data','outputs','tests','extension','README.md','CHAY_DU_AN.md','FINAL_HANDOFF.md','EXPERIMENT_RESULTS.md','requirements.txt','requirements-transformer.txt','constraints-runtime.txt','Dockerfile','.dockerignore')) {
    $Source = Join-Path $ProjectRoot $Name
    if (Test-Path -LiteralPath $Source -PathType Container) {
        foreach ($File in Get-ChildItem -LiteralPath $Source -File -Recurse | Where-Object { $_.FullName -notmatch '[\\/]__pycache__[\\/]' }) {
            $Relative = $File.FullName.Substring($ProjectRoot.Length + 1)
            $Target = Join-Path $Stage $Relative
            New-Item -ItemType Directory -Path (Split-Path -Parent $Target) -Force | Out-Null
            Copy-Item -LiteralPath $File.FullName -Destination $Target
        }
    } else { Copy-Item -LiteralPath $Source -Destination $Stage }
}
New-Item -ItemType Directory -Path (Join-Path $Stage 'models') | Out-Null
foreach ($Name in @('baselines','visobert_context_final')) {
    Copy-Item -LiteralPath (Join-Path $ProjectRoot "models\$Name") -Destination (Join-Path $Stage 'models') -Recurse
}
$Zip = "$Stage.zip"
Compress-Archive -LiteralPath $Stage -DestinationPath $Zip -CompressionLevel Fastest
Write-Host "Share ZIP: $Zip"
Write-Host 'Local inference: setup_windows.ps1 -TorchBuild cpu, then run_web.ps1. Read FINAL_HANDOFF.md.'
