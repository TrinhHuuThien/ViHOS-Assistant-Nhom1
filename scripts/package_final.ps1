param([switch]$BaselineOnly)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$options = @('scripts/package_release.py')
if (!$BaselineOnly) { $options += '--full' }
& .\.venv\Scripts\python.exe @options
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
