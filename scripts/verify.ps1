param([switch]$BaselineOnly, [string]$Source='')
$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\start.ps1" -BaselineOnly:$BaselineOnly -Source $Source -FullTest -CheckOnly
