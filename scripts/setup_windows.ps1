param(
    [ValidateSet("cu118", "cu126", "cu128", "cpu")]
    [string]$TorchBuild = "cpu",
    [switch]$BaselineOnly,
    [string]$PythonExe
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    if ($PythonExe) {
        & $PythonExe -c "import sys; assert sys.version_info[:2] == (3, 12)"
        if ($LASTEXITCODE -ne 0) { throw 'PythonExe phai tro den Python 3.12.' }
        & $PythonExe -m venv .venv
    } else {
        & py -3.12 -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw 'Tao venv that bai. Hay cai Python 3.12 hoac chi dinh -PythonExe.' }
}
& $Python -c "import sys; assert sys.version_info[:2] == (3, 12)"
if ($LASTEXITCODE -ne 0) { throw '.venv hien tai khong dung Python 3.12.' }
& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Khong nang cap duoc pip.' }
if ($BaselineOnly) {
    & $Python -m pip install -r requirements.txt -c constraints-runtime.txt
    if ($LASTEXITCODE -ne 0) { throw 'Could not install baseline requirements.' }
    return
}
if ($TorchBuild -eq "cpu") {
    & $Python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
} else {
    & $Python -m pip install torch==2.7.1 --index-url "https://download.pytorch.org/whl/$TorchBuild"
}
if ($LASTEXITCODE -ne 0) { throw 'Cai PyTorch that bai.' }
& $Python -m pip install -r requirements-transformer.txt -c constraints-runtime.txt
if ($LASTEXITCODE -ne 0) { throw 'Cai thu vien that bai.' }
& $Python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if ($LASTEXITCODE -ne 0) { throw 'Kiem tra PyTorch that bai.' }
Write-Host "Cai dat hoan tat: $Python" -ForegroundColor Green

