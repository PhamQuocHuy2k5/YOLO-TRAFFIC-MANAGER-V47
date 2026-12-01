param([switch]$CheckOnly)
# For a separate, extracted project folder. No training and no mandatory model downloads.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSCommandPath
Push-Location -LiteralPath $root
try {
    if (-not (Test-Path -LiteralPath 'main.py')) { throw 'Please run this in the project folder containing main.py' }
    $py = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $py)) {
        Write-Host '[SETUP] Creating Python 3.11 virtual environment...' -ForegroundColor Cyan
        & py -3.11 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 is required' }
        & $py -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    }
    & $py -m compileall -q app
    if ($LASTEXITCODE -ne 0) { throw 'Syntax check failed' }
    & $py -m unittest test_v47_demo_ocr test_v45_accuracy_foundation -q
    if ($LASTEXITCODE -ne 0) { throw 'Regression checks failed' }
    Write-Host '[PREFLIGHT] Local models and environment:' -ForegroundColor Cyan
    & $py -m tools.v47_readiness
    & $py -c "import torch; print('CUDA=', torch.cuda.is_available()); print('GPU=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
    Write-Host '[NOTE] Missing helmet/phone/plate weights cannot be replaced by code. Phone use stays optional.' -ForegroundColor Yellow
    if (-not $CheckOnly) {
        Write-Host '[START] Opening GUI...' -ForegroundColor Green
        & $py main.py
        if ($LASTEXITCODE -ne 0) { throw "GUI exited with code $LASTEXITCODE" }
    }
} finally { Pop-Location }
