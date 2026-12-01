$ErrorActionPreference = 'Stop'
$root=Split-Path -Parent $PSCommandPath
Push-Location -LiteralPath $root
try {
  if (-not (Test-Path 'main.py')) { throw 'This is not the root folder containing main.py' }
  $python=Join-Path $root '.venv\Scripts\python.exe'
  if (-not (Test-Path -LiteralPath $python)) {
    & py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 is required' }
  }
  & $python -m pip install -r requirements.txt
  if ($LASTEXITCODE -ne 0) { throw 'Dependencies installation failed' }
  & $python -m compileall -q app tools training
  if ($LASTEXITCODE -ne 0) { throw 'Source compile failed' }
  & $python -m unittest test_v47_phone_use test_v47_dataset_pipeline -q
  if ($LASTEXITCODE -ne 0) { throw 'V47 self-tests failed' }
  & $python -m tools.v47_readiness
  Write-Host '[INFO] Phone-use requires your trained, tested models/phone_use.pt; it is OFF by default.' -ForegroundColor Yellow
  & $python main.py
  if ($LASTEXITCODE -ne 0) { throw "Application exit code $LASTEXITCODE" }
} finally { Pop-Location }
