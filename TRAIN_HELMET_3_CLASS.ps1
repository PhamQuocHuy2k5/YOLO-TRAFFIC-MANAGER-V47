$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSCommandPath
Push-Location -LiteralPath $root
try {
  $python=Join-Path $root '.venv\Scripts\python.exe'
  if (-not (Test-Path -LiteralPath $python)) { throw 'Missing .venv; first run CAI_BIEN_BAO_VA_CHUAN_BI_TRAIN.ps1' }
  & $python tools\train_headwear_v46.py --data (Join-Path $root 'dataset\headwear') --epochs 80 --imgsz 640 --batch 8 --install
  if ($LASTEXITCODE -ne 0) { throw 'Training, data audit, or acceptance failed. Existing helmet.pt preserved.' }
  Write-Host '3-class model trained and installed. Validate on real test images.' -ForegroundColor Green
} finally { Pop-Location }
