# Full V46 fixed: install dependencies only when needed, then launch. No SQL/model reset.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSCommandPath
Push-Location -LiteralPath $root
try {
    if (-not (Test-Path -LiteralPath 'main.py')) { throw 'Chua o thu muc goc co main.py' }
    $python = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        & py -3.11 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Khong tao duoc venv; can Python 3.11' }
    }
    & $python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Cai dependencies that bai' }
    & $python -m compileall -q app tools
    if ($LASTEXITCODE -ne 0) { throw 'Loi cu phap Python' }
    & $python -m unittest test_v46_accuracy_logic test_v46_helmet_restore -q
    if ($LASTEXITCODE -ne 0) { throw 'Kiem thu hoi quy chua dat' }
    Write-Host '[INFO] Kiem tra models ...' -ForegroundColor Cyan
    & $python -m tools.v45_readiness
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Chua doc duoc readiness; hay xem lai cau hinh/model' }
    Write-Host '[INFO] NVIDIA GPU ...' -ForegroundColor Cyan
    & $python -c "import torch; print('CUDA:',torch.cuda.is_available())"
    Write-Host '[INFO] Bat dau phan mem V46 (helmet restore) ...' -ForegroundColor Green
    & $python main.py
    if ($LASTEXITCODE -ne 0) { throw "Phan mem ket thuc voi code $LASTEXITCODE" }
} finally { Pop-Location }
