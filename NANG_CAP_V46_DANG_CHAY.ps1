param([Parameter(Mandatory=$true)][string]$TargetDir)
# Upgrade EXISTING V46 in place from this complete fixed package.
# Keeps existing models, SQL config, outputs, history, and .venv intact.
$ErrorActionPreference='Stop'
$source=Split-Path -Parent $PSCommandPath
$target=$TargetDir.Trim().Trim('"').Trim("'")
if (!(Test-Path -LiteralPath (Join-Path $target 'main.py'))) {
    $nested=Join-Path $target 'YOLO_HP_V46_ACCURACY_COMPLETE'
    if (Test-Path -LiteralPath (Join-Path $nested 'main.py')) { $target=$nested }
}
$source=(Resolve-Path -LiteralPath $source).Path
$target=(Resolve-Path -LiteralPath $target).Path
if ($target -eq $source) { throw 'Target la thu muc cua ban FULL da sua, khong can nang cap chinh no.' }
foreach ($required in @('main.py','app\gui.py','app\detector.py','app\violation_engine.py','config.ini')) {
    if (!(Test-Path -LiteralPath (Join-Path $target $required))) { throw "Ban cu khong hop le: thieu $required" }
}
$files=@('app\violation_engine.py','app\detector.py','app\gui.py','test_v46_helmet_restore.py')
foreach ($f in $files) {
    if (!(Test-Path -LiteralPath (Join-Path $source $f))) { throw "Full package thieu $f" }
}
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$backup=Join-Path $target "BACKUP_V46_HELMET_FIX_$stamp"
New-Item -ItemType Directory -Force -Path $backup | Out-Null
$changed=@();$added=@()
try {
    foreach ($f in $files) {
        $src=Join-Path $source $f
        $dst=Join-Path $target $f
        $bak=Join-Path $backup $f
        if (Test-Path -LiteralPath $dst) {
            New-Item -ItemType Directory -Force (Split-Path -Parent $bak) | Out-Null
            Copy-Item -LiteralPath $dst -Destination $bak -Force
            $changed+= $f
        } else { $added += $f }
        New-Item -ItemType Directory -Force (Split-Path -Parent $dst) | Out-Null
        Copy-Item -LiteralPath $src -Destination $dst -Force
    }
    $python=Join-Path $target '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) {
        Write-Warning 'Target chua co .venv. Da chep source; can tao venv truoc khi chay app.'
        $py=(Get-Command py -ErrorAction SilentlyContinue)
        if (!$py) { throw 'Khong tim thay Python 3.11 de kiem tra' }
        $python=$py.Source
        Push-Location -LiteralPath $target
        try { & $python -3.11 -m py_compile (Join-Path $target 'app\gui.py') (Join-Path $target 'app\detector.py') (Join-Path $target 'app\violation_engine.py') }
        finally { Pop-Location }
    } else {
        Push-Location -LiteralPath $target
        try {
            & $python -m compileall -q app tools
            if ($LASTEXITCODE -ne 0) { throw 'Khong compile duoc app' }
            & $python -m unittest test_v46_accuracy_logic test_v46_helmet_restore -q
            if ($LASTEXITCODE -ne 0) { throw 'Kiem thu hoi quy chua dat' }
        } finally { Pop-Location }
    }
    if ($LASTEXITCODE -ne 0) { throw 'Python syntax/tests failed' }
    Write-Host '[OK] Da cap nhat V46 nhan dien mu (giao dien + model nhi phan).' -ForegroundColor Green
    Write-Host "[BACKUP] $backup" -ForegroundColor Cyan
    Write-Host '[KEEP] Models, config.ini, SQL, outputs, .venv khong thay doi.' -ForegroundColor Green
    Write-Host '[NEXT] Dong app, mo lai bang RUN_APP.bat; bat Mu bao hiem va test cung mot anh.' -ForegroundColor Yellow
} catch {
    foreach ($f in $changed) { Copy-Item -LiteralPath (Join-Path $backup $f) -Destination (Join-Path $target $f) -Force }
    foreach ($f in $added) { $p=Join-Path $target $f; if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force } }
    throw "Upgrade failed; files restored: $($_.Exception.Message)"
}
