param([string]$TargetDir = '')
# Safe, source-only upgrade of an existing V47 folder. No training, no weights, no DB changes.
$ErrorActionPreference = 'Stop'
$source = Split-Path -Parent $PSCommandPath
if (-not $TargetDir) { $TargetDir = Read-Host 'Nhap duong dan thu muc V47 DANG CHAY' }
$target = $TargetDir.Trim().Trim('"').Trim("'")
if (-not (Test-Path -LiteralPath (Join-Path $target 'main.py'))) {
    $nested = @(Get-ChildItem -LiteralPath $target -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'main.py') })
    if ($nested.Count -eq 1) { $target = $nested[0].FullName }
}
if (-not (Test-Path -LiteralPath (Join-Path $target 'main.py'))) { throw 'Target folder must contain main.py' }
$target = (Resolve-Path -LiteralPath $target).Path
$source = (Resolve-Path -LiteralPath $source).Path
if ($source -eq $target) { throw 'This is already the upgraded source folder; use DEMO_READY_AND_RUN.ps1.' }
if (-not (Test-Path -LiteralPath (Join-Path $target 'app\phone_use.py'))) { throw 'Target is not a confirmed V47 project; no changes made.' }
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$backup = Join-Path $target "BACKUP_BEFORE_DEMO_OPT_$stamp"
$files = @('app\anpr.py','app\config.py','test_v47_demo_ocr.py','README_V47_DEMO_OPTIMIZED.md')
$changed = @(); $created = @()
New-Item -ItemType Directory -Force -Path $backup | Out-Null
try {
    foreach ($rel in $files) {
        $src = Join-Path $source $rel
        $dst = Join-Path $target $rel
        if (-not (Test-Path -LiteralPath $src)) { throw "Package missing: $rel" }
        if (Test-Path -LiteralPath $dst) {
            $bak = Join-Path $backup $rel
            New-Item -ItemType Directory -Force -Path (Split-Path $bak -Parent) | Out-Null
            Copy-Item -LiteralPath $dst -Destination $bak -Force
            $changed += $rel
        } else { $created += $rel }
        New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
        Copy-Item -LiteralPath $src -Destination $dst -Force
    }
    $py = Join-Path $target '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $py)) {
        $py = 'py'; $prefix = @('-3.11')
    } else { $prefix = @() }
    Push-Location -LiteralPath $target
    try {
        & $py @prefix -m compileall -q app
        if ($LASTEXITCODE -ne 0) { throw 'Python compile failed' }
        & $py @prefix -m unittest test_v47_demo_ocr test_v45_accuracy_foundation -q
        if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed' }
    } finally { Pop-Location }
    Write-Host "[OK] Installed demo-optimized source into: $target" -ForegroundColor Green
    Write-Host "[BACKUP] $backup" -ForegroundColor Cyan
    Write-Host '[SAFE] .venv, models, config.ini, SQL and outputs NOT modified.' -ForegroundColor Yellow
    Write-Host '[NEXT] Start via RUN_APP.bat in the existing project.' -ForegroundColor Green
} catch {
    foreach($rel in $changed) {
        $bak = Join-Path $backup $rel
        if (Test-Path -LiteralPath $bak) { Copy-Item -LiteralPath $bak -Destination (Join-Path $target $rel) -Force }
    }
    foreach($rel in $created) {
        $p = Join-Path $target $rel
        if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force }
    }
    throw "Upgrade aborted and old files restored: $($_.Exception.Message)"
}
