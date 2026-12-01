param(
    [Parameter(Mandatory=$true)]
    [string]$TargetDir
)
# Run from the EXTRACTED V46 package, not inside the ZIP.
# Does not modify config.ini, SQL Server, model weights, .venv, or results.
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$target = (Resolve-Path -LiteralPath $TargetDir).Path

if ($source.TrimEnd('\') -eq $target.TrimEnd('\')) {
    throw 'Target must be your existing V44/V45 project, not the extracted V46 source folder.'
}
foreach ($required in @('main.py','app\detector.py','app\anpr.py','app\multi_plate.py','app\crossing_v44.py','config.ini')) {
    if (-not (Test-Path -LiteralPath (Join-Path $target $required))) {
        throw "Not a compatible V44/V45 project (missing $required). Existing files were not modified."
    }
}

$files = @(
    'app\anpr.py',
    'app\config.py',
    'app\violation_engine.py',
    'app\anpr_scheduler.py',
    'app\detector.py',
    'tools\v45_readiness.py',
    'tools\evaluate_v46.py',
    'test_v45_accuracy_foundation.py',
    'test_v46_accuracy_logic.py',
    'README_V45_ACCURACY.md',
    'README_V46_ACCURACY.md'
)
foreach ($relative in $files) {
    if (-not (Test-Path -LiteralPath (Join-Path $source $relative))) {
        throw "V46 package is incomplete: $relative"
    }
}

$venvPython = Join-Path $target '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw 'Existing project .venv missing. First initialize V44 dependencies. No project files changed.'
}

$stamp = (Get-Date -Format 'yyyyMMdd_HHmmss')
$backup = Join-Path $target ("V46_BACKUP_" + $stamp)
New-Item -ItemType Directory -Force -Path $backup | Out-Null
$added = New-Object System.Collections.ArrayList
$changed = New-Object System.Collections.ArrayList
try {
    Write-Host '=== XLA V46 SAFE UPGRADE ===' -ForegroundColor Cyan
    foreach ($relative in $files) {
        $src = Join-Path $source $relative
        $dst = Join-Path $target $relative
        $bk = Join-Path $backup $relative
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
        if (Test-Path -LiteralPath $dst) {
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $bk) | Out-Null
            Copy-Item -LiteralPath $dst -Destination $bk -Force
            [void]$changed.Add($relative)
        } else {
            [void]$added.Add($relative)
        }
        Copy-Item -LiteralPath $src -Destination $dst -Force
    }
    Push-Location -LiteralPath $target
    try {
        & $venvPython -m compileall -q app tools
        if ($LASTEXITCODE -ne 0) { throw 'Python compilation failed.' }
        & $venvPython -m unittest test_v44_lane_cross_signs test_v45_accuracy_foundation test_v46_accuracy_logic -q
        if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed.' }
    }
    finally { Pop-Location }
    Write-Host "SUCCESS. Backup saved: $backup" -ForegroundColor Green
    Write-Host 'Existing SQL, config.ini, models, results and .venv were not changed.' -ForegroundColor Green
    Write-Host 'Run: .\.venv\Scripts\python.exe -m tools.v45_readiness' -ForegroundColor Cyan
    Write-Host 'Then start app: .\RUN_APP.bat' -ForegroundColor Cyan
}
catch {
    Write-Warning "Upgrade failed: $($_.Exception.Message). Reverting copied files."
    foreach ($relative in $changed) {
        Copy-Item -LiteralPath (Join-Path $backup $relative) -Destination (Join-Path $target $relative) -Force
    }
    foreach ($relative in $added) {
        $file = Join-Path $target $relative
        if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file -Force }
    }
    throw
}
