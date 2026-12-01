param(
    [switch]$CheckOnly,
    [switch]$TryRecoverModels,
    [switch]$InstallVerifiedModels,
    [switch]$ReadOnlySqlProbe,
    [switch]$InstallPhoneDemo,
    [switch]$AcceptPhoneUnknownLicense
)
# Safe first-run launcher. No training, no model execution during audit, no database writes.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$pyExe = Join-Path $root '.venv\Scripts\python.exe'
$logDir = Join-Path $root 'outputs'
New-Item -Path $logDir -ItemType Directory -Force | Out-Null
Push-Location -LiteralPath $root
try {
    if (!(Test-Path -LiteralPath (Join-Path $root 'main.py'))) {
        throw 'File main.py khong ton tai: sai thu muc du an.'
    }
    Write-Host "[PROJECT] $root" -ForegroundColor Cyan
    if ($TryRecoverModels) {
        Write-Host '[MODEL] Search exact filenames in sibling project folders; never overwrite.' -ForegroundColor Cyan
        $parent = Split-Path -Parent $root
        $names = @('helmet.pt','vn_license_plate.pt','license_plate_detector.pt','phone_use.pt')
        foreach ($name in $names) {
            $dst = Join-Path (Join-Path $root 'models') $name
            if (Test-Path -LiteralPath $dst) { continue }
            $matches = @(
                Get-ChildItem -LiteralPath $parent -Directory -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -ne $root } |
                ForEach-Object {
                    $direct = Join-Path (Join-Path $_.FullName 'models') $name
                    if (Test-Path -LiteralPath $direct -PathType Leaf) { Get-Item -LiteralPath $direct }
                    foreach ($nested in @(Get-ChildItem -LiteralPath $_.FullName -Directory -ErrorAction SilentlyContinue)) {
                        $candidate = Join-Path (Join-Path $nested.FullName 'models') $name
                        if (Test-Path -LiteralPath $candidate -PathType Leaf) { Get-Item -LiteralPath $candidate }
                    }
                } |
                Where-Object { $_.Length -gt 100000 }
            )
            if ($matches.Count -eq 1) {
                New-Item -Path (Split-Path -Parent $dst) -ItemType Directory -Force | Out-Null
                Copy-Item -LiteralPath $matches[0].FullName -Destination $dst -ErrorAction Stop
                Write-Host "[RESTORED] $name <- $($matches[0].FullName)" -ForegroundColor Green
            } elseif ($matches.Count -gt 1) {
                Write-Warning "Many candidates for $name; skipped to avoid wrong model."
            } else {
                Write-Warning "No previous local copy of $name found."
            }
        }
    }
    if (!(Test-Path -LiteralPath $pyExe)) {
        Write-Host '[SETUP] Creating Python 3.11 virtual environment...' -ForegroundColor Cyan
        if (Get-Command py -ErrorAction SilentlyContinue) {
            & py -3.11 -m venv (Join-Path $root '.venv')
        } elseif (Get-Command python -ErrorAction SilentlyContinue) {
            & python -m venv (Join-Path $root '.venv')
        } else { throw 'Please install Python 3.11.' }
        if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $pyExe)) {
            throw 'Failed to create Python environment. Python 3.11 is required.'
        }
    }
    $ver = & $pyExe -c 'import sys; print(sys.version_info.major, sys.version_info.minor, sep=chr(46))'
    if ($LASTEXITCODE -ne 0 -or $ver.Trim() -ne '3.11') {
        throw "Python 3.11 required; current venv is $ver. Keep previous environment unchanged."
    }
    & $pyExe -c 'import torch, cv2, ultralytics, easyocr, customtkinter, pyodbc, yaml, PIL, xlsxwriter, reportlab'
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[SETUP] Installing missing dependencies (Internet required)...' -ForegroundColor Yellow
        & $pyExe -m pip install --disable-pip-version-check -r (Join-Path $root 'requirements.txt')
        if ($LASTEXITCODE -ne 0) { throw 'Dependency install failed; see pip output above.' }
    }
    if ($InstallVerifiedModels -and !$CheckOnly) {
        Write-Host '[MODEL] Attempting verified public checkpoints: YOLO11, VN plates, helmet...' -ForegroundColor Cyan
        Write-Host '[SECURITY] .pt checkpoints may execute Python code when later loaded. Sources/licences in MODEL_SOURCES.md.' -ForegroundColor Yellow
        if ($InstallPhoneDemo) {
            if (!$AcceptPhoneUnknownLicense) {
                Write-Warning 'Phone model has NO stated license. Review MODEL_SOURCES.md. Add -AcceptPhoneUnknownLicense only for personal academic evaluation.'
            } else {
                & $pyExe -m tools.install_demo_models --install --accept-checkpoint-risk --accept-phone-unknown-license --models vehicle plate helmet phone
            }
        } else {
            & $pyExe -m tools.install_demo_models --install --accept-checkpoint-risk --models vehicle plate helmet
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Warning 'Some model downloads FAILED. Program may open but affected functions will be unavailable. See outputs/MODEL_INSTALL_MANIFEST.json.'
        }
    }
    Write-Host '[TEST] Python syntax and selected regression tests...'  -ForegroundColor Cyan
    & $pyExe -m compileall -q app tools training main.py
    if ($LASTEXITCODE -ne 0) { throw 'Python compilation failed' }
    & $pyExe -m unittest test_v47_demo_ocr test_v47_phone_use test_v46_helmet_restore test_final_demo_readiness test_final_headwear_phone_demo -q
    if ($LASTEXITCODE -ne 0) { throw 'Regression test failed. No changes to DB/models.' }
    $preflightArgs = @('-m','tools.preflight_runtime')
    if ($ReadOnlySqlProbe) { $preflightArgs += '--sql' }
    & $pyExe @preflightArgs
    if ($LASTEXITCODE -ne 0) { throw 'Release readiness audit failed.' }
    if ($InstallVerifiedModels) {
        Write-Host '[TEST] Smoke test verified models (weights are loaded, not accuracy-evaluated)...' -ForegroundColor Cyan
        & $pyExe -m tools.smoke_models
        if ($LASTEXITCODE -ne 0) {
            Write-Warning 'Model smoke test reported incomplete. Check outputs/MODEL_SMOKE.json before demo.'
        }
    }
    Write-Host '[NOTE] Phone-use model is optional. If installed, test on real images before demo; unverified accuracy.' -ForegroundColor Yellow
    Write-Host '[NOTE] Results are not evidence of AI accuracy until evaluated on real images.' -ForegroundColor Yellow
    if ($CheckOnly) {
        Write-Host '[OK] Preflight complete. No GUI started.' -ForegroundColor Green
        exit 0
    }
    Write-Host '[RUN] Starting application...' -ForegroundColor Green
    & $pyExe main.py
    if ($LASTEXITCODE -ne 0) { throw "Application exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
