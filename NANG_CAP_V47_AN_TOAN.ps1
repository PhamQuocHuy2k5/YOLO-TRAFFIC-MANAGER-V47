param([string]$TargetDir='')
# Updates ONLY source files in an existing XLA project. Models/.venv/SQL/outputs remain untouched.
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath (Split-Path -Parent $PSCommandPath)).Path
if (-not $TargetDir) { $TargetDir = Read-Host 'Nhap duong dan du an XLA CU co main.py' }
$target = $TargetDir.Trim().Trim('"').Trim("'")
if (-not (Test-Path -LiteralPath (Join-Path $target 'main.py'))) {
    $nested=Get-ChildItem -LiteralPath $target -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'main.py') }
    if (@($nested).Count -eq 1) { $target=@($nested)[0].FullName }
}
if (-not (Test-Path -LiteralPath (Join-Path $target 'main.py'))) { throw 'Target invalid: cannot find main.py' }
$target=(Resolve-Path -LiteralPath $target).Path
if ($target -eq $source) { throw 'This directory already has V47 files. Run CHECK_V47_AND_RUN.ps1 instead.' }
foreach ($must in @('app\gui.py','app\detector.py','app\anpr.py','app\config.py','config.ini')) {
    if (-not (Test-Path -LiteralPath (Join-Path $target $must))) { throw "Target missing $must" }
}
$files=@('app\gui.py','app\detector.py','app\anpr.py','app\config.py','app\phone_use.py',
    'training\train.py','tools\fetch_licensed_datasets.py','tools\prepare_training_data.py',
    'tools\augment_detection_train.py','tools\deploy_phone_model.py','tools\v47_readiness.py',
     'test_v47_phone_use.py','test_v47_dataset_pipeline.py','README_V47_ACCURACY_PHONE.md',
    'requirements.txt','tools\check_readiness.py','SETUP_V44_AND_RUN.ps1',
    'CHECK_V47_AND_RUN.ps1','BAT_DAU_V47.cmd','V47_VERIFICATION.txt')
$stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$backup=Join-Path $target "BACKUP_V47_$stamp"
New-Item -ItemType Directory -Force -Path $backup | Out-Null
$changed=@();$added=@()
try {
  foreach ($f in $files) {
    $src=Join-Path $source $f; $dst=Join-Path $target $f; $bak=Join-Path $backup $f
    if (-not (Test-Path -LiteralPath $src)) { throw "Release missing $f" }
    if (Test-Path -LiteralPath $dst) {
      New-Item -ItemType Directory -Force -Path (Split-Path $bak -Parent) | Out-Null
      Copy-Item -LiteralPath $dst -Destination $bak -Force
      $changed+=$f
    } else { $added+=$f }
    New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst -Force
  }
  $config=Join-Path $target 'config.ini'; $config_backup=Join-Path $backup 'config.ini'
  Copy-Item -LiteralPath $config -Destination $config_backup -Force
  $changed+='config.ini'
  $cfg=Get-Content -LiteralPath $config -Raw -Encoding UTF8
  $cfg=[regex]::Replace($cfg,'(?m)^traffic_sign_enabled\s*=.*$','traffic_sign_enabled = no')
  $defaults=@{'phone_use_enabled'='no';'phone_use_model'='models/phone_use.pt';
              'phone_use_conf'='0.50';'phone_use_imgsz'='832';'phone_use_stride'='8';
              'anpr_quality_adaptive_ocr'='yes'}
  foreach($name in $defaults.Keys) {
    if ($cfg -notmatch "(?m)^$name\s*=") { $cfg += "`n$name = $($defaults[$name])" }
  }
  Set-Content -LiteralPath $config -Value $cfg -Encoding UTF8
  $python=Join-Path $target '.venv\Scripts\python.exe'
  if (-not (Test-Path -LiteralPath $python)) { Write-Warning 'No .venv in target; use CHECK_V47_AND_RUN.ps1 to install Python dependencies.'; $python='py'; $extra=@('-3.11') }
  else { $extra=@() }
  Push-Location -LiteralPath $target
  try {
    & $python @extra -m compileall -q app tools training
    if ($LASTEXITCODE -ne 0) { throw 'Compile failure' }
    & $python @extra -m unittest test_v47_phone_use test_v47_dataset_pipeline -q
    if ($LASTEXITCODE -ne 0) { throw 'V47 tests failed' }
  } finally { Pop-Location }
  Write-Host "[OK] Installed source V47 in $target" -ForegroundColor Green
  Write-Host "[BACKUP] $backup" -ForegroundColor Cyan
  Write-Host '[SAFE] Existing SQL config, weights, .venv, outputs preserved. Traffic-sign switch disabled.' -ForegroundColor Green
  Write-Host '[NEXT] Open RUN_APP.bat, then review phone-use model readiness.' -ForegroundColor Yellow
} catch {
  foreach($f in $changed) { Copy-Item -LiteralPath (Join-Path $backup $f) -Destination (Join-Path $target $f) -Force }
  foreach($f in $added) { $p=Join-Path $target $f; if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force } }
  throw "Upgrade failed; restored backups: $($_.Exception.Message)"
}
