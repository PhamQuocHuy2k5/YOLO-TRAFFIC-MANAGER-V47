# Legacy alias only. V47 no longer installs Vietnamese traffic sign models.
$root=Split-Path -Parent $PSCommandPath
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'CHECK_V47_AND_RUN.ps1')
exit $LASTEXITCODE
