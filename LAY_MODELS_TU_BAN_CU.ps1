param([Parameter(Mandatory=$true)][string]$OldProjectPath, [switch]$CopyConfig)
# Copies only explicit model types; never overwrites weights in the new project.
$ErrorActionPreference='Stop'
$dest = Split-Path -Parent $PSCommandPath
$src = $OldProjectPath.Trim().Trim('"').Trim("'")
if (-not (Test-Path -LiteralPath (Join-Path $src 'main.py'))) {
   $nested=Join-Path $src 'YOLO_HP_V46_ACCURACY_COMPLETE'
   if (Test-Path -LiteralPath (Join-Path $nested 'main.py')) { $src=$nested }
   else { throw 'Duong dan cu khong co main.py' }
}
if ((Resolve-Path -LiteralPath $src).Path -eq (Resolve-Path -LiteralPath $dest).Path) { throw 'Thu muc cu va moi giong nhau' }
$allow=@('.pt','.pth','.onnx','.pb','.json')
$sourceModels=Join-Path $src 'models'
if (Test-Path -LiteralPath $sourceModels) {
    Get-ChildItem -LiteralPath $sourceModels -Recurse -File | Where-Object {
        $allow -contains $_.Extension.ToLowerInvariant()
    } | ForEach-Object {
        $relative=$_.FullName.Substring($sourceModels.Length).TrimStart('\','/')
        $target=Join-Path (Join-Path $dest 'models') $relative
        New-Item -ItemType Directory -Force (Split-Path -Parent $target) | Out-Null
        if (Test-Path -LiteralPath $target) {
            Write-Host "[SKIP] Already exists: $relative" -ForegroundColor Yellow
        } else {
            Copy-Item -LiteralPath $_.FullName -Destination $target -ErrorAction Stop
            Write-Host "[COPIED] $relative" -ForegroundColor Green
        }
    }
} else { Write-Warning 'Thu muc cu khong co models/' }
if ($CopyConfig) {
    $oldConfig=Join-Path $src 'config.ini'; $newConfig=Join-Path $dest 'config.ini'
    if (!(Test-Path -LiteralPath $oldConfig)) { throw 'Thu muc cu khong co config.ini' }
    $bak="$newConfig.backup_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
    if (Test-Path -LiteralPath $newConfig) { Copy-Item -LiteralPath $newConfig -Destination $bak }
    Copy-Item -LiteralPath $oldConfig -Destination $newConfig -Force
    Write-Host "[CONFIG] Da chuyen config.ini; file sao luu: $bak" -ForegroundColor Cyan
}
Write-Host 'Da hoan tat sao chep local. Van can kiem tra model voi Python tren may.' -ForegroundColor Cyan
