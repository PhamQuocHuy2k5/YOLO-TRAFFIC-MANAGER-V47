$root = Split-Path -Parent $PSCommandPath
Set-Location -LiteralPath $root
& '.\.venv\Scripts\python.exe' 'main.py'
