# Install the TRAINING KIT on a fresh Windows machine without network.
# Unzip NaqshKhwan-TrainingKit.zip, then in PowerShell:  .\packaging\install_training_kit.ps1
# STATUS: untested in the development environment (Linux).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    Start-Process -Wait vendor\python-3.13-amd64.exe -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1"
}
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install --no-index --find-links wheelhouse --require-hashes -r requirements-all.lock
.\.venv\Scripts\python -m pytest -q tests -k "not headless_browser"
Write-Host "Training kit ready. Activate with .\.venv\Scripts\Activate.ps1"
