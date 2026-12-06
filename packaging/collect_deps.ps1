# STEP 1 — on an internet-connected BUILD machine (Windows x64, Python 3.13 x64 installed).
# Collects every dependency once; afterwards everything is offline.
# STATUS: untested in the development environment (Linux, no network).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path wheelhouse, vendor | Out-Null
py -3.13 -m pip download --only-binary=:all: --platform win_amd64 --python-version 3.13 --implementation cp `
    -r requirements-runtime.txt -d wheelhouse
py -3.13 -m pip download --only-binary=:all: --platform win_amd64 --python-version 3.13 --implementation cp `
    pytest==9.1.1 pyinstaller pyinstaller-hooks-contrib -d wheelhouse
# optional desktop window (QtWebEngine); remove if you prefer the system browser
py -3.13 -m pip download --only-binary=:all: --platform win_amd64 --python-version 3.13 PySide6-Essentials PySide6-Addons -d wheelhouse
py -3.13 packaging/lock_from_wheelhouse.py wheelhouse requirements-all.lock
# the Python installer itself, for the offline training kit
Invoke-WebRequest https://www.python.org/ftp/python/3.13.1/python-3.13.1-amd64.exe -OutFile vendor/python-3.13-amd64.exe
# Inno Setup must be installed on the build machine: https://jrsoftware.org/isinfo.php
Write-Host "Dependencies collected. You can now disconnect the network and run packaging/build_windows.ps1"
