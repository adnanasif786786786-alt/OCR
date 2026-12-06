# STEP 2 — build OFFLINE (network may be disabled). Produces:
#   dist/naqsh-khwan-ocr/            one-folder app (naqsh.exe, naqsh-gui.exe, models/, docs/)
#   dist/NaqshKhwanOCR-Setup.exe     user installer (Inno Setup)
#   dist/NaqshKhwan-TrainingKit.zip  developer/training kit (source, wheelhouse, python installer, datasets)
# STATUS: untested in the development environment (Linux).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
py -3.13 -m venv .buildenv
.\.buildenv\Scripts\python -m pip install --no-index --find-links wheelhouse --require-hashes -r requirements-all.lock
.\.buildenv\Scripts\python -m pytest -q tests -k "not headless_browser"
.\.buildenv\Scripts\python -m naqsh check-offline --strict
.\.buildenv\Scripts\pyinstaller packaging\naqsh.spec --noconfirm --clean
$app = "dist\naqsh-khwan-ocr"
New-Item -ItemType Directory -Force -Path "$app\models\default", "$app\docs" | Out-Null
Copy-Item models\default\* "$app\models\default\" -Recurse
Copy-Item README.md, THIRD_PARTY_NOTICES.md, LICENSE "$app\docs\"
Copy-Item docs\*.md "$app\docs\"
New-Item -ItemType Directory -Force -Path "$app\docs\licenses" | Out-Null
Get-ChildItem .buildenv\Lib\site-packages\*.dist-info -Directory | ForEach-Object {
    Get-ChildItem $_.FullName -Recurse -Include LICENSE*, COPYING*, NOTICE* | ForEach-Object {
        Copy-Item $_.FullName ("$app\docs\licenses\" + $_.Directory.Name + "_" + $_.Name) } }
& "$app\naqsh.exe" check-offline --bundle $app --selftest
if ($LASTEXITCODE -ne 0) { throw "offline/forbidden-component check failed" }
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" packaging\installer.iss
Compress-Archive -Force -Path naqsh, scripts, tests, datasets, fonts, docs, packaging, wheelhouse, vendor, `
    requirements-*.txt, requirements-all.lock, README.md, THIRD_PARTY_NOTICES.md, LICENSE `
    -DestinationPath dist\NaqshKhwan-TrainingKit.zip
Write-Host "Done."
