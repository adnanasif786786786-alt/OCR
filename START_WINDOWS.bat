@echo off
rem ============================================================
rem   Naqsh Khwan OCR  --  double-click to run (Windows)
rem   Pehli baar: Python aur libraries set karega (internet chahiye).
rem   Uske baad: seedha khul jayega (internet ki zaroorat nahi).
rem ============================================================
setlocal
cd /d "%~dp0"
chcp 65001 >nul
title Naqsh Khwan OCR

echo.
echo   ====== Naqsh Khwan OCR ======
echo.

rem --- 1. Python dhoondo ---
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY ( where python >nul 2>nul && set "PY=python" )

if not defined PY (
  echo   [!] Python is computer par nahi mila.
  echo.
  echo   Aik baar Python install karna hoga ^(free, 1 click^):
  echo       https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe
  echo.
  echo   ZAROORI: install karte waqt neeche "Add python.exe to PATH" par tick lagayen.
  echo   Browser mein download link khol raha hoon...
  start "" "https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe"
  echo.
  echo   Install ke baad is file ^(START_WINDOWS.bat^) ko dobara double-click karen.
  pause
  exit /b 1
)

rem --- 2. Pehli baar: venv + libraries ---
if not exist ".venv\Scripts\python.exe" (
  echo   Pehli baar setup ho raha hai... ^(chand minute, internet chahiye^)
  %PY% -m venv .venv
  if errorlevel 1 ( echo   [!] venv nahi bana. & pause & exit /b 1 )
  if exist "wheelhouse\" (
    echo   Libraries wheelhouse se ^(offline^) lag rahi hain...
    ".venv\Scripts\python.exe" -m pip install --no-index --find-links wheelhouse -r requirements-runtime.txt
  ) else (
    echo   Libraries download ho rahi hain...
    ".venv\Scripts\python.exe" -m pip install -r requirements-runtime.txt
  )
  if errorlevel 1 ( echo   [!] Libraries install nahi huin. Internet check karen aur dobara chalayen. & pause & exit /b 1 )
  echo   Setup mukammal.
)

rem --- 2b. EasyOCR (pretrained, optional). Ek baar banta hai; nakam ho to apna model chalega.
if exist "models\easyocr\craft_mlt_25k.pth" if not exist ".venv_ocr313\Scripts\python.exe" (
  echo   EasyOCR ka mahol bana rahe hain ^(ek baar, bara download^)...
  py -3.13 -m venv .venv_ocr313
  if not errorlevel 1 ".venv_ocr313\Scripts\python.exe" -m pip install -r requirements-ocr.txt
  if errorlevel 1 echo   [!] EasyOCR install nahi hua. Scanner apna model istemal karega.
)

rem --- 3. Server chalao + browser khol do ---
set "URLFILE=%TEMP%\naqsh_url.txt"
if exist "%URLFILE%" del "%URLFILE%" >nul 2>nul
set "NAQSH_MODEL_DIR=%~dp0models\versions\v3_panj_v3"

echo   Editor chal raha hai... ^(yeh window khula rakhen^)
start "Naqsh Khwan OCR server" /min ".venv\Scripts\python.exe" -m naqsh gui --scanner --lan --project "%USERPROFILE%\Documents\NaqshProjects\default" --port 8700 --no-browser --url-file "%URLFILE%"

rem URL file ka intezar (max ~15 sec), phir browser khol do
set /a tries=0
:waiturl
if exist "%URLFILE%" goto openurl
set /a tries+=1
if %tries% gtr 30 goto fallback
ping -n 2 127.0.0.1 >nul
goto waiturl

:openurl
set /p URL=<"%URLFILE%"
echo   Browser mein khol raha hoon: %URL%
start "" "%URL%"
goto done

:fallback
echo   Browser khud nahi khula. Apne browser mein yeh kholen: http://127.0.0.1:8700/
start "" "http://127.0.0.1:8700/"

:done
echo.
echo   Band karne ke liye editor mein "x" dabayen, ya yeh window band kar den.
echo.
pause
endlocal
