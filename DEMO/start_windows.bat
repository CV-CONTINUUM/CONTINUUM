@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 py -3.12 -m venv .venv
 if errorlevel 1 (
  echo Install Python 3.12 with the Python launcher, then reopen this file.
  pause
  exit /b 1
 )
)
fc /b requirements.txt .venv\installed >nul 2>&1
if errorlevel 1 (
 .venv\Scripts\python.exe -m pip install -r requirements.txt
 if errorlevel 1 goto failed
 copy /y requirements.txt .venv\installed >nul
)
.venv\Scripts\python.exe server.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or launch stopped. Review the message above.
pause
exit /b 1
