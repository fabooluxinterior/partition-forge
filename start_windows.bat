@echo off
setlocal
cd /d "%~dp0"
if exist .venv\ready.txt goto run
echo First start: installing. This needs internet once and takes a few minutes.
set PY=
for %%v in (3.12 3.13 3.11) do if not defined PY (py -%%v -c "" >nul 2>nul && set PY=py -%%v)
if not defined PY (
  echo Python 3.11, 3.12 or 3.13 ^(64-bit^) was not found.
  echo Install it from https://www.python.org/downloads/ and run this file again.
  pause
  exit /b 1
)
%PY% -m venv .venv || goto fail
.venv\Scripts\python -m pip install --upgrade pip >nul
.venv\Scripts\python -m pip install -r requirements.txt || goto fail
echo ok> .venv\ready.txt
:run
echo Partition Forge is starting at http://127.0.0.1:8765
echo Keep this window open while you work. Close it to stop.
.venv\Scripts\python backend\run.py
pause
exit /b 0
:fail
echo Installation did not finish. Check the message above, then run this file again.
pause
exit /b 1
