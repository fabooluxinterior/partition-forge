@echo off
cd /d "%~dp0"
if not exist .venv\ready.txt (
  echo Run start_windows.bat once first.
  pause
  exit /b 1
)
echo Installing the optional AI models. This is a large download.
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 || goto fail
.venv\Scripts\python -m pip install -r requirements-ai.txt || goto fail
.venv\Scripts\python backend\download_models.py || goto fail
echo Done. Start Partition Forge again.
pause
exit /b 0
:fail
echo This did not finish. Partition Forge still works without the AI models.
pause
exit /b 1
