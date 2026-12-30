@echo off
rem One-time setup on Windows: creates .venv and installs everything.
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv || python -m venv .venv || goto :error
)
.venv\Scripts\python -m pip install --upgrade pip || goto :error
rem PyPI torch on Windows is CPU-only, so install the CUDA build when an NVIDIA GPU is present.
where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
  echo NVIDIA GPU detected - installing CUDA build of PyTorch
  .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124 || goto :error
)
.venv\Scripts\python -m pip install -e . || goto :error
echo.
echo Done. Start the web app with run_web.bat
pause
exit /b 0
:error
echo Setup failed.
pause
exit /b 1
