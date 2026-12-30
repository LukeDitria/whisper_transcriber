@echo off
cd /d "%~dp0"
.venv\Scripts\python -m whisper_transcriber web %*
pause
