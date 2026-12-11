@echo off
cd /d "%~dp0"
title Ripleytia AI Sound Studio V5.0 - Master Studio Edition
echo Starting Ripleytia AI Sound Studio V5.0...
if exist "%~dp0venv\Scripts\python.exe" (
    "%~dp0venv\Scripts\python.exe" "%~dp0src\super_gui.py"
) else (
    python "%~dp0src\super_gui.py"
)
pause
