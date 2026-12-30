@echo off
title OncoVariant - Clinical Genomic Variant AI Platform Launcher
echo ==========================================================
echo  STARTING ONCOVARIANT CLINICAL GENOMIC AI PLATFORM
echo ==========================================================
echo.

set "PYTHON_CMD=python"
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PYTHON_CMD=%CONDA_PREFIX%\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_CMD=%~dp0.venv\Scripts\python.exe"
if exist "%~dp0genevenv\Scripts\python.exe" set "PYTHON_CMD=%~dp0genevenv\Scripts\python.exe"
echo Using Python: %PYTHON_CMD%

echo [1/2] Launching Backend Server (FastAPI) in new window...
start "OncoVariant Backend (FastAPI)" /D "%~dp0" cmd /k "set KMP_DUPLICATE_LIB_OK=TRUE && "%PYTHON_CMD%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"

echo [2/2] Launching Frontend Server (Vite + React) in new window...
start "OncoVariant Frontend (Vite)" /D "%~dp0frontend" cmd /k "npm run dev"

echo.
echo ==========================================================
echo  Both services launched successfully!
echo  - Frontend: http://localhost:5173
echo  - Backend API: http://localhost:8000
echo ==========================================================
echo.
pause
