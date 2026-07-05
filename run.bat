@echo off
title GenExpression & Cancer RNA Diagnostic Platform launcher
echo ==========================================================
echo  STARTING GENEXPRESSION ^& CANCER RNA DIAGNOSTIC PLATFORM
echo ==========================================================
echo.

echo [1/2] Launching Backend Server (FastAPI) in new window...
start "GenExpression Backend (FastAPI)" cmd /k "cd /d %~dp0 && set KMP_DUPLICATE_LIB_OK=TRUE && D:\ThirdYearsInHell\conda_envs\geneenv\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000"

echo [2/2] Launching Frontend Server (Vite + React) in new window...
start "GenExpression Frontend (Vite)" cmd /k "cd /d %~dp0frontend && npm run dev"

echo.
echo ==========================================================
echo  Both services launched successfully!
echo  - Frontend: http://localhost:5173
echo  - Backend API: http://localhost:8000
echo ==========================================================
echo.
pause
