```bat
@echo off
title MealGauge AI Launcher

echo ======================================
echo          Starting MealGauge AI
echo ======================================

cd /d "%~dp0"

echo.
echo Starting FastAPI Backend...
start "MealGauge Backend" cmd /k "python -m uvicorn backend.main:app --reload --port 8000"

timeout /t 3 /nobreak >nul

echo.
echo Starting React Frontend...
start "MealGauge React" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo ======================================
echo MealGauge AI is starting!
echo React Dashboard: http://localhost:5173
echo Backend:         http://127.0.0.1:8000
echo API Docs:        http://127.0.0.1:8000/docs
echo ======================================

pause
```