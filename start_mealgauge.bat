
@echo off
title MealGauge AI Launcher

echo ======================================
echo        Starting MealGauge AI
echo ======================================

cd /d "%~dp0"

echo Starting FastAPI Backend...
start "MealGauge Backend" cmd /k "python -m uvicorn backend.main:app --reload"

timeout /t 3 /nobreak >nul

echo Starting Streamlit Dashboard...
start "MealGauge Dashboard" cmd /k "python -m streamlit run frontend/app.py"

echo.
echo MealGauge AI is starting!
echo Dashboard: http://localhost:8501
echo Backend:   http://127.0.0.1:8000
echo.
pause
