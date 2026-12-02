@echo off
setlocal enabledelayedexpansion
title ChatQA - Autonomous AI Chatbot QA Studio
cd /d "%~dp0"

echo ============================================================
echo   ChatQA Studio - Autonomous AI Chatbot QA
echo ============================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not on PATH.
    echo Please install Python 3.11+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        echo [SETUP] No .env file found. Creating .env from .env.example...
        copy /y ".env.example" ".env" >nul
        echo [TIP] Add your GROQ_API_KEY or GEMINI_API_KEY in the Engines tab, or use Local Ollama.
        echo.
    )
)

REM Check if ChatQA is already running on port 8787
netstat -ano | findstr ":8787 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] ChatQA Studio is already running at http://127.0.0.1:8787
    start "" "http://127.0.0.1:8787"
    exit /b 0
)

echo [START] Launching ChatQA Studio at http://127.0.0.1:8787 ...
echo [INFO]  Keep this window open while testing. Press Ctrl+C to stop.
echo.

python -m backend.app.interfaces.web_server

if errorlevel 1 (
    echo.
    echo [ERROR] ChatQA Studio exited unexpectedly.
    pause
)
endlocal
