@echo off
setlocal enableextensions
:: ============================================================================
:: PROMETHEUS Trading Service — Standalone Background Auto-Start Launcher
:: Runs INTRADAY PAPER mode: 15-minute scans, auto-closes at 15:15 IST
:: ============================================================================

cd /d "%~dp0"
set "ROOT=%CD%"
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=C:\Program Files\Python312\python.exe"

set "LOGDIR=%ROOT%\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1
for /f "usebackq delims=" %%A in (`powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"`) do set "TS=%%A"
set "LOGFILE=%LOGDIR%\prometheus_service_%TS%.log"

echo [%date% %time%] PROMETHEUS service starting... >> "%LOGFILE%"
echo [%date% %time%] Mode: INTRADAY PAPER (15-minute scans, auto-closes at 15:15 IST) >> "%LOGFILE%"

set /a RESTART_COUNT=0
set /a MAX_RESTARTS=20

:run_loop
"%PYTHON%" -u prometheus/main.py paper --intraday --data-source auto --fetch-retries 2 >> "%LOGFILE%" 2>&1
set "EXIT_CODE=%ERRORLEVEL%"

if "%EXIT_CODE%"=="0" goto clean_exit
if %RESTART_COUNT% GEQ %MAX_RESTARTS% goto max_restarts

set /a RESTART_COUNT+=1
echo [%date% %time%] PROMETHEUS exited with code %EXIT_CODE%; restarting (%RESTART_COUNT%/%MAX_RESTARTS%) in 15s... >> "%LOGFILE%"
timeout /t 15 /nobreak >nul
goto run_loop

:max_restarts
echo [%date% %time%] PROMETHEUS reached max crash restarts (%MAX_RESTARTS%); stopping. >> "%LOGFILE%"

:clean_exit
echo [%date% %time%] PROMETHEUS service stopped (exit code %EXIT_CODE%). >> "%LOGFILE%"
endlocal
exit /b %EXIT_CODE%
