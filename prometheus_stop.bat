@echo off
setlocal enableextensions
:: ============================================================================
:: PROMETHEUS Service — Clean Stopper (Windows 11 compatible, no wmic)
:: Stops Scheduled Task + any detached cmd/wscript/python Prometheus daemons
:: ============================================================================

cd /d "%~dp0"
set "ROOT=%CD%"
if not exist "%ROOT%\logs" mkdir "%ROOT%\logs" >nul 2>&1

echo Stopping PROMETHEUS service...

schtasks /End /TN "PrometheusSignalService" >nul 2>&1

powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and ($_.CommandLine -match 'prometheus_service\.(bat|vbs)|prometheus[/\\]main\.py.*(paper|semi_auto|full_auto|dry_run|signal)') } | ForEach-Object { Write-Output ('Stopping PID ' + $_.ProcessId + ' (' + $_.Name + ')'); Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

echo PROMETHEUS service stopped.
echo [%date% %time%] Service stopped manually. >> "%ROOT%\logs\prometheus_service.log"
if /i "%~1"=="--no-pause" exit /b 0
if /i "%~1"=="-y" exit /b 0
pause
endlocal
