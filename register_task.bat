@echo off
setlocal enableextensions

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "TASK_NAME=PrometheusSignalService"
set "VBS_PATH=%ROOT%\prometheus_service.vbs"

echo Registering Windows Task Scheduler auto-start for PROMETHEUS...
echo Workspace: %ROOT%

powershell -NoProfile -Command "$ErrorActionPreference='Stop'; $act = New-ScheduledTaskAction -Execute 'C:\Windows\System32\wscript.exe' -Argument ('\"' + $env:VBS_PATH + '\"') -WorkingDirectory $env:ROOT; $trg = New-ScheduledTaskTrigger -AtLogOn -User ($env:USERDOMAIN + '\' + $env:USERNAME); $stg = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1); Register-ScheduledTask -TaskName $env:TASK_NAME -Action $act -Trigger $trg -Settings $stg -Description 'PROMETHEUS automated intraday paper daemon (runs outside Antigravity on laptop startup/logon)' -Force | Out-Null; Write-Output '[OK] Scheduled Task registered.'"
if errorlevel 1 goto task_fail

:: Clean up legacy duplicate auto-start entries so only Task Scheduler launches the daemon
reg delete "HKCU\Software\Microsoft\Windows\CurrentVersion\Run" /v "PrometheusSignalService" /f >nul 2>&1
if exist "%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Prometheus.lnk" del /f /q "%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Prometheus.lnk" >nul 2>&1

echo.
echo SUCCESS: Task Scheduler "%TASK_NAME%" is active (battery-safe, standalone, single-instance).
exit /b 0

:task_fail
echo.
echo FAILED: Could not register Windows Task Scheduler task "%TASK_NAME%".
exit /b 1
