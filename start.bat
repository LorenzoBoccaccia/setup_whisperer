@echo off
@REM Copyright (C) 2026 Lorenzo Boccaccia
@REM SPDX-License-Identifier: GPL-3.0-or-later
rem Double-clickable entry point; bootstrap.ps1 sets up anything missing.
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\bootstrap.ps1" %*
set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" (
    echo.
    echo Startup failed - see the messages above.
    pause
)
exit /b %STATUS%
