@echo off
chcp 65001 >nul 2>&1
title HIVE SWARM Worker
cd /d "%~dp0"

REM Opens the control panel in the browser (launcher_gui.py). Pass --console to
REM get the old arrow-key terminal menu instead — useful over SSH or on a box
REM with no browser.
set ENTRY=launcher_gui.py
if /I "%~1"=="--console" (
    set ENTRY=launcher_ui.py
    shift
)

REM Try Wan2GP env first, then system python
if exist "Wan2GP\env\python.exe" (
    "Wan2GP\env\python.exe" %ENTRY% %*
) else if exist "Wan2GP\env\Scripts\python.exe" (
    "Wan2GP\env\Scripts\python.exe" %ENTRY% %*
) else (
    python %ENTRY% %*
)

if errorlevel 1 pause
