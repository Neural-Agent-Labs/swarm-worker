@echo off
chcp 65001 >nul 2>&1
title SWARM Worker
cd /d "%~dp0"

REM Opens the control panel in the browser (launcher_gui.py). Pass --console to
REM get the arrow-key terminal menu instead: useful over SSH or on a box with
REM no browser.
set ENTRY=launcher_gui.py
if /I "%~1"=="--console" (
    set ENTRY=launcher_ui.py
    shift
)

REM The engine's own environment first (env_venv, env_uv and env_conda are the
REM names its setup.py gives them), then the system python.
set "PY="
for %%E in (env env_venv env_uv env_conda) do (
    if not defined PY if exist "Wan2GP\%%E\python.exe" set "PY=Wan2GP\%%E\python.exe"
    if not defined PY if exist "Wan2GP\%%E\Scripts\python.exe" set "PY=Wan2GP\%%E\Scripts\python.exe"
)
if not defined PY set "PY=python"
"%PY%" %ENTRY% %*

if errorlevel 1 pause
