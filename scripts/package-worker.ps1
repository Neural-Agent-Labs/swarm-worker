# Package NAL Wan2GP Worker for distribution (Windows PowerShell).
#
# This script now delegates to build-portable.ps1, which creates a FULLY
# self-contained package — embedded Python + venv, no prerequisites on the
# target machine beyond an NVIDIA GPU driver.
#
# Usage: .\scripts\package-worker.ps1 [-Version 0.2.0] [-Zip] [-DownloadUrl URL]
#
# Without -Zip you get the built folder only. -Zip additionally writes the
# archive, its .sha256 and the download page; -DownloadUrl puts a real link
# on that page once the hosting channel is decided.
#
# Prerequisites (build machine only):
#   uv — winget install astral-sh.uv

param(
    [string]$Version = "0.1.0",
    [switch]$Zip,
    [string]$DownloadUrl = "",
    [int]$CompressLevel = 6
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

& "$ScriptDir\build-portable.ps1" -Version $Version -Zip:$Zip -DownloadUrl $DownloadUrl -CompressLevel $CompressLevel
