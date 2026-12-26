# Build a fully portable SWARM Worker package — no Python install needed on target machine.
#
# Embeds the standalone CPython 3.11 distribution itself (not a venv around it)
# The resulting folder can be zipped and handed to any user with an NVIDIA GPU driver.
# The package includes the full launcher TUI, worker agent, runtimes and model manager.
#
# Usage: .\scripts\build-portable.ps1 [-Version 0.2.0]
#
# Prerequisites (only on the BUILD machine):
#   - uv (https://astral.sh/uv)  — winget install astral-sh.uv
#   - internet access (PyPI + download.pytorch.org)

param(
    [string]$Version = "0.1.0",
    # Off by default: archiving ~7 GB costs minutes, and most builds are run to
    # test that the package boots, not to ship it. Pass -Zip for a release.
    [switch]$Zip,
    # Where the archive will be served from. Optional -- the page is written
    # either way and says the link is not set when this is absent, because the
    # channel is not ours to decide.
    [string]$DownloadUrl = "",
    # 6 is the zlib default and favours the user's download; 1 finishes in
    # roughly a third of the time for a few percent more bytes.
    [int]$CompressLevel = 6
)

$ErrorActionPreference = "Stop"

# Resolved rather than assumed: the script is invoked both directly and by
# package-worker.ps1, and $PWD is the repository root in one case only.
$ScriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

$PythonVersion = "3.11"
$OutDir = "dist\nal-worker-$Version"

Write-Host "=== Building SWARM Worker Portable v$Version ===" -ForegroundColor Cyan

# ---------------------------------------------------------------------------
# 1. Verify uv is available
# ---------------------------------------------------------------------------
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv is not installed. Install with: winget install astral-sh.uv"
    exit 1
}

# ---------------------------------------------------------------------------
# 2. Create output directory
# ---------------------------------------------------------------------------
if (Test-Path $OutDir) {
    Remove-Item -Recurse -Force $OutDir
}
New-Item -ItemType Directory -Path $OutDir | Out-Null

# ---------------------------------------------------------------------------
# 3. Ensure standalone Python 3.11 is available via uv
# ---------------------------------------------------------------------------
Write-Host "Installing Python $PythonVersion via uv (skipped if already cached)..."
# uv announces "Python 3.11 is already installed" on **stderr**, not
# stdout, and returns 0. With $ErrorActionPreference = "Stop" above,
# PowerShell 5.1 turns a native command's stderr into a terminating
# NativeCommandError as soon as anything redirects it -- so the obvious way
# to keep a build log,
#
#     .\scripts\build-portable.ps1 -Version 0.4.0 2>&1 > build.log
#
# kills the build on a *success* message, at step 3 of 12, before anything
# is downloaded. Neutralise the preference across the native call and judge
# it by its exit code, which is the thing that actually reports failure.
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
uv python install $PythonVersion
$uvRc = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($uvRc -ne 0) { throw "uv python install $PythonVersion failed (exit $uvRc)" }
$PythonPath = (uv python find $PythonVersion).Trim()
Write-Host "  Python binary: $PythonPath"

# ---------------------------------------------------------------------------
# 4. Embed the standalone interpreter itself — NOT a venv around it
#
# `uv venv` produces a `python.exe` that is a ~45 KB trampoline: it spawns the
# real interpreter from the absolute path recorded in pyvenv.cfg
# (`home = C:\Users\<builder>\AppData\Roaming\uv\python\cpython-3.11-...`).
# That path exists only on the machine that ran this script, so the package
# built fine, ran fine here, and died on the first target machine with
#
#     error: uv trampoline failed to spawn Python child process
#     Caused by: entity not found (os error 2)
#
# — while claiming, in its own README, that no Python installation is required.
#
# python-build-standalone (what `uv python install` fetches) is relocatable on
# its own: ~70 MB carrying python.exe, python311.dll, DLLs\ and Lib\, and it
# ships pip. Copying that whole tree and installing straight into it gives an
# interpreter that resolves everything relative to itself, wherever the folder
# ends up. There is no venv and no pyvenv.cfg in the package by design.
# ---------------------------------------------------------------------------
$PythonDist = Split-Path -Parent $PythonPath
Write-Host "Embedding standalone Python from $PythonDist ..."
$rcPy = robocopy $PythonDist "$OutDir\python" /E /XJ /R:1 /W:1 /NP /NDL /NJH /NJS
if ($LASTEXITCODE -ge 8) {
    throw "failed to copy the standalone Python distribution (robocopy $LASTEXITCODE)"
}

$VenvPython = "$OutDir\python\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "$VenvPython missing - the embedded interpreter did not copy."
}
if (Test-Path "$OutDir\python\pyvenv.cfg") {
    # A venv marker here means we are shipping a trampoline again.
    throw "pyvenv.cfg present in the embedded Python - that package would not be portable."
}

# The distribution ships a PEP 668 marker reading "This Python installation is
# managed by uv and should not be modified", and both uv and pip honour it by
# refusing to install anything. That is the right default for the interpreter
# uv manages in its own directory — but this is our private copy, unpacked into
# an application bundle that uv will never see again, and installing into it is
# the entire point. Drop the marker on the copy only; the original is untouched.
Remove-Item "$OutDir\python\Lib\EXTERNALLY-MANAGED" -Force -ErrorAction SilentlyContinue

# Helper: install into the embedded interpreter. `--system` is required because
# it is a real interpreter rather than a virtual environment; uv refuses
# otherwise. Everything lands in python\Lib\site-packages, beside the exe.
function Install-UvPackages {
    param([string[]]$Packages, [string[]]$ExtraArgs = @())
    $allArgs = @("pip", "install", "--python", $VenvPython, "--system") + $Packages + $ExtraArgs
    & uv @allArgs
    if ($LASTEXITCODE -ne 0) {
        throw "uv pip install failed for: $($Packages -join ' ')"
    }
}

# ---------------------------------------------------------------------------
# 5. Install core application + worker agent dependencies
# ---------------------------------------------------------------------------
Write-Host "Installing application dependencies..."
Install-UvPackages @(
    "fastapi",
    "uvicorn[standard]",
    "httpx",
    "pydantic",
    "pydantic-settings",
    "pillow",
    "redis",
    "PyJWT",
    "cryptography",
    "aiofiles",
    "mutagen",
    "python-socketio"
)

# ---------------------------------------------------------------------------
# 6. Install PyTorch with CUDA 12.8 (cu128 wheel index)
# ---------------------------------------------------------------------------
Write-Host "Installing PyTorch with CUDA support (cu128)..."
Write-Host "  NOTE: This downloads ~2-3 GB. It will be cached by uv for future builds."
Install-UvPackages `
    -Packages @("torch", "torchvision", "torchaudio") `
    -ExtraArgs @("--index-url", "https://download.pytorch.org/whl/cu128")

# ---------------------------------------------------------------------------
# 6b. Install Wan2GP engine dependencies (mmgp, diffusers, transformers, ...)
#
# Required: wgp.py hard-exits when the installed mmgp does not match its pinned
# target_mmgp_version, so a package without this step ships a worker that can
# serve the FastAPI shell but cannot load the engine.
#
# Installed AFTER torch on purpose — requirements.txt does not pin torch itself,
# so the cu128 wheels above survive; the reverse order would overwrite them
# with the default PyPI (CPU) build.
# ---------------------------------------------------------------------------
$EngineReqs = "Wan2GP\requirements.txt"
if (-not (Test-Path $EngineReqs)) {
    throw "$EngineReqs not found - cannot install engine dependencies. The engine tree looks incomplete; refusing to ship a package that reports itself installed but cannot load wgp.py."
}
Write-Host "Installing Wan2GP engine dependencies from $EngineReqs..."
Install-UvPackages -Packages @("-r", $EngineReqs)

# ---------------------------------------------------------------------------
# 7. Copy application source code (full worker stack)
#    Wan2GP: code only — exclude model weights and caches (downloaded at runtime)
# ---------------------------------------------------------------------------
Write-Host "Copying application code..."
Copy-Item -Recurse "app"           "$OutDir\app"
Copy-Item -Recurse "worker_agent"  "$OutDir\worker_agent"
Copy-Item -Recurse "runtimes"      "$OutDir\runtimes"
# worker_gui is what the .bat actually opens; shipping the package without it
# would leave Launch_SWARM_Worker.bat pointing at a file that is not there.
Copy-Item -Recurse "worker_gui"    "$OutDir\worker_gui"
Copy-Item          "launcher_gui.py" "$OutDir\launcher_gui.py"
Copy-Item          "launcher_ui.py"  "$OutDir\launcher_ui.py"
Copy-Item          "launcher.py"     "$OutDir\launcher.py"
Copy-Item          "model_manager.py" "$OutDir\model_manager.py"
# The engine's own answer to "what files does this model load", read at
# runtime as model_manager.SNAPSHOT_FILE. Leaving it out does not degrade
# the package, it inerts it: every model_type becomes unenumerable,
# check_model_status answers "unknown" for all of them, the runtime drops
# every alias, and the worker advertises nothing and is never given a job --
# however many weights the user downloaded. Same omission that once shipped
# a worker_agent with no p2p directory in it.
Copy-Item          "engine-model-files.json" "$OutDir\engine-model-files.json"
# Which engine this package was built with: launcher.py reads it for `status`.
Copy-Item          "engine-pin.json" "$OutDir\engine-pin.json"

# Fail the build rather than ship a package whose front door is missing.
foreach ($required in @("worker_gui\server.py", "worker_gui\static\index.html", "launcher_gui.py")) {
    if (-not (Test-Path "$OutDir\$required")) {
        throw "$required missing from the package - Launch_SWARM_Worker.bat would open nothing."
    }
}
if (Test-Path ".env.example") {
    Copy-Item ".env.example" "$OutDir\.env.example"
}

# Wan2GP engine — exclude large model directories (weights downloaded on first run)
Write-Host "Copying Wan2GP engine (code only, excluding model weights)..."
# Keep in sync with ENGINE_EXCLUDES in scripts/build-portable.sh and the
# Wan2GP/* entries in .dockerignore. "outputs" is the directory wgp_config.json
# actually writes to (save_path/image_save_path); "output" alone missed it.
$WanExcludeDirs = @(".hf_cache", "ckpts", "venv", "env", ".venv", "output",
                    "outputs", "finetunes",
                    "__pycache__", ".pytest_cache", ".ruff_cache", ".git")
$WanExcludeArgs = $WanExcludeDirs | ForEach-Object { "/XD", $_ }

# /XJ — do not follow junctions. The engine tree carries at least one
# (thirdparty/InstantDrag/demo/checkpoints), and after the 2026-07-18 repo move
# it dangles at a drive letter that no longer exists. Robocopy recursed into it,
# failed, and returned 9 (= 1 copied + 8 failed), which tripped the guard below
# and killed every build — even though all 2608 files and 497 directories had
# copied. Junctions here only ever point at model weights, which this copy is
# excluding anyway, so skipping them is also correct on a healthy checkout.
#
# /R:1 /W:1 — a genuinely locked file should fail in a second, not after
# robocopy's default 30 retries at 30s apart (fifteen minutes per file).
#
# The summary is NOT suppressed (/NJS removed): when this does fail, the
# Dirs/Files FAILED counts are the only way to tell a dangling link apart from
# a real copy error.
$rcOutput = robocopy "Wan2GP" "$OutDir\Wan2GP" /E /XJ /R:1 /W:1 /NP /NDL /NJH @WanExcludeArgs
$rc = $LASTEXITCODE
if ($rc -ge 8) {
    $rcOutput | Select-Object -Last 12 | ForEach-Object { Write-Host $_ }
    throw "robocopy Wan2GP failed with exit code $rc (see the FAILED counts above)"
}
Write-Host "  Wan2GP engine copied (models excluded)"
# ---------------------------------------------------------------------------
# 7b. Assemble LICENSES\
#
# The package redistributes the WanGP engine, and that license names the
# compliance path for a bundle: preserve in-tree notices, and put the standard
# license texts in a LICENSES directory. The first half happened by accident --
# the engine copy above carries 600-odd notice files -- and the second half did
# not happen at all, in any build so far.
#
# The engine text is a hard failure, not a warning. Shipping a bundle of
# somebody else's code with their license removed is the one packaging mistake
# that is not fixable after the fact.
# ---------------------------------------------------------------------------
Write-Host "Assembling LICENSES\..."
$LicDir = "$OutDir\LICENSES"
New-Item -ItemType Directory -Force $LicDir | Out-Null

if (-not (Test-Path "Wan2GP\LICENSE.txt")) {
    throw "Wan2GP\LICENSE.txt is missing - refusing to ship the engine without its license."
}
Copy-Item "Wan2GP\LICENSE.txt" "$LicDir\WANGP-COMMUNITY-2.0.txt"

if (-not (Test-Path "LICENSE")) {
    throw "LICENSE is missing from the repository root - the package would not say what our own code is."
}
Copy-Item "LICENSE" "$LicDir\NAL-WORKER.txt"
Copy-Item "LICENSE" "$OutDir\LICENSE.txt"
Copy-Item "NOTICE" "$OutDir\NOTICE.txt"
if (Test-Path "THIRD-PARTY-NOTICES.md") {
    Copy-Item "THIRD-PARTY-NOTICES.md" "$OutDir\THIRD-PARTY-NOTICES.md"
}

# The interpreter's own texts. Warned about rather than fatal: which files a
# standalone build ships has changed between uv releases before, and a missing
# Tk notice should not stop a release when the engine's is present.
$Embedded = @{
    "python\LICENSE.txt"              = "PYTHON.txt"
    "python\tcl\tk8.6\license.terms"  = "TCL-TK.txt"
}
foreach ($src in $Embedded.Keys) {
    if (Test-Path "$OutDir\$src") {
        Copy-Item "$OutDir\$src" "$LicDir\$($Embedded[$src])"
    } else {
        Write-Warning "expected license text not found in the embedded interpreter: $src"
    }
}

# Count what survived the engine copy, and say so in the index. A number that
# collapses to single digits in some future build is the visible symptom of an
# exclude rule that started eating notice files.
$InTree = @(Get-ChildItem -Recurse -File "$OutDir\Wan2GP" -Include "LICENSE*", "COPYING*", "*.license", "license.terms" -ErrorAction SilentlyContinue).Count
$indexText = @"
SWARM Worker $Version - license notices
=======================================

This package is mostly other people's code.

  NAL-WORKER.txt             NAL's own code (worker_agent, worker_gui, app,
                             runtimes, the launchers). Apache-2.0; see NOTICE.txt.

  WANGP-COMMUNITY-2.0.txt    The video engine, WanGP / Wan2GP, which does the
                             actual generating. Free to use, including inside a
                             company; selling it, white-labelling it, embedding
                             it in a paid product or offering paid hosted access
                             to it needs a separate written license from its
                             authors.

                             Credit where it is due: outputs from this worker
                             are produced by WanGP.

  PYTHON.txt                 The embedded CPython 3.11 interpreter (PSF).
  TCL-TK.txt                 Tcl/Tk, which ships inside that interpreter.

Everything else keeps its notice where it sits in the tree: $InTree license
files under Wan2GP\, and per-package metadata under
python\Lib\site-packages\<name>-<version>.dist-info\.

Model weights are NOT in this package. They are downloaded on first run and
carry their own licenses, some of which restrict commercial use. Read the
license of the model you intend to run.

See THIRD-PARTY-NOTICES.md next to this directory for the full picture.
"@
$Utf8NoBomLic = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText((Join-Path $PWD "$LicDir\INDEX.txt"), $indexText, $Utf8NoBomLic)
Write-Host "  LICENSES\: 4 texts + INDEX.txt ($InTree in-tree notices preserved under Wan2GP\)"


# ---------------------------------------------------------------------------
# 8. Create pre-installed version marker (.worker/version.json)
#    This tells the launcher TUI that the engine is already installed so
#    "Start working" is immediately available without running install first.
# ---------------------------------------------------------------------------
Write-Host "Creating version marker..."
New-Item -ItemType Directory -Force "$OutDir\.worker" | Out-Null
$VersionData = [ordered]@{
    version        = $Version
    engine_commit  = "portable"
    installed_at   = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    updated_at     = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    portable       = $true
}
$json = $VersionData | ConvertTo-Json
# UTF8Encoding($false), NOT [Text.Encoding]::UTF8 -- the latter writes a BOM,
# and Python's json.load rejects one outright. That made every packaged
# worker die on `start-earn` before it ever reached the engine.
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText((Join-Path $PWD "$OutDir\.worker\version.json"), $json, $Utf8NoBom)

# ---------------------------------------------------------------------------
# 9. Create Windows launch script — opens the control panel
# ---------------------------------------------------------------------------
@'
@echo off
title SWARM Worker
echo ==========================================
echo   SWARM Worker v__VERSION__
echo   Distributed GPU Inference Network
echo ==========================================
echo.
echo Opening the control panel in your browser...
echo Keep this window open while the worker runs.
echo.

set PYTHONPATH=%~dp0
set NAL_WAN2GP_PORT=8050

REM Use the embedded Python environment bundled with this package.
REM launcher_gui.py serves the control panel and opens it in the default
REM browser. Run with --console for the arrow-key terminal menu instead.
if /I "%~1"=="--console" (
    "%~dp0python\python.exe" "%~dp0launcher_ui.py"
) else (
    "%~dp0python\python.exe" "%~dp0launcher_gui.py"
)

if errorlevel 1 (
    echo.
    echo Worker failed to start. Check the error messages above.
    pause
)
'@.Replace("__VERSION__", $Version) | Set-Content -Encoding ASCII "$OutDir\Launch_SWARM_Worker.bat"

# Keep a simple "start service only" script as fallback
@'
@echo off
title SWARM Worker - Service
set PYTHONPATH=%~dp0
set NAL_WAN2GP_PORT=8050
REM 127.0.0.1, not 0.0.0.0: this is a GPU engine with a job queue, and it
REM treats a caller-supplied X-User-ID header as proof of identity (correct
REM behind an API gateway, and nowhere else). On the open bind anything on
REM the same network could submit renders and read other people's results.
set NAL_WAN2GP_TRUST_PROXY_USER_HEADER=0
"%~dp0python\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port %NAL_WAN2GP_PORT%
if errorlevel 1 ( echo Worker failed to start. & pause )
'@ | Set-Content -Encoding ASCII "$OutDir\Launch_Service_Only.bat"

# ---------------------------------------------------------------------------
# 10. Create Linux / macOS launch script
# ---------------------------------------------------------------------------
$shContent = @"
#!/bin/bash
# SWARM Worker v$Version
set -e
DIR="`$(cd "`$(dirname "`$0")" && pwd)"
export PYTHONPATH="`$DIR"
export NAL_WAN2GP_PORT=8050

echo "=========================================="
echo "  SWARM Worker v$Version"
echo "  Distributed GPU Inference Network"
echo "=========================================="

if [ "`${1:-}" = "--console" ]; then
  exec "`$DIR/python/bin/python" "`$DIR/launcher_ui.py"
fi
echo "Opening the control panel in your browser..."
"`$DIR/python/bin/python" "`$DIR/launcher_gui.py"
"@
# No BOM: these three bytes would sit in front of `#!/usr/bin/env bash`, and a
# shebang is only a shebang when `#!` are the file's first two bytes -- with a
# BOM the kernel refuses to exec it at all on Linux and macOS.
[System.IO.File]::WriteAllText((Join-Path $PWD "$OutDir\launch-swarm-worker.sh"), $shContent, $Utf8NoBom)

# ---------------------------------------------------------------------------
# 11. Create README for end users
# ---------------------------------------------------------------------------
$readmeContent = @"
SWARM Worker v$Version
==============================
Runs AI jobs on your own GPU

QUICK START
-----------
  Windows : Double-click  Launch_SWARM_Worker.bat
  Linux   : Run           ./launch-swarm-worker.sh

Your browser opens a control panel. Everything is done there - no commands
to type, no Python to install. A small console window stays open behind it;
leave it open while the worker runs.

SETUP (first time)
------------------
There are three ways to run this worker.

  A. Work for the shared SWARM network (needs a free NAL account).
     The network is at an early stage and there may be little work on it.
       1. Run the launcher (above) - the control panel opens by itself
       2. Click "Sign in" and use your NAL account
       3. Click "Download required"  (one time; the panel shows the size)
       4. Click "Start working" to join the network

  B. Work only for your own machines - no account, nothing billed
       1. Run the launcher, find "Local group" in the panel
       2. On one machine: name a group and click Create, then Serve
       3. Click Invite, and send the code to your other machines privately
       4. On each of them: paste the code into Join

     Group traffic never leaves your local network and no NAL service is
     contacted. Anyone holding an invite code is a member, so treat it like a
     password. Both modes can run at once: your machines get first claim on
     the work and the network fills the idle time.

  C. Work for a hub you run yourself (SWARM Lite) - no account
       Set the variables SWARM_HUB_URL and SWARM_HUB_KEY to the address and
       the key of your hub, run the launcher, and click "Start working".
       The hub: https://github.com/Neural-Agent-Labs/swarm-lite

The panel always shows one next step, so just follow the button.

IF THE OTHER MACHINES CANNOT SEE EACH OTHER
-------------------------------------------
Almost always Windows Firewall, not your router. Click "Check setup" in the
Local group panel - it tests each step and prints the exact command to fix
whatever failed. Approve the Windows prompt when it appears.

NO BROWSER? (servers, SSH)
--------------------------
  Windows : Launch_SWARM_Worker.bat --console
  Linux   : ./launch-swarm-worker.sh --console

REQUIREMENTS
------------
  - NVIDIA GPU: 16 GB of VRAM for video, 13 GB for images. Text models run
    through Ollama and need what the model you choose needs.
  - NVIDIA GPU driver 525+ (no CUDA toolkit needed - bundled in PyTorch)
  - Disk space for the models you choose (11 to 40 GB each) and 20 GB kept
    free: below that the worker stops asking for jobs.

CREDITS AND LICENSES
--------------------
  The video generation itself is done by WanGP (Wan2GP), used here under the
  WanGP Community License 2.0. Credit it if you sell or license what this
  worker produces for you - its authors ask for that, and it is the only
  thing they ask.

  Full texts are in LICENSES\, and LICENSES\INDEX.txt says what covers what.
  Model weights are downloaded on first run and carry their own licenses,
  some of which restrict commercial use.

SUPPORT
-------
  https://github.com/Neural-Agent-Labs/swarm-worker
  Telegram: https://t.me/naldigital
"@
[System.IO.File]::WriteAllText((Join-Path $PWD "$OutDir\README.txt"), $readmeContent, $Utf8NoBom)

# ---------------------------------------------------------------------------
# 12. Portability self-check
#
# The one property this package promises is that it runs on a machine with no
# Python. Assert it here rather than discovering it on a user's PC: resolve
# sys.prefix and sys.executable through the embedded interpreter and require
# both to sit INSIDE the package. A trampoline pointing at the build machine's
# uv directory fails this immediately.
# ---------------------------------------------------------------------------
Write-Host "Verifying the package is self-contained..."
$OutFull = (Resolve-Path $OutDir).Path
$probe = & $VenvPython -c "import sys; print(sys.prefix); print(sys.executable)" 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "the embedded interpreter cannot start: $probe"
}
foreach ($line in @($probe)) {
    if (-not $line.StartsWith($OutFull, [StringComparison]::OrdinalIgnoreCase)) {
        throw "embedded Python resolves OUTSIDE the package ($line) - it would not run on a machine without this build environment."
    }
}
$prevPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = $OutFull   # the launchers set this too; worker_gui lives here, not in site-packages
$importCheck = & $VenvPython -c "import fastapi, uvicorn, httpx, torch, worker_gui.server" 2>&1
$importOk = ($LASTEXITCODE -eq 0)
$env:PYTHONPATH = $prevPythonPath
if (-not $importOk) {
    throw "the embedded interpreter cannot import the worker stack - the package would start and immediately fail:`n$importCheck"
}
Write-Host "  self-contained: OK"

# ---------------------------------------------------------------------------
# 12b. Offline-group self-check
#
# This is the half of the product that needs no NAL account, and it is the half
# that silently went missing: dist/nal-worker-0.3.2 shipped a worker_agent with
# no p2p directory in it at all, because nothing here ever asserted otherwise.
#
# An import alone would not be enough either. The group path is the only thing
# in the package that uses `cryptography`, so a wheel that installed but cannot
# load its native bindings still passes a bare import of the module list above.
# So mint a real group, issue a real ticket and verify it, inside the packaged
# interpreter. No network is involved: this is pure local crypto, and it either
# works on the user's machine or the package should not ship.
#
# Paths here use forward slashes on purpose - Test-Path accepts them on Windows,
# and they survive being copied between shells without an escaping accident.
# ---------------------------------------------------------------------------
Write-Host "Verifying offline groups work in the package..."
foreach ($required in @("worker_agent/p2p/client.py", "worker_agent/p2p/node.py",
                        "worker_agent/p2p/firewall.py", "worker_agent/p2p/doctor.py",
                        "worker_agent/p2p/rendezvous.py", "worker_agent/p2p/discovery.py",
                        "worker_agent/p2p/blobcrypt.py", "worker_agent/revocation.py",
                        "worker_agent/secretfile.py", "worker_agent/bootguard.py",
                        "worker_agent/p2p/relay.py", "worker_agent/p2p/relay_client.py",
                        "worker_agent/group.py", "worker_agent/group_cli.py",
                        "worker_agent/transport_multi.py", "worker_gui/localgroup.py",
                        # The panel's origin guard, and the entry point the
                        # elevated child runs. A package missing either still
                        # starts: the first drops the defence that keeps a web
                        # page from driving the panel, the second makes the
                        # firewall button fail at the moment somebody needs it.
                        "worker_gui/localonly.py", "worker_agent/p2p/_elevate.py",
                        # Without this the worker advertises no model at
                        # all and never receives a job.
                        "engine-model-files.json")) {
    if (-not (Test-Path "$OutDir/$required")) {
        throw "$required missing from the package - a user with no NAL account would have nothing to run."
    }
}
$groupProbe = @"
from worker_agent.group import Group, Discovery, verify
from worker_agent.p2p.blobcrypt import blob_key, open_bytes, seal_bytes
from worker_agent.revocation import RevocationList
from worker_agent.p2p.client import GroupTransport
from worker_agent.p2p import doctor, firewall
from worker_agent.transport_multi import MultiTransport
import worker_gui.localgroup
g = Group.create('build probe', Discovery(profile='lan'))
t = verify(g.issue(), expected_gid=g.gid)
assert t.psk, 'ticket carries no transport key'
assert isinstance(GroupTransport(g.issue()), object)

# Everything below is crypto that has to work on the USER's machine, not on the
# build machine. A cryptography wheel that unpacked but cannot load its bindings
# survives a bare import and dies here, which is the whole reason this probe
# runs inside the packaged interpreter rather than in the build venv.
doomed = g.issue()
known = RevocationList(g.gid, [g.revoke(jti=verify(doomed).nonce, why='build probe')])
assert known.check(verify(doomed)), 'a revocation does not match the ticket it names'
assert known.check(t) is None, 'a revocation matched a ticket it does not name'

key = blob_key(t.psk, 'build-probe-token')
sealed = b"".join(seal_bytes(b'a rendered frame', key))
assert sealed != b'a rendered frame', 'the blob was not sealed at all'
assert open_bytes(sealed, key) == b'a rendered frame', 'a sealed blob does not reopen'

# A member behind NAT reaches its group through a relay, and `websockets` is a
# separate wheel from uvicorn's. Importing it inside the PACKAGED interpreter is
# the only place that catches an extra that resolved on the build machine and
# not here -- and the failure mode without this is a user whose group simply
# never connects, with no error naming a missing package.
from worker_agent.p2p.relay_client import slot_for, normalise
import worker_agent.p2p.relay  # noqa: F401 - pulls in websockets via uvicorn
import websockets  # noqa: F401
assert slot_for(t.psk, 'probe-node') != slot_for(t.psk, 'other-node'), 'slots collide'
assert normalise('relay.example:47903').startswith('https://'), 'relay URL not normalised'

print('group stack OK')
"@
$prevPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = $OutFull
# Through a FILE, not `-c`. PowerShell 5.1 hands a native executable one
# command-line string, and its quoting rules eat a doubled double-quote:
# `b"".join(...)` in this probe reached python as `b".join(...)` and died
# with `SyntaxError: unterminated string literal` on a line that is
# perfectly valid Python. $groupProbe holds the right text the whole time,
# which is what makes it so confusing to look at. A 35-line program is not
# something to push through argument quoting at all.
$probeFile = Join-Path ([System.IO.Path]::GetTempPath()) "nal-group-probe-$PID.py"
Set-Content -Path $probeFile -Value $groupProbe -Encoding UTF8
try {
    $groupCheck = & $VenvPython $probeFile 2>&1
    $groupOk = ($LASTEXITCODE -eq 0)
} finally {
    Remove-Item $probeFile -Force -ErrorAction SilentlyContinue
    $env:PYTHONPATH = $prevPythonPath
}
if (-not $groupOk) {
    throw "the packaged worker cannot create an offline group - the no-account path is broken:`n$groupCheck"
}
Write-Host "  offline groups: OK"

# ---------------------------------------------------------------------------
# 13. Report
# ---------------------------------------------------------------------------
$SizeMB = [math]::Round((Get-ChildItem -Recurse $OutDir | Measure-Object -Property Length -Sum).Sum / 1MB, 1)
Write-Host ""
Write-Host "=== Build Complete ===" -ForegroundColor Green
Write-Host "Size    : ${SizeMB} MB"
Write-Host "Output  : $OutDir\"

# ---------------------------------------------------------------------------
# 14. The distributable
# ---------------------------------------------------------------------------
#
# Delegated to scripts/package_release.py rather than done here, because the
# same three steps are needed by build-portable.sh and writing them twice in
# two languages means fixing them once. Compress-Archive is not an option
# regardless: PowerShell 5.1's implementation falls over well below this
# package's size.
#
# Run with the BUILD interpreter, not $VenvPython -- the packaged one lives
# inside the folder being archived.
if ($Zip) {
    $pkgArgs = @(
        (Join-Path $ScriptRoot "package_release.py"),
        "--source", $OutDir,
        "--compress-level", $CompressLevel
    )
    if ($DownloadUrl) { $pkgArgs += @("--url", $DownloadUrl) }
    & $PythonPath @pkgArgs
    if ($LASTEXITCODE -ne 0) { throw "packaging the release failed (exit $LASTEXITCODE)" }
} else {
    Write-Host "Archive : not built - re-run with -Zip to produce the distributable" -ForegroundColor Yellow
}
