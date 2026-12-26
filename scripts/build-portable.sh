#!/bin/bash
# Build a fully portable SWARM Worker package — no Python install needed on target machine.
#
# Embeds the standalone CPython 3.11 distribution itself (not a venv around it)
# Includes the full launcher TUI, worker agent, runtimes and model manager.
#
# Usage: ./scripts/build-portable.sh [VERSION]
# Example: ./scripts/build-portable.sh 0.2.0
#
# Prerequisites (only on the BUILD machine):
#   - uv (https://astral.sh/uv)  — `curl -LsSf https://astral.sh/uv/install.sh | sh`
#   - internet access (PyPI + download.pytorch.org)

set -euo pipefail

# Positional for compatibility with how this has always been called; the
# release flags are options because they are rarely used together.
#
#   build-portable.sh 0.4.0 --zip [--url https://...] [--compress-level 1]
VERSION="${1:-0.1.0}"
shift || true
DO_ZIP=0
DOWNLOAD_URL=""
COMPRESS_LEVEL=6
while [ $# -gt 0 ]; do
    case "$1" in
        --zip) DO_ZIP=1 ;;
        --url) DOWNLOAD_URL="$2"; shift ;;
        --compress-level) COMPRESS_LEVEL="$2"; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTDIR="dist/nal-worker-${VERSION}"
PYTHON_VERSION="3.11"

echo "=== Building SWARM Worker Portable v${VERSION} ==="

# ---------------------------------------------------------------------------
# 0. Refuse macOS before doing any work
# ---------------------------------------------------------------------------
# Step 6 installs torch from the cu128 index, which publishes no macOS wheels
# whatsoever -- so on a Mac this script fails somewhere inside a multi-minute
# resolve, with a pip error about finding no matching distribution, after it
# has already downloaded a standalone CPython and built half a package. And
# even if a wheel existed, the result could not take a job: the worker needs an
# NVIDIA GPU, and the README requires driver 525+.
#
# The README used to claim macOS 12+ under Requirements. Say no here, in one
# line, rather than letting the build discover it the expensive way.
if [ "$(uname -s)" = "Darwin" ]; then
    echo "ERROR: macOS is not supported."
    echo "       This worker runs on NVIDIA GPUs (CUDA 12.8 build of PyTorch,"
    echo "       driver 525+), and no Mac has one. There is no macOS package to"
    echo "       build. Use a Windows or Linux machine with an NVIDIA card."
    exit 1
fi

# ---------------------------------------------------------------------------
# 1. Verify uv is available
# ---------------------------------------------------------------------------
if ! command -v uv &>/dev/null; then
    echo "ERROR: uv is not installed."
    echo "       Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

# Preflight the engine requirements here, not at step 6b — failing after the
# ~3 GB torch download would waste the whole build.
ENGINE_REQS="Wan2GP/requirements.txt"
if [ ! -f "$ENGINE_REQS" ]; then
    echo "ERROR: ${ENGINE_REQS} not found — cannot install engine dependencies."
    echo "       The engine tree looks incomplete. Refusing to ship a package"
    echo "       that reports itself installed but cannot load wgp.py."
    exit 1
fi

# ---------------------------------------------------------------------------
# 2. Create output directory
# ---------------------------------------------------------------------------
rm -rf "$OUTDIR"
mkdir -p "$OUTDIR"

# ---------------------------------------------------------------------------
# 3. Ensure standalone Python 3.11 is available via uv
# ---------------------------------------------------------------------------
echo "Installing Python ${PYTHON_VERSION} via uv (skipped if already cached)..."
uv python install "$PYTHON_VERSION"
PYTHON_PATH="$(uv python find "$PYTHON_VERSION")"
echo "  Python binary: $PYTHON_PATH"

# ---------------------------------------------------------------------------
# 4. Embed the standalone interpreter itself — NOT a venv around it
#
# `uv venv` writes a pyvenv.cfg whose `home` is an absolute path on the BUILD
# machine (~/.local/share/uv/python/cpython-3.11-...). The venv's python is a
# thin launcher that resolves through it, so the package runs here and dies on
# the first target machine — on Windows with
#   "error: uv trampoline failed to spawn Python child process"
# — while the README promises no Python installation is required.
#
# python-build-standalone (what `uv python install` fetches) is relocatable by
# design and ships pip. Copy the whole distribution and install straight into
# it: everything resolves relative to the interpreter, wherever the folder is
# unpacked. No venv, and deliberately no pyvenv.cfg in the package.
# ---------------------------------------------------------------------------
PYTHON_DIST="$(dirname "$(dirname "$PYTHON_PATH")")"   # <dist>/bin/python3 -> <dist>
echo "Embedding standalone Python from ${PYTHON_DIST} ..."
mkdir -p "$OUTDIR/python"
# -a preserves the symlinks inside the distribution (bin/python -> python3.11);
# dereferencing them would triple the size and break the layout.
cp -a "$PYTHON_DIST/." "$OUTDIR/python/"

if [ -x "$OUTDIR/python/python.exe" ]; then
    VENV_PYTHON="$OUTDIR/python/python.exe"          # Windows layout
else
    VENV_PYTHON="$OUTDIR/python/bin/python3"         # POSIX layout
fi
if [ ! -x "$VENV_PYTHON" ]; then
    echo "ERROR: embedded interpreter missing at $VENV_PYTHON" >&2
    exit 1
fi
if [ -f "$OUTDIR/python/pyvenv.cfg" ]; then
    echo "ERROR: pyvenv.cfg in the embedded Python — that package is not portable." >&2
    exit 1
fi

# The distribution ships a PEP 668 marker ("managed by uv and should not be
# modified") and both uv and pip honour it by refusing to install. That is the
# right default for the interpreter uv manages in its own directory — but this
# is our private copy inside an application bundle uv will never see again, and
# installing into it is the entire point. Dropped on the copy only.
find "$OUTDIR/python" -name EXTERNALLY-MANAGED -delete 2>/dev/null || true
# --system: the target is a real interpreter, not a virtualenv, and uv refuses
# to install into one without it.
VENV_PIP_CMD="uv pip install --python $VENV_PYTHON --system"

# ---------------------------------------------------------------------------
# 5. Install core application + worker agent dependencies
# ---------------------------------------------------------------------------
echo "Installing application dependencies..."
$VENV_PIP_CMD \
    fastapi \
    "uvicorn[standard]" \
    httpx \
    pydantic \
    pydantic-settings \
    pillow \
    redis \
    PyJWT \
    cryptography \
    aiofiles \
    mutagen \
    "python-socketio"

# ---------------------------------------------------------------------------
# 6. Install PyTorch with CUDA 12.8 (cu128 wheel index)
# ---------------------------------------------------------------------------
echo "Installing PyTorch with CUDA support (cu128)..."
echo "  NOTE: This downloads ~2-3 GB. It will be cached by uv for future builds."
$VENV_PIP_CMD \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128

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
echo "Installing Wan2GP engine dependencies from ${ENGINE_REQS}..."
$VENV_PIP_CMD -r "$ENGINE_REQS"

# ---------------------------------------------------------------------------
# 7. Copy application source code (full worker stack)
# ---------------------------------------------------------------------------
echo "Copying application code..."
cp -r app/           "$OUTDIR/app/"
cp -r worker_agent/  "$OUTDIR/worker_agent/"
cp -r runtimes/      "$OUTDIR/runtimes/"

# Wan2GP engine — code only. Model weights (ckpts/, ~50 GB on a warm dev box)
# are downloaded at runtime by model_manager.py, and env/ is a build-host venv
# that must not be shipped. A plain `cp -r Wan2GP/` copies both.
# Keep this list in sync with $WanExcludeDirs in scripts/build-portable.ps1
# and the Wan2GP/* entries in .dockerignore.
ENGINE_EXCLUDES=(ckpts env venv .venv .hf_cache outputs output finetunes
                 .git __pycache__ .pytest_cache .ruff_cache)
TAR_EXCLUDES=()
for d in "${ENGINE_EXCLUDES[@]}"; do
    TAR_EXCLUDES+=(--exclude="$d")
done
echo "Copying Wan2GP engine (code only, excluding ${#ENGINE_EXCLUDES[@]} weight/cache dirs)..."
# tar stores symlinks as symlinks rather than following them, which is what we
# want: the engine tree carries links into the weights directories (e.g.
# thirdparty/InstantDrag/demo/checkpoints), and on a moved checkout they dangle.
# The Windows build needs robocopy /XJ to get the same behaviour — without it a
# dangling junction failed every build. Do not add -h/--dereference here.
tar -cf - "${TAR_EXCLUDES[@]}" Wan2GP | tar -xf - -C "$OUTDIR"
echo "  Wan2GP engine copied: $(du -sh "$OUTDIR/Wan2GP" 2>/dev/null | cut -f1)"
# worker_gui is what the launch scripts actually open; without it the package
# would ship a front door pointing at a file that is not there.
cp -r worker_gui/    "$OUTDIR/worker_gui/"
cp    launcher_gui.py  "$OUTDIR/launcher_gui.py"
cp    launcher_ui.py   "$OUTDIR/launcher_ui.py"
cp    launcher.py      "$OUTDIR/launcher.py"
cp    model_manager.py "$OUTDIR/model_manager.py"
# The engine's own answer to "what files does this model load", read at runtime
# as model_manager.SNAPSHOT_FILE. Leaving it out is not a degraded package, it
# is an inert one: every model_type becomes unenumerable, check_model_status
# answers "unknown" for all of them, the runtime drops every alias, and the
# worker advertises nothing and is never given a job -- however many weights
# the user downloaded. It was not added here when the snapshot became
# load-bearing, which is the same omission that once shipped a worker_agent
# with no p2p/ directory in it.
cp    engine-model-files.json "$OUTDIR/engine-model-files.json"
# Which engine this package was built with: launcher.py reads it for `status`.
cp    engine-pin.json "$OUTDIR/engine-pin.json"
[ -f ".env.example" ] && cp .env.example "$OUTDIR/.env.example"

# autostart.py is listed with the front door on purpose: it is imported lazily
# inside the /api/autostart handlers, so leaving it out of the package does not
# break the build or the panel's first paint -- it fails the first time somebody
# clicks "start with my computer", as a 500 in a card that had looked fine.
for required in \
  worker_gui/server.py worker_gui/static/index.html worker_gui/autostart.py launcher_gui.py   engine-model-files.json; do
  if [ ! -f "$OUTDIR/$required" ]; then
    echo "ERROR: $required missing from the package - the launcher would open nothing." >&2
    exit 1
  fi
done

# An empty or truncated snapshot passes the existence check above and still
# leaves every alias unadvertisable, so ask the packaged interpreter the same
# question the worker will ask on first run.
"$VENV_PYTHON" - "$OUTDIR" <<'PROBE' || { echo "ERROR: the packaged engine-model-files.json cannot be read - the worker would advertise nothing." >&2; exit 1; }
import json, pathlib, sys
snap = json.loads((pathlib.Path(sys.argv[1]) / "engine-model-files.json").read_text(encoding="utf-8"))
models = snap.get("models") or {}
assert models, "no models in engine-model-files.json"
missing = [k for k, v in models.items() if not v.get("files")]
assert not missing, f"model types with no files: {missing}"
print(f"  snapshot OK: {len(models)} model types, "
      f"{sum(len(m['files']) for m in models.values())} files")
PROBE

# ---------------------------------------------------------------------------
# 8. Create pre-installed version marker (.worker/version.json)
# ---------------------------------------------------------------------------
echo "Creating version marker..."
mkdir -p "$OUTDIR/.worker"
cat > "$OUTDIR/.worker/version.json" << EOF
{
  "version": "${VERSION}",
  "engine_commit": "portable",
  "installed_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "updated_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "portable": true
}
EOF

# ---------------------------------------------------------------------------
# 9. Create Windows launch script
# ---------------------------------------------------------------------------
cat > "$OUTDIR/Launch_SWARM_Worker.bat" << BAT
@echo off
title SWARM Worker
echo ==========================================
echo   SWARM Worker v${VERSION}
echo   Distributed GPU Inference Network
echo ==========================================
echo.
echo Opening the control panel in your browser...
echo Keep this window open while the worker runs.
echo.
set PYTHONPATH=%~dp0
set NAL_WAN2GP_PORT=8050
if /I "%~1"=="--console" (
    "%~dp0python\Scripts\python.exe" "%~dp0launcher_ui.py"
) else (
    "%~dp0python\Scripts\python.exe" "%~dp0launcher_gui.py"
)
if errorlevel 1 ( echo. & echo Worker failed. Check error above. & pause )
BAT

# Keep a service-only fallback
cat > "$OUTDIR/Launch_Service_Only.bat" << BAT
@echo off
title SWARM Worker - Service Only
set PYTHONPATH=%~dp0
set NAL_WAN2GP_PORT=8050
"%~dp0python\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port %NAL_WAN2GP_PORT%
if errorlevel 1 ( echo Worker failed. & pause )
BAT

# ---------------------------------------------------------------------------
# 10. Create Linux launch script
# ---------------------------------------------------------------------------
# This script is the *foreground* way in, and on a Linux box that is the whole
# problem: the panel is the parent of the engine and the agent, so the SSH
# session dropping takes the worker with it. The fix is not in this script --
# `worker_gui/autostart.py` installs a systemd **user** unit that runs
# `launcher_gui.py` directly, no shell and no root, and it exports the same two
# variables this script does because a user unit inherits nothing from a login
# shell. What this script owes the user is a pointer to it.
cat > "$OUTDIR/launch-swarm-worker.sh" << 'SH'
#!/bin/bash
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$DIR"
export NAL_WAN2GP_PORT=8050

echo "=========================================="
echo "  SWARM Worker"
echo "  Distributed GPU Inference Network"
echo "=========================================="

if [ "${1:-}" = "--console" ]; then
  exec "$DIR/python/bin/python3" "$DIR/launcher_ui.py"
fi
echo "Opening the control panel in your browser..."
echo "Keep this terminal open while the worker runs, or turn on"
echo "'Start with this computer' in the panel to install a user service."
"$DIR/python/bin/python3" "$DIR/launcher_gui.py"
SH
chmod +x "$OUTDIR/launch-swarm-worker.sh"

# ---------------------------------------------------------------------------
# 11. Create README for end users
# ---------------------------------------------------------------------------
cat > "$OUTDIR/README.txt" << README
SWARM Worker v${VERSION}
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
  1. Run the launcher (above) - the control panel opens by itself
  2. Click "Sign in" and use your NAL account
  3. Click "Download required"  (one time; the panel shows the size)
  4. Click "Start working" to join the shared SWARM network. It is at an
     early stage and there may be little work on it.

The panel always shows one next step, so just follow the button.

NO BROWSER? (servers, SSH)
--------------------------
  Windows : Launch_SWARM_Worker.bat --console
  Linux   : ./launch-swarm-worker.sh --console

KEEP IT RUNNING
---------------
  The worker only works while the panel runs, so closing the window or
  dropping the SSH session takes your GPU off the network. Turn on
  "Start with my computer" in the panel:

  Windows : registers a scheduled task, started when you sign in
  Linux   : installs a systemd user service in your own home directory
            (~/.config/systemd/user/nal-worker.service). No root needed.

  On Linux that service starts when you LOG IN, not when the machine
  boots. For a headless box that should come back on its own after a
  reboot, run once (this one does need sudo):

      loginctl enable-linger \$USER

  The panel shows which of the two you have.

REQUIREMENTS
------------
  - NVIDIA GPU: 16 GB of VRAM for video, 13 GB for images. Text models run
    through Ollama and need what the model you choose needs.
  - NVIDIA GPU driver 525+ (no CUDA toolkit needed)
  - Disk space for the models you choose (11 to 40 GB each) and 20 GB kept
    free: below that the worker stops asking for jobs.

SUPPORT
-------
  https://github.com/Neural-Agent-Labs/swarm-worker
  Telegram: https://t.me/naldigital
README

# ---------------------------------------------------------------------------
# 12. Report
# ---------------------------------------------------------------------------
echo ""
echo "=== Build Complete ==="
du -sh "$OUTDIR" 2>/dev/null || true
echo "Output  : $OUTDIR/"

# ---------------------------------------------------------------------------
# 13. The distributable
# ---------------------------------------------------------------------------
#
# Same three steps as the PowerShell build, and the same implementation --
# scripts/package_release.py -- so that a fix to the archive layout or the page
# cannot land on one platform only. Run with the BUILD interpreter: the
# packaged one lives inside the folder being archived.
if [ "$DO_ZIP" = "1" ]; then
    pkg_args=( "$SCRIPT_DIR/package_release.py" --source "$OUTDIR" --compress-level "$COMPRESS_LEVEL" )
    if [ -n "$DOWNLOAD_URL" ]; then
        pkg_args+=( --url "$DOWNLOAD_URL" )
    fi
    "$PYTHON_PATH" "${pkg_args[@]}"
else
    echo "Archive : not built - re-run with --zip to produce the distributable"
fi
