#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Opens the control panel in the browser (launcher_gui.py). Pass --console for
# the arrow-key terminal menu instead: useful over SSH or on a box with no
# browser.
ENTRY=launcher_gui.py
if [ "${1:-}" = "--console" ]; then
    ENTRY=launcher_ui.py
    shift
fi

# The engine's own environment first (env_venv, env_uv and env_conda are the
# names its setup.py gives them), then the system python.
for name in env env_venv env_uv env_conda; do
    for py in "Wan2GP/$name/bin/python" "Wan2GP/$name/python"; do
        if [ -x "$py" ]; then exec "$py" "$ENTRY" "$@"; fi
    done
done
exec python3 "$ENTRY" "$@"
