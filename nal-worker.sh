#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Opens the control panel in the browser (launcher_gui.py). Pass --console for
# the old arrow-key terminal menu instead — useful over SSH or on a box with no
# browser.
ENTRY=launcher_gui.py
if [ "${1:-}" = "--console" ]; then
    ENTRY=launcher_ui.py
    shift
fi

# Try Wan2GP env first, then system python
if [ -x "Wan2GP/env/bin/python" ]; then
    exec Wan2GP/env/bin/python "$ENTRY" "$@"
elif [ -x "Wan2GP/env/python" ]; then
    exec Wan2GP/env/python "$ENTRY" "$@"
else
    exec python3 "$ENTRY" "$@"
fi
