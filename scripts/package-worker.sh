#!/bin/bash
# Package NAL Wan2GP Worker for distribution.
#
# This script now delegates to build-portable.sh, which creates a FULLY
# self-contained package — embedded Python + venv, no prerequisites on the
# target machine beyond an NVIDIA GPU driver.
#
# Usage: ./scripts/package-worker.sh [VERSION] [--zip] [--url URL]
# Example: ./scripts/package-worker.sh 0.2.0
#          ./scripts/package-worker.sh 0.4.0 --zip
#
# Without --zip you get the built folder only. --zip additionally writes
# the archive, its .sha256 and the download page; --url puts a real link on
# that page once the hosting channel is decided.
#
# Prerequisites (build machine only):
#   uv — https://astral.sh/uv

set -euo pipefail

VERSION="${1:-0.1.0}"
shift || true
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# "$@" forwarded rather than enumerated, so a flag added to build-portable.sh
# does not have to be added here as well to be reachable.
exec "$SCRIPT_DIR/build-portable.sh" "$VERSION" "$@"
