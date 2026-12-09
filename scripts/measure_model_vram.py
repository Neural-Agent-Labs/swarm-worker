"""Measure what each t2i alias actually loads, and compare it to `vram_gb`.

Why this exists
---------------
`app/t2i/manager._SPECS` carries a `vram_gb` per alias, and that number decides
whether the alias is advertised at all: `t2i_runtime._fitting_model_aliases`
drops it when `vram_gb > detect_gpu().vram_mb / 1024`. Until 09.09.2026 those
numbers were the size of the TRANSFORMER file, written in decimal GB, compared
against a GiB card figure — three separate ways to be wrong about one comparison.

The engine loads more than the transformer. The qwen edit family carries an
8.79 GiB Qwen2.5-VL text encoder; the flux family a 4.56 GiB T5 and a 1.59 GiB
CLIP. `qwen-image-edit-2509-int4` claimed 16 GiB and the whole path measures
21.8 — and the one real OOM anyone produced on this fleet died inside that text
encoder, which is precisely the part the number left out.

So the rule this script checks is::

    vram_gb == ceil(sum of every file engine-model-files.json names for this
                    model_type, by HTTP HEAD, in GiB) + 2

The `+ 2` is an allowance for activations and is labelled as one: activations
are not a file, so nothing can HEAD them. Everything else is measured against
the same upstream URLs the engine itself downloads from — never estimated,
never read off a model card.

The snapshot is the source of the file list on purpose. It is enumerated out of
the booted engine by `scripts/refresh_engine_files.py`, which is the only place
the full list exists (`defaults/<model_type>.json` names the transformer and
sometimes a VAE, and never the text encoder).

This is a network tool, so it is NOT a test: the gate that enforces the numbers
is `tests/test_an_edit_model_fits_a_card_we_own.py`, which pins each literal.
Run this when a checkpoint changes, then move the literals.

Usage::

    python scripts/measure_model_vram.py            # measure and compare
    python scripts/measure_model_vram.py --json     # machine-readable
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SNAPSHOT_FILE = ROOT / "engine-model-files.json"

# Named here rather than inlined so the gate and this script can disagree out
# loud instead of drifting quietly.
ACTIVATION_ALLOWANCE_GIB = 2

_GIB = 1024 ** 3


def _content_length(url: str, timeout: float = 30.0) -> int | None:
    """Bytes at `url`, or None when the upstream will not say.

    HuggingFace answers HEAD with `x-linked-size` for LFS objects and
    `Content-Length` for everything else; a redirect to the CDN keeps both.
    None is "we could not ask", never zero — a file counted as empty would
    silently lower the figure this whole script exists to raise.
    """
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.headers.get("Content-Length") or response.headers.get(
                "x-linked-size"
            )
    except (urllib.error.URLError, OSError, ValueError):
        return None
    try:
        return int(raw) if raw else None
    except (TypeError, ValueError):
        return None


def measure(model_type: str, files: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    unmeasured: list[str] = []
    for entry in files:
        if entry.get("kind") == "dir":
            # A whole-folder entry is fetched by the engine's own
            # `snapshot_download`; there is no single URL to size.
            unmeasured.append(entry["path"])
            continue
        size = _content_length(entry["url"])
        if size is None:
            unmeasured.append(entry["path"])
            continue
        total += size
    gib = total / _GIB
    return {
        "model_type": model_type,
        "measured_gib": round(gib, 2),
        "vram_gb": math.ceil(gib) + ACTIVATION_ALLOWANCE_GIB,
        "unmeasured": unmeasured,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args()

    from app.t2i import manager as t2i_manager

    snapshot = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    models = snapshot.get("models") or {}

    rows: list[dict[str, Any]] = []
    disagreements = 0
    for spec in t2i_manager._SPECS:
        entry = models.get(spec.model_type)
        if not entry:
            rows.append({
                "alias": spec.alias,
                "model_type": spec.model_type,
                "error": "no snapshot entry",
            })
            disagreements += 1
            continue
        row = measure(spec.model_type, entry.get("files") or [])
        row["alias"] = spec.alias
        row["declared"] = spec.vram_gb
        row["agrees"] = row["declared"] == row["vram_gb"]
        if not row["agrees"]:
            disagreements += 1
        rows.append(row)

    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 1 if disagreements else 0

    print(f"{'alias':<26} {'measured':>9} {'rule':>6} {'declared':>9}  verdict")
    for row in rows:
        if "error" in row:
            print(f"{row['alias']:<26} {'':>9} {'':>6} {'':>9}  {row['error']}")
            continue
        verdict = "ok" if row["agrees"] else "DISAGREES"
        if row["unmeasured"]:
            verdict += f" ({len(row['unmeasured'])} file(s) not sized)"
        print(
            f"{row['alias']:<26} {row['measured_gib']:>7.2f}Gi "
            f"{row['vram_gb']:>6} {row['declared']:>9}  {verdict}"
        )
    print(
        f"\nrule: ceil(measured GiB) + {ACTIVATION_ALLOWANCE_GIB} GiB activation allowance"
    )
    return 1 if disagreements else 0


if __name__ == "__main__":
    raise SystemExit(main())
