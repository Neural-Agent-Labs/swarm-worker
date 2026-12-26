"""Record what the vendored engine actually is, in a file git can keep.

`Wan2GP/` is gitignored. What sits there is a full clone of
`deepbeepmeep/Wan2GP` with our own merge commits on top, and none of those
merges exist on any remote — the clone has never been pushed anywhere. So the
tree that every worker runs was reproducible from exactly one disk, and the
only record of which version it was, was prose in `docs/`.

What makes it reproducible is a pair, not a version string:

  * the **upstream commit** the vendored tree was merged from, which is
    `git merge-base HEAD origin/main` rather than `HEAD` — `HEAD` is our own
    merge commit and exists in no repository anyone else can fetch;
  * the **overlay**: every file the vendored tree has that upstream does not,
    or has differently. Right now that is one file,
    `defaults/model_groups.yaml`, 348 lines of ours, which lived only inside
    the ignored directory and would have gone with the checkout.

`--write` copies the overlay into `engine-overlay/` where git can see it and
writes `engine-pin.json`. `--check` verifies a vendored tree against that pin.
Neither needs torch, a GPU, or the engine booted — this is a git operation, so
it can run anywhere the clone exists, unlike `refresh_engine_files.py`.

Usage::

    python scripts/pin_engine.py            # verify (default, safe)
    python scripts/pin_engine.py --write    # re-pin after a re-vendor
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = Path(os.environ.get("NAL_WAN2GP_WAN2GP_PATH") or (ROOT / "Wan2GP")).resolve()
OVERLAY_DIR = ROOT / "engine-overlay"
PIN_FILE = ROOT / "engine-pin.json"

# The ref the vendored tree is merged from. Not `HEAD` — see the module
# docstring — and not a branch we could have created ourselves.
UPSTREAM_REF = "origin/main"


class PinError(RuntimeError):
    """Something that must stop the operation rather than be worked around."""


def _git(*args: str) -> str:
    """`git -C ENGINE_DIR ...`, or raise with what git actually said."""
    result = subprocess.run(
        ["git", "-C", str(ENGINE_DIR), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise PinError(f"git {' '.join(args)} failed: {(result.stderr or '').strip()}")
    return result.stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _engine_version() -> str:
    """`WanGP_version` as the engine itself declares it.

    Read out of the source rather than by importing: importing `wgp.py` needs
    torch, a GPU and about thirteen gigabytes, and this script deliberately
    needs none of those.
    """
    for line in (ENGINE_DIR / "wgp.py").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("WanGP_version"):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise PinError("wgp.py does not declare WanGP_version where it used to")


def read_tree() -> dict[str, Any]:
    """What the vendored clone currently is.

    Refuses on a dirty tracked tree. An uncommitted edit is not in the clone's
    history either, so pinning around it would record a tree that does not
    exist anywhere — which is the failure this whole file is about.
    """
    if not (ENGINE_DIR / ".git").exists():
        raise PinError(
            f"{ENGINE_DIR} is not a git clone, so there is nothing to pin against. "
            "A distributable install has no history; re-pin from the machine that "
            "does the re-vendoring."
        )

    dirty = _git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise PinError(
            "the vendored engine has uncommitted changes to tracked files, which "
            "exist in no history and cannot be pinned:\n  "
            + "\n  ".join(dirty.splitlines()[:20])
        )

    # An UNTRACKED file under `defaults/` is the exact failure this module was
    # written to prevent, and the dirty check above cannot see it:
    # `--untracked-files=no` is there so the install artefacts (`env/`,
    # `thirdparty/`, `SageAttention/`, `run.bat`) do not block a pin, and it
    # hides new model definitions with them.
    #
    # Found by falling into it, 2026-09-06: `defaults/ltx2_25_22B_distilled_w4a8.json`
    # was added to the vendored tree, `--check` said "engine pin OK", and
    # `--write` copied one overlay file and not two. The definition existed on
    # one disk, which is the sentence at the top of this file.
    #
    # Scoped to `defaults/` deliberately. A blanket untracked check would flag
    # every install artefact and be turned off within a week; `defaults/` is
    # where a file that must ship actually goes.
    #
    # A file identical to its copy in `engine-overlay/` is the exception: it is
    # in this repository, and `launcher.py install` is what put it there.
    installed: dict[str, str] = {}
    stray = []
    for line in _git("ls-files", "--others", "--exclude-standard", "defaults").splitlines():
        rel = line.strip()
        if not rel:
            continue
        digest = _sha256(ENGINE_DIR / rel)
        ours = OVERLAY_DIR / rel
        if ours.is_file() and _sha256(ours) == digest:
            installed[rel] = digest
        else:
            stray.append(rel)
    if stray:
        raise PinError(
            "the vendored engine has untracked files under defaults/, which the "
            "overlay is computed from committed history and so cannot carry:\n  "
            + "\n  ".join(stray[:20])
            + "\ncommit them inside the vendored clone, then re-run."
        )

    upstream = _git("merge-base", "HEAD", UPSTREAM_REF)
    overlay: dict[str, str] = dict(installed)
    for line in _git("diff", "--name-status", upstream, "HEAD").splitlines():
        status, _, rel = line.partition("\t")
        rel = rel.strip().replace("\\", "/")
        if not rel:
            continue
        if status.startswith("D"):
            # Upstream had it and we removed it. Recorded so a re-vendor knows
            # to remove it again; there is no file to copy into the overlay.
            overlay[rel] = "<deleted>"
            continue
        overlay[rel] = _sha256(ENGINE_DIR / rel)

    return {
        "repo": _git("config", "--get", "remote.origin.url"),
        "upstream_ref": UPSTREAM_REF,
        "upstream_commit": upstream,
        "version": _engine_version(),
        # Informational only. It exists on one disk, so nothing may depend on
        # being able to fetch it — that is precisely the point.
        "local_merge_commit": _git("rev-parse", "HEAD"),
        "overlay": dict(sorted(overlay.items())),
    }


def write_pin() -> int:
    tree = read_tree()

    if OVERLAY_DIR.exists():
        shutil.rmtree(OVERLAY_DIR)
    copied = 0
    for rel, digest in tree["overlay"].items():
        if digest == "<deleted>":
            continue
        target = OVERLAY_DIR / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ENGINE_DIR / rel, target)
        copied += 1

    PIN_FILE.write_text(json.dumps(tree, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"pinned {tree['version']} at {tree['upstream_commit'][:12]} ({tree['repo']})")
    print(f"  {copied} overlay file(s) -> {OVERLAY_DIR.relative_to(ROOT)}")
    print(f"  wrote {PIN_FILE.relative_to(ROOT)}")
    print("\nCommit both, or the pin is no better than the disk it came from.")
    return 0


def check_pin() -> int:
    """Compare the vendored tree, and the tracked overlay, against the pin."""
    if not PIN_FILE.is_file():
        print(f"{PIN_FILE.relative_to(ROOT)} is missing — run --write", file=sys.stderr)
        return 1
    pin = json.loads(PIN_FILE.read_text(encoding="utf-8"))
    problems: list[str] = []

    # The half that needs no engine, and so is the half CI can run.
    for rel, digest in (pin.get("overlay") or {}).items():
        if digest == "<deleted>":
            continue
        tracked = OVERLAY_DIR / rel
        if not tracked.is_file():
            problems.append(f"overlay file {rel} is in the pin but not in engine-overlay/")
        elif _sha256(tracked) != digest:
            problems.append(f"overlay file {rel} does not match the digest in the pin")

    if (ENGINE_DIR / ".git").exists():
        try:
            tree = read_tree()
        except PinError as exc:
            problems.append(str(exc))
        else:
            for field in ("upstream_commit", "version"):
                if tree[field] != pin.get(field):
                    problems.append(
                        f"{field}: the vendored engine says {tree[field]!r}, "
                        f"the pin says {pin.get(field)!r}"
                    )
            if tree["overlay"] != (pin.get("overlay") or {}):
                added = set(tree["overlay"]) - set(pin.get("overlay") or {})
                gone = set(pin.get("overlay") or {}) - set(tree["overlay"])
                changed = {
                    rel
                    for rel in set(tree["overlay"]) & set(pin.get("overlay") or {})
                    if tree["overlay"][rel] != pin["overlay"][rel]
                }
                for label, names in (("added", added), ("missing", gone), ("changed", changed)):
                    if names:
                        problems.append(f"overlay {label}: {sorted(names)}")
    else:
        print(f"note: {ENGINE_DIR} is not a clone — checked the tracked overlay only")

    if problems:
        print("engine pin does not match:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print(f"engine pin OK: {pin['version']} at {pin['upstream_commit'][:12]}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="re-pin from the vendored clone (use after a re-vendor)",
    )
    args = parser.parse_args()
    try:
        return write_pin() if args.write else check_pin()
    except PinError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
