"""Mirror this repository's tracked files to the public GitHub repo.

    python scripts/export_public.py --dest ../nal-net-worker-public [--push]

The public repo (Neural-Agent-Ledger/nal-net-worker) carries a snapshot of
HEAD, not this history: internal plans, the R2 sync tool and agent notes stay
here. What is left out is the EXCLUDED list below and nothing else -- a file
added to the repo is public by default, so read the list before adding one.

Each export is one commit in the public repo named after the source SHA, so
"which internal commit is this?" always has an answer.
"""
from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Paths (prefixes) that never leave this repository.
EXCLUDED = (
    "CLAUDE.md",          # notes for coding agents, internal paths
    "TODO.txt",           # owner's business notes
    "docs/specs/",        # internal product plans
    "sync_to_r2.py",      # ops tool for our own bucket
    ".gitlab-ci.yml",     # internal CI
)


def excluded(path: str) -> bool:
    return any(path == e or (e.endswith("/") and path.startswith(e)) for e in EXCLUDED)


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def export(dest: Path) -> list[str]:
    """Replace everything in `dest` (but .git) with HEAD minus EXCLUDED."""
    if not (dest / ".git").exists():
        sys.exit(f"{dest} is not a git clone of the public repo")
    for child in dest.iterdir():
        if child.name == ".git":
            continue
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, check=True, capture_output=True).stdout
    written: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if member.isdir() or excluded(member.name):
                continue
            target = dest / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tar.extractfile(member).read())
            written.append(member.name)
    return written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()
    if git("status", "--porcelain", "--untracked-files=no", cwd=ROOT):
        sys.exit("commit first: the export is HEAD, and uncommitted changes would silently not be in it")
    sha = git("rev-parse", "--short", "HEAD", cwd=ROOT)
    files = export(args.dest)
    git("add", "-A", cwd=args.dest)
    if not git("status", "--porcelain", cwd=args.dest):
        print(f"nothing changed since the last export (HEAD {sha})")
        return 0
    git("commit", "-q", "-m", f"Sync from internal {sha}", cwd=args.dest)
    print(f"exported {len(files)} files from {sha}")
    if args.push:
        git("push", "-q", "origin", "HEAD:main", cwd=args.dest)
        print("pushed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
