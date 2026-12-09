#!/usr/bin/env python3
"""Mirror the engine's model weights from HuggingFace to Cloudflare R2.

Run this on a SERVER with good bandwidth. It never writes a weight file to
local disk: each file is streamed HuggingFace -> R2 through a hashing wrapper,
so a box with a 40 GB disk can mirror the whole 232 GiB catalogue.

    export R2_ACCESS_KEY_ID=...  R2_SECRET_ACCESS_KEY=...
    python scripts/mirror_models_to_r2.py plan          # what it would do
    python scripts/mirror_models_to_r2.py mirror        # do it
    python scripts/mirror_models_to_r2.py mirror --groups z_image,__shared__

Why this replaces `sync_to_r2.py`: that script carried its own hand-written
list of ten models, and only two of its eleven HuggingFace repos overlapped the
ones the engine actually loads. It would have faithfully mirrored the wrong
weights. The single source of truth is `engine-model-files.json`, which is
generated from the engine's own definitions, so this reads that instead.

The second job here is integrity. Every file entry in that manifest carries
`"sha256": ""` today, and `model_manager` says so plainly: there is no hash to
check against, and inventing one would imply an assurance we do not have. The
hash cannot be taken on faith from HuggingFace either -- an unverified digest
served beside the file it describes proves nothing. But a byte we have pushed
through our own process to our own bucket is a byte we can vouch for, so
mirroring is the one moment where a real digest becomes available for free, so
every run writes `model-checksums.json` beside the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "engine-model-files.json"

R2_ENDPOINT = os.environ.get(
    "R2_ENDPOINT",
    "https://342a4c4775e25b622f5aa46b6d4e0033.r2.cloudflarestorage.com",
)
R2_BUCKET = os.environ.get("R2_BUCKET", "nalworker")
R2_PUBLIC_URL = os.environ.get("R2_PUBLIC_URL", "https://models.nal.digital").rstrip("/")

# Superseded by Z-Image Turbo for text-to-image, and nothing in the NAL fleet
# submits either alias -- every reference is inside this repo's own tests.
# Not mirroring them is what removes them from the offering, because
# `wan2gp_runtime.capabilities()` advertises an alias only when its weights are
# on disk. Pass --groups to override.
SUPERSEDED = ("flux_schnell", "hidream_o1")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


class HashingReader:
    """A read-only file object that hashes and counts everything read through it.

    boto3's `upload_fileobj` reads sequentially when `use_threads=False`, which
    is what lets an HTTP response stand in for a file here. The digest is
    therefore of exactly the bytes R2 received, not of a local copy that might
    have been written differently -- which is the only version of the hash
    worth recording.
    """

    def __init__(self, stream, on_progress=None):
        self._stream = stream
        self._digest = hashlib.sha256()
        self.read_bytes = 0
        self._on_progress = on_progress

    def read(self, size: int = -1) -> bytes:
        chunk = self._stream.read(size)
        if chunk:
            self._digest.update(chunk)
            self.read_bytes += len(chunk)
            if self._on_progress:
                self._on_progress(self.read_bytes)
        return chunk

    @property
    def sha256(self) -> str:
        return self._digest.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def wanted_files(man: dict, groups: list[str] | None) -> dict[str, dict]:
    """path -> entry, for the selected groups. Primary `path` only.

    `any_of` names the same weights under a different quantisation; the engine
    loads one or the other, so mirroring both would double the bill to no end.
    """
    models = man["models"]
    if groups:
        unknown = [g for g in groups if g not in models]
        if unknown:
            sys.exit(f"unknown group(s): {', '.join(unknown)}")
        chosen = groups
    else:
        chosen = [g for g in models if g not in SUPERSEDED]

    out: dict[str, dict] = {}
    for g in chosen:
        for f in models[g].get("files", []):
            if f.get("kind", "file") != "file":
                continue
            p = f.get("path")
            if p and f.get("url"):
                out.setdefault(p, f)
    return out


def s3_client():
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        sys.exit("pip install boto3")
    key, secret = os.environ.get("R2_ACCESS_KEY_ID"), os.environ.get("R2_SECRET_ACCESS_KEY")
    if not key or not secret:
        sys.exit("set R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY")
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=key,
        aws_secret_access_key=secret,
        config=Config(signature_version="s3v4", retries={"max_attempts": 5, "mode": "standard"}),
    )


def _transfer_config():
    """Multipart tuning, or None where boto3 is not installed.

    Sequential on purpose: an HTTP response is not seekable, so a threaded
    multipart upload would try to re-read parts it cannot rewind to. Returning
    None rather than raising keeps the selection and hashing logic testable on
    a machine that has no reason to carry boto3 -- the worker package must not
    depend on it, and neither does CI. A real run cannot get this far without
    it, because `s3_client()` exits first.
    """
    try:
        from boto3.s3.transfer import TransferConfig
    except ImportError:
        return None
    return TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        use_threads=False,
    )


def r2_head(s3, key: str) -> dict | None:
    try:
        return s3.head_object(Bucket=R2_BUCKET, Key=key)
    except Exception:  # noqa: BLE001 - absence is the normal answer
        return None


def hf_size(url: str) -> int:
    """Content-Length for a HuggingFace URL, following its CDN redirect."""
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers.get("Content-Length") or 0)
    except Exception:  # noqa: BLE001
        return 0


def mirror_one(s3, path: str, url: str, force: bool) -> dict:
    """Stream one file HF -> R2. Returns a record for the checksum file."""
    key = path  # the R2 layout mirrors the engine's ckpts/ layout exactly
    existing = None if force else r2_head(s3, key)
    if existing is not None:
        meta = existing.get("Metadata") or {}
        return {
            "path": path,
            "size": int(existing.get("ContentLength") or 0),
            "sha256": meta.get("sha256", ""),
            "skipped": True,
        }

    total = hf_size(url)
    last = [0.0]
    start = time.monotonic()

    def progress(done: int) -> None:
        now = time.monotonic()
        if now - last[0] < 0.5:
            return
        last[0] = now
        rate = done / max(now - start, 1e-6)
        pct = f"{done / total * 100:5.1f}%" if total else "  ?  "
        sys.stdout.write(f"\r    {pct}  {human(done)}  {human(rate)}/s  {path[-52:]}   ")
        sys.stdout.flush()

    req = urllib.request.Request(url, headers={"User-Agent": "nal-model-mirror"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        reader = HashingReader(resp, progress)
        s3.upload_fileobj(
            reader,
            R2_BUCKET,
            key,
            ExtraArgs={"ContentType": "application/octet-stream"},
            Config=_transfer_config(),
        )
    sys.stdout.write("\r" + " " * 100 + "\r")

    if total and reader.read_bytes != total:
        raise RuntimeError(
            f"{path}: got {reader.read_bytes} of {total} bytes -- refusing to record a digest"
        )

    # Stamp the digest on the object so a later run can report it without
    # re-downloading 30 GB to find out what it already stored.
    s3.copy_object(
        Bucket=R2_BUCKET,
        Key=key,
        CopySource={"Bucket": R2_BUCKET, "Key": key},
        Metadata={"sha256": reader.sha256},
        MetadataDirective="REPLACE",
        ContentType="application/octet-stream",
    )
    return {"path": path, "size": reader.read_bytes, "sha256": reader.sha256, "skipped": False}


def cmd_plan(args) -> int:
    man = load_manifest()
    files = wanted_files(man, args.groups)
    print(f"manifest {man['engine_version']}: {len(files)} files selected")
    if not args.groups:
        print(f"excluded as superseded: {', '.join(SUPERSEDED)}  (--groups to override)")
    if args.sizes:
        total = 0
        for i, (_p, f) in enumerate(sorted(files.items()), 1):
            n = hf_size(f["url"])
            total += n
            sys.stdout.write(f"\r  sizing {i}/{len(files)} … {human(total)}   ")
            sys.stdout.flush()
        print(f"\r  total to mirror: {human(total)}{' ' * 30}")
        print(f"  R2 storage at $0.015/GB-month: ${total / 1e9 * 0.015:.2f}/month")
    else:
        print("  (pass --sizes to HEAD every file for the exact total)")
    return 0


def cmd_mirror(args) -> int:
    man = load_manifest()
    files = wanted_files(man, args.groups)
    s3 = s3_client()
    print(f"mirroring {len(files)} files -> {R2_BUCKET} ({R2_PUBLIC_URL})\n")

    records: dict[str, dict] = {}
    done = skipped = failed = 0
    for i, (path, f) in enumerate(sorted(files.items()), 1):
        print(f"[{i}/{len(files)}] {path}")
        try:
            rec = mirror_one(s3, path, f["url"], args.force)
        except Exception as exc:  # noqa: BLE001 - one bad file must not lose the run
            print(f"    FAILED: {exc}")
            failed += 1
            continue
        records[path] = rec
        if rec["skipped"]:
            skipped += 1
            print(f"    already in R2 ({human(rec['size'])})")
        else:
            done += 1
            print(f"    {human(rec['size'])}  sha256={rec['sha256'][:16]}…")

    print(f"\nuploaded {done}, already present {skipped}, failed {failed}")
    out = ROOT / "model-checksums.json"
    merged = {}
    if out.exists():
        try:
            merged = json.loads(out.read_text(encoding="utf-8")).get("files", {})
        except ValueError:
            merged = {}
    for p, r in records.items():
        if r["sha256"]:
            merged[p] = {"sha256": r["sha256"], "size": r["size"]}
    out.write_text(
        json.dumps(
            {
                "_comment": "Digests of the bytes we pushed to R2 ourselves. Written by "
                "scripts/mirror_models_to_r2.py; consumed by model_manager.download_file.",
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "engine_version": man["engine_version"],
                "files": dict(sorted(merged.items())),
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"checksums for {len(merged)} files -> {out.relative_to(ROOT)}")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--groups", type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
                       help="comma-separated manifest groups (default: all but superseded)")

    p = sub.add_parser("plan", help="what would be mirrored")
    common(p)
    p.add_argument("--sizes", action="store_true", help="HEAD every file for an exact total")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("mirror", help="stream HuggingFace -> R2")
    common(p)
    p.add_argument("--force", action="store_true", help="re-upload files already in R2")
    p.set_defaults(func=cmd_mirror)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
