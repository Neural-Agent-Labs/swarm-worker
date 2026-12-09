"""Build and sign an agent update bundle.

    python scripts/publish-agent-update.py --version 0.3.4
    python scripts/publish-agent-update.py --version 0.3.4 --keygen   # first time

Produces `dist/agent-update/` containing the payload tarball and a signed
`manifest.json`, and prints the two commands that put them on R2. It does NOT
upload: publishing here is what every installed worker downloads and the
launcher then runs, so it stays a deliberate act rather than a side effect of
running a script.

What goes in the bundle
-----------------------
`worker_agent/` AND `worker_gui/`. The panel is the product's front door and
until 25.08.2026 no update could carry it, so a fix to the UI could only be
delivered by making people download the whole 7 GB package again.

NOT the embedded interpreter, torch, or the engine. Those change rarely and
weigh gigabytes; replacing them is a package swap, not an update.

The key
-------
Ed25519. The private half never leaves the machine that signs; the public half
goes into the build as `AGENT_RELEASE_KEY` and is what makes a manifest
trustworthy. Without it the channel authenticates nothing: `sha256` is a digest
of a payload named by that same manifest, so whoever can serve the manifest can
serve any code they like.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "agent-update"
PAYLOAD_DIRS = ("worker_agent", "worker_gui")

# Default key location, outside the checkout on purpose: a signing key in a
# repo is a signing key in everyone's clone.
DEFAULT_KEY = Path.home() / ".nal" / "agent-release-key.pem"

# The bucket that already serves models.nal.digital in production. Reusing it
# means the update channel needs no new hostname and no new credentials.
BUCKET_HOST = "models.nal.digital"
PREFIX = "agent"


def _skip(path: Path) -> bool:
    parts = set(path.parts)
    return bool(parts & {"__pycache__", ".pytest_cache", ".ruff_cache"}) or path.suffix in (
        ".pyc",
        ".pyo",
    )


def build_payload(dest: Path) -> bytes:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tar:
        for name in PAYLOAD_DIRS:
            src = ROOT / name
            if not src.is_dir():
                raise SystemExit(f"{name}/ is missing - refusing to build a partial bundle")
            for f in sorted(src.rglob("*")):
                if f.is_file() and not _skip(f.relative_to(ROOT)):
                    tar.add(f, arcname=str(f.relative_to(ROOT)).replace("\\", "/"))
    return dest.read_bytes()


def load_or_make_key(path: Path, *, keygen: bool):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
    )
    from cryptography.hazmat.primitives.serialization import (
        Encoding,
        NoEncryption,
        PrivateFormat,
        PublicFormat,
        load_pem_private_key,
    )

    if path.exists():
        if keygen:
            raise SystemExit(f"{path} already exists - refusing to overwrite a signing key")
        sk = load_pem_private_key(path.read_bytes(), password=None)
    else:
        if not keygen:
            raise SystemExit(f"no signing key at {path}\n  create one with --keygen")
        sk = Ed25519PrivateKey.generate()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            sk.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
        )
        try:
            path.chmod(0o600)  # a near no-op on Windows; still correct elsewhere
        except OSError:
            pass
        print(f"  new signing key written to {path}")

    pub = sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return sk, base64.urlsafe_b64encode(pub).decode().rstrip("=")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True, help="version this bundle advertises")
    ap.add_argument("--key", type=Path, default=DEFAULT_KEY)
    ap.add_argument("--keygen", action="store_true", help="create the signing key")
    ap.add_argument("--base-url", default=f"https://{BUCKET_HOST}/{PREFIX}")
    args = ap.parse_args()

    # Same rule the updater applies, checked here so a typo is caught before a
    # bundle is built rather than by every worker that fetches it.
    from worker_agent.self_update import _parse_version

    if _parse_version(args.version) is None:
        raise SystemExit(f"--version {args.version!r} is not a dotted number")

    OUT.mkdir(parents=True, exist_ok=True)
    tarball = OUT / f"worker-agent-{args.version}.tar.gz"
    print(f"Building {tarball.name} from {', '.join(PAYLOAD_DIRS)} ...")
    data = build_payload(tarball)
    digest = hashlib.sha256(data).hexdigest()
    print(f"  {len(data) / 1024:.0f} KB, sha256 {digest[:16]}...")

    sk, pub_b64 = load_or_make_key(args.key, keygen=args.keygen)

    manifest = {
        "version": args.version,
        "url": f"{args.base_url.rstrip('/')}/{tarball.name}",
        "sha256": digest,
    }
    from worker_agent.self_update import _signed_bytes

    sig = sk.sign(_signed_bytes(manifest))
    manifest["signature"] = base64.urlsafe_b64encode(sig).decode().rstrip("=")

    mpath = OUT / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n  manifest: {mpath}")
    print(f"  release public key (AGENT_RELEASE_KEY): {pub_b64}")
    print("\n  Nothing has been uploaded. To publish:\n")
    print(f'    aws s3 cp "{tarball}" s3://<bucket>/{PREFIX}/{tarball.name} \\')
    print("        --endpoint-url https://<account>.r2.cloudflarestorage.com")
    print(f'    aws s3 cp "{mpath}" s3://<bucket>/{PREFIX}/manifest.json \\')
    print("        --endpoint-url https://<account>.r2.cloudflarestorage.com")
    print("\n  Then point workers at it:")
    print(f"    NAL_NET_AGENT_UPDATE_URL={args.base_url.rstrip('/')}/manifest.json")
    print("\n  Upload the tarball BEFORE the manifest. The other order leaves a")
    print("  window where every worker fetches a manifest naming a file that is")
    print("  not there yet, and reports a failed update it did not need to.")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
