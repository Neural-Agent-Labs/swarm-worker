"""A worker built from this tree can be updated, and only by us.

Until 24.09.2026 every build shipped with no manifest URL and no release key:
the self-update machinery existed and could reach nobody, and the first build to
switch it on would have been the first build that could never be switched to
"signed" -- a key cannot be added to a worker that is already installed.

So this file pins the SHIPPED defaults, as `worker_agent.config` computes them
from a clean environment, against the two other places that must agree:

* the publish script, which decides where a manifest is written;
* `self_update`, which decides whether a manifest is trusted.

Every refusal is asserted through `check_and_update` against a real HTTP server,
because the property is "this build refuses", not "this constant is set".
"""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib
import io
import json
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import worker_agent.config as cfg
from worker_agent import self_update

ROOT = Path(__file__).resolve().parent.parent
PUBLISH_SCRIPT = ROOT / "scripts" / "publish-agent-update.py"

_ENV = ("NAL_NET_AGENT_UPDATE_URL", "NAL_NET_AGENT_RELEASE_KEY", "NAL_NET_AGENT_UPDATE_ENABLED")


def _shipped(monkeypatch, **env: str):
    """`worker_agent.config` as imported under exactly `env`, then restored."""
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    importlib.reload(cfg)
    return {
        "url": cfg.AGENT_UPDATE_URL,
        "key": cfg.AGENT_RELEASE_KEY,
        "enabled": cfg.AGENT_UPDATE_ENABLED,
    }


@pytest.fixture(autouse=True)
def _restore_config(monkeypatch):
    yield
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    importlib.reload(cfg)


@pytest.fixture(autouse=True)
def _isolate_version_file(tmp_path, monkeypatch):
    monkeypatch.setattr(self_update, "VERSION_FILE", tmp_path / "_version.json")


def _script_constants() -> dict[str, str]:
    tree = ast.parse(PUBLISH_SCRIPT.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node.value.value
    return out


# ------------------------------------------------------------------ the channel


def test_a_clean_build_has_a_channel(monkeypatch):
    shipped = _shipped(monkeypatch)
    assert shipped["url"].startswith("https://")
    assert shipped["enabled"] is True


def test_the_channel_is_where_the_publish_script_writes(monkeypatch):
    """One path, two files. The script's printed hint is not the contract; its
    constants are."""
    c = _script_constants()
    assert _shipped(monkeypatch)["url"] == f"https://{c['BUCKET_HOST']}/{c['PREFIX']}/manifest.json"


def test_an_empty_url_in_the_environment_is_not_a_way_to_lose_the_channel(monkeypatch):
    assert _shipped(monkeypatch, NAL_NET_AGENT_UPDATE_URL="")["url"] == cfg.DEFAULT_AGENT_UPDATE_URL


def test_the_owner_can_still_turn_updates_off(monkeypatch):
    shipped = _shipped(monkeypatch, NAL_NET_AGENT_UPDATE_ENABLED="false")
    assert shipped["enabled"] is False
    res = self_update.check_and_update(current_version="0.0.1", target_dir=Path("/nonexistent"))
    assert res["reason"] == "disabled"


# --------------------------------------------------------------------- the key


def test_a_clean_build_carries_a_usable_release_key(monkeypatch):
    _shipped(monkeypatch)
    key = self_update._release_key()
    assert key is not None and len(key) == 32

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    Ed25519PublicKey.from_public_bytes(key)  # raises if it is not a point


def test_an_empty_key_in_the_environment_does_not_switch_signing_off(monkeypatch):
    shipped = _shipped(monkeypatch, NAL_NET_AGENT_RELEASE_KEY="")
    assert shipped["key"] == cfg.DEFAULT_AGENT_RELEASE_KEY
    assert self_update._release_key()


def test_another_valid_key_still_overrides_for_a_staging_channel(monkeypatch):
    _sk, pub = _keypair()
    assert _shipped(monkeypatch, NAL_NET_AGENT_RELEASE_KEY=pub)["key"] == pub


def test_no_private_key_is_in_the_tree():
    """The public half is in config.py on purpose. The private half must never
    be: a signing key in the repo is a signing key in every clone."""
    offenders = []
    for base in ("worker_agent", "worker_gui", "scripts", "runtimes", "tests"):
        for f in (ROOT / base).rglob("*"):
            if f.is_file() and f.suffix in (".py", ".pem", ".key", ".json", ".txt", ".md"):
                text = f.read_text(encoding="utf-8", errors="ignore")
                if "BEGIN " + "PRIVATE KEY" in text:
                    offenders.append(str(f.relative_to(ROOT)))
    assert offenders == []


# ---------------------------------------------- what the shipped build refuses


def _keypair():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    sk = Ed25519PrivateKey.generate()
    pub = sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return sk, base64.urlsafe_b64encode(pub).decode().rstrip("=")


def _bundle() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in {
            "worker_agent/__init__.py": b'__version__ = "9.9.9"\n',
            "worker_agent/auth.py": b"# new\n",
            "worker_agent/new_marker.py": b"# applied\n",
        }.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _Server:
    def __init__(self, payload: bytes):
        outer = self
        self.hits: list[str] = []
        self.manifest: dict = {}

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.hits.append(self.path)
                body = json.dumps(outer.manifest).encode() if self.path == "/manifest.json" else payload
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _offer(tmp_path, monkeypatch, manifest_for, **env) -> tuple[dict, Path, list[str]]:
    payload = _bundle()
    srv = _Server(payload)
    srv.manifest = manifest_for(f"{srv.url}/wa.tar.gz", hashlib.sha256(payload).hexdigest())
    # Point the shipped build at this server the way an operator would.
    _shipped(monkeypatch, NAL_NET_AGENT_UPDATE_URL=f"{srv.url}/manifest.json", **env)
    target = tmp_path / "worker_agent"
    target.mkdir()
    (target / "__init__.py").write_text("", encoding="utf-8")
    (target / "auth.py").write_text("# old\n", encoding="utf-8")
    try:
        res = self_update.check_and_update(current_version="0.2.2", target_dir=target)
    finally:
        srv.close()
    return res, target, srv.hits


def _signed_by(sk):
    def make(url, sha):
        m = {"version": "9.9.9", "url": url, "sha256": sha}
        sig = sk.sign(self_update._signed_bytes(m))
        return {**m, "signature": base64.urlsafe_b64encode(sig).decode().rstrip("=")}

    return make


def test_the_shipped_build_refuses_an_unsigned_manifest(tmp_path, monkeypatch):
    res, target, hits = _offer(
        tmp_path, monkeypatch, lambda url, sha: {"version": "9.9.9", "url": url, "sha256": sha}
    )
    assert res["reason"] == "untrusted-manifest"
    assert not (target / "new_marker.py").exists()
    # Refused BEFORE anything was downloaded.
    assert hits == ["/manifest.json"]


def test_the_shipped_build_refuses_a_manifest_somebody_else_signed(tmp_path, monkeypatch):
    theirs, _ = _keypair()
    res, target, _ = _offer(tmp_path, monkeypatch, _signed_by(theirs))
    assert res["reason"] == "untrusted-manifest"
    assert not (target / "new_marker.py").exists()


def test_a_manifest_signed_for_the_key_the_build_carries_is_applied(tmp_path, monkeypatch):
    """The positive control: without it, a build that refuses EVERYTHING (a
    corrupted key, a missing `cryptography`) passes the two tests above."""
    sk, pub = _keypair()
    res, target, hits = _offer(tmp_path, monkeypatch, _signed_by(sk), NAL_NET_AGENT_RELEASE_KEY=pub)
    assert res["updated"] is True
    assert (target / "new_marker.py").exists()
    assert hits == ["/manifest.json", "/wa.tar.gz"]
