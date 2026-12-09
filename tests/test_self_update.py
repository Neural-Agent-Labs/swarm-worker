"""Tests for worker_agent self-update.

HTTP is exercised two ways:
  - mocked via respx (fast unit checks)
  - against a REAL stdlib http.server (proves no hard coupling to a mock lib)
"""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from worker_agent import self_update


@pytest.fixture(autouse=True)
def _isolate_version_file(tmp_path, monkeypatch):
    """Never let a test write to the real .worker/version.json.

    Defaults VERSION_FILE to a throwaway path; tests that care about the
    version-bump can monkeypatch su.VERSION_FILE to their own file.
    """
    monkeypatch.setattr(
        self_update, "VERSION_FILE", tmp_path / "_default_version.json"
    )


@pytest.fixture(autouse=True)
def _mechanics_run_as_a_build_without_a_key_or_a_channel(monkeypatch):
    """This file tests the MECHANICS -- checksums, traversal, overlay, rollback
    -- with plain unsigned manifests, which is exactly what a build shipped
    before 24.09.2026 still does. The shipped defaults (a baked release key and
    a manifest URL) are pinned in `test_the_update_channel_is_on_and_signed.py`,
    and the signing tests below set their own key on top of this."""
    import worker_agent.config as cfg

    monkeypatch.setattr(cfg, "AGENT_RELEASE_KEY", "", raising=False)
    monkeypatch.setattr(cfg, "AGENT_UPDATE_URL", "", raising=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_worker_agent_tar(version: str = "9.9.9", *, nested: bool = True,
                           traversal: bool = False) -> bytes:
    """Build a .tar.gz that looks like a worker_agent package.

    nested=True  -> archive has a top-level worker_agent/ dir
    nested=False -> archive root IS the worker_agent contents
    traversal=True -> inject a malicious ../ member
    """
    prefix = "worker_agent/" if nested else ""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        files = {
            f"{prefix}__init__.py": f'__version__ = "{version}"\n'.encode(),
            f"{prefix}auth.py": b"# updated auth\n",
            f"{prefix}new_marker.py": b"# proves overlay applied\n",
        }
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if traversal:
            evil = b"pwned\n"
            info = tarfile.TarInfo(name="../escaped.py")
            info.size = len(evil)
            tar.addfile(info, io.BytesIO(evil))
    return buf.getvalue()


def _make_target(tmp_path: Path) -> Path:
    """Create a fake current worker_agent/ dir + version.json."""
    target = tmp_path / "worker_agent"
    target.mkdir()
    (target / "__init__.py").write_text('__version__ = "0.2.2"\n', encoding="utf-8")
    (target / "auth.py").write_text("# old auth\n", encoding="utf-8")
    return target


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# disabled
# ---------------------------------------------------------------------------

def test_disabled_when_url_empty(tmp_path):
    target = _make_target(tmp_path)
    res = self_update.check_and_update(
        update_url="", current_version="0.2.2", target_dir=target
    )
    assert res["updated"] is False
    assert res["reason"] == "disabled"
    # untouched
    assert not (target / "new_marker.py").exists()


def test_disabled_when_config_url_empty(tmp_path, monkeypatch):
    target = _make_target(tmp_path)
    import worker_agent.config as cfg
    monkeypatch.setattr(cfg, "AGENT_UPDATE_URL", "", raising=False)
    monkeypatch.setattr(cfg, "AGENT_UPDATE_ENABLED", True, raising=False)
    res = self_update.check_and_update(current_version="0.2.2", target_dir=target)
    assert res == {"updated": False, "from": "0.2.2", "to": "", "reason": "disabled"}


def test_disabled_when_enabled_false(tmp_path, monkeypatch):
    target = _make_target(tmp_path)
    import worker_agent.config as cfg
    monkeypatch.setattr(cfg, "AGENT_UPDATE_URL", "https://x/manifest.json", raising=False)
    monkeypatch.setattr(cfg, "AGENT_UPDATE_ENABLED", False, raising=False)
    res = self_update.check_and_update(current_version="0.2.2", target_dir=target)
    assert res["reason"] == "disabled"


# ---------------------------------------------------------------------------
# up-to-date
# ---------------------------------------------------------------------------

def test_up_to_date(tmp_path):
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    manifest = {"version": "0.2.2", "url": "https://h/wa.tar.gz", "sha256": "deadbeef"}
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    assert res["updated"] is False
    assert res["reason"] == "up-to-date"
    assert not (target / "new_marker.py").exists()


def test_older_manifest_is_not_applied(tmp_path):
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    manifest = {"version": "0.1.0", "url": "https://h/wa.tar.gz", "sha256": "x"}
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    assert res["updated"] is False
    assert res["reason"] == "up-to-date"


# ---------------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------------

def test_happy_path_overlay_and_version_bump(tmp_path, monkeypatch):
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    version_file = tmp_path / ".worker" / "version.json"
    version_file.parent.mkdir(parents=True)
    # version.json written with BOM, like the real launcher
    version_file.write_text(
        json.dumps({"version": "0.2.2", "engine_commit": "abc"}, indent=2),
        encoding="utf-8-sig",
    )

    tar_bytes = _make_worker_agent_tar(version="0.3.0", nested=True)
    manifest = {
        "version": "0.3.0",
        "url": "https://h/wa.tar.gz",
        "sha256": _sha(tar_bytes),
    }

    monkeypatch.setattr(self_update, "VERSION_FILE", version_file)
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        respx.get("https://h/wa.tar.gz").respond(
            content=tar_bytes, headers={"content-type": "application/gzip"}
        )
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )

    assert res["updated"] is True
    assert res["to"] == "0.3.0"
    # overlay applied
    assert (target / "new_marker.py").exists()
    assert '__version__ = "0.3.0"' in (target / "__init__.py").read_text()
    # backup removed
    assert not (tmp_path / "worker_agent.bak").exists()
    # version.json bumped, BOM preserved
    raw = version_file.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    data = json.loads(version_file.read_text(encoding="utf-8-sig"))
    assert data["version"] == "0.3.0"
    assert data["engine_commit"] == "abc"  # other fields preserved


def test_happy_path_flat_archive(tmp_path):
    """Archive root IS worker_agent contents (no top-level worker_agent/ dir)."""
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    tar_bytes = _make_worker_agent_tar(version="0.3.0", nested=False)
    manifest = {"version": "0.3.0", "url": "https://h/wa.tar.gz", "sha256": _sha(tar_bytes)}
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        respx.get("https://h/wa.tar.gz").respond(content=tar_bytes)
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    assert res["updated"] is True
    assert (target / "new_marker.py").exists()


# ---------------------------------------------------------------------------
# checksum mismatch
# ---------------------------------------------------------------------------

def test_checksum_mismatch_aborts(tmp_path):
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    tar_bytes = _make_worker_agent_tar(version="0.3.0")
    manifest = {"version": "0.3.0", "url": "https://h/wa.tar.gz", "sha256": "0" * 64}
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        respx.get("https://h/wa.tar.gz").respond(content=tar_bytes)
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    assert res["updated"] is False
    assert res["reason"] == "checksum-mismatch"
    # target untouched, no leftover backup
    assert not (target / "new_marker.py").exists()
    assert (target / "auth.py").read_text() == "# old auth\n"
    assert not (tmp_path / "worker_agent.bak").exists()


# ---------------------------------------------------------------------------
# network / parse failures (fail-open)
# ---------------------------------------------------------------------------

def test_network_error_fail_open(tmp_path):
    respx = pytest.importorskip("respx")
    import httpx
    target = _make_target(tmp_path)
    with respx.mock:
        respx.get("https://h/manifest.json").mock(
            side_effect=httpx.ConnectError("boom")
        )
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    assert res["updated"] is False
    assert res["reason"] == "manifest-fetch-failed"
    assert not (target / "new_marker.py").exists()


def test_bad_manifest_json_fail_open(tmp_path):
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    with respx.mock:
        respx.get("https://h/manifest.json").respond(
            content=b"not json at all", headers={"content-type": "application/json"}
        )
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    assert res["updated"] is False
    assert res["reason"] == "manifest-fetch-failed"
    assert not (target / "new_marker.py").exists()


def test_manifest_missing_fields(tmp_path):
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json={"version": "9.9.9"})
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    assert res["updated"] is False
    assert res["reason"] == "bad-manifest"


# ---------------------------------------------------------------------------
# path traversal
# ---------------------------------------------------------------------------

def test_path_traversal_rejected(tmp_path):
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    tar_bytes = _make_worker_agent_tar(version="0.3.0", traversal=True)
    manifest = {"version": "0.3.0", "url": "https://h/wa.tar.gz", "sha256": _sha(tar_bytes)}
    escaped = tmp_path / "escaped.py"
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        respx.get("https://h/wa.tar.gz").respond(content=tar_bytes)
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    assert res["updated"] is False
    assert res["reason"] == "extract-failed"
    # nothing written outside target
    assert not escaped.exists()
    assert not (target / "new_marker.py").exists()


def test_invalid_payload_rejected(tmp_path):
    """A well-formed tar that is NOT worker_agent must be rejected."""
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b"hello\n"
        info = tarfile.TarInfo(name="random.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    tar_bytes = buf.getvalue()
    manifest = {"version": "0.3.0", "url": "https://h/wa.tar.gz", "sha256": _sha(tar_bytes)}
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        respx.get("https://h/wa.tar.gz").respond(content=tar_bytes)
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    assert res["updated"] is False
    assert res["reason"] == "invalid-payload"
    assert not (target / "random.txt").exists()


# ---------------------------------------------------------------------------
# version comparison helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cand,cur,expected", [
    ("0.3.0", "0.2.2", True),
    ("0.2.2", "0.2.2", False),
    ("0.2.1", "0.2.2", False),
    ("1.0.0", "0.9.9", True),
    ("0.10.0", "0.9.0", True),     # numeric, not lexicographic
    ("v2", "v1", True),            # non-numeric fallback to string-ineq
    ("same", "same", False),
])
def test_is_newer(cand, cur, expected):
    assert self_update._is_newer(cand, cur) is expected


# ---------------------------------------------------------------------------
# REAL http.server end-to-end (no mock library)
# ---------------------------------------------------------------------------

def test_real_http_server_end_to_end(tmp_path, monkeypatch):
    """Prove check_and_update works against a real HTTP server, not just mocks."""
    target = _make_target(tmp_path)
    version_file = tmp_path / ".worker" / "version.json"
    version_file.parent.mkdir(parents=True)
    version_file.write_text(
        json.dumps({"version": "0.2.2"}, indent=2), encoding="utf-8-sig"
    )

    tar_bytes = _make_worker_agent_tar(version="0.4.0", nested=True)

    # We need the server's port to build the manifest URL, so serve the
    # manifest dynamically with the right bundle url.
    holder = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # silence
            pass

        def do_GET(self):
            if self.path == "/manifest.json":
                body = json.dumps({
                    "version": "0.4.0",
                    "url": holder["bundle_url"],
                    "sha256": _sha(tar_bytes),
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/wa.tar.gz":
                self.send_response(200)
                self.send_header("Content-Type", "application/gzip")
                self.send_header("Content-Length", str(len(tar_bytes)))
                self.end_headers()
                self.wfile.write(tar_bytes)
            else:
                self.send_response(404)
                self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    holder["bundle_url"] = f"http://127.0.0.1:{port}/wa.tar.gz"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    monkeypatch.setattr(self_update, "VERSION_FILE", version_file)
    try:
        res = self_update.check_and_update(
            update_url=f"http://127.0.0.1:{port}/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    finally:
        server.shutdown()

    assert res["updated"] is True, res
    assert res["to"] == "0.4.0"
    assert (target / "new_marker.py").exists()
    assert '__version__ = "0.4.0"' in (target / "__init__.py").read_text()
    assert json.loads(version_file.read_text(encoding="utf-8-sig"))["version"] == "0.4.0"


# ---------------------------------------------------------------------------
# the panel travels too
#
# Until 25.08.2026 it did not, and that silently capped what could ever be
# shipped to an installed worker: `worker_gui/` is the browser UI every user
# operates, and no update could touch it.
# ---------------------------------------------------------------------------

def _make_bundle_with_panel(version: str = "9.9.9", *, panel: bool = True,
                            panel_broken: bool = False) -> bytes:
    buf = io.BytesIO()
    files = {
        "worker_agent/__init__.py": f'__version__ = "{version}"\n'.encode(),
        "worker_agent/auth.py": b"# updated auth\n",
    }
    if panel:
        files["worker_gui/server.py"] = b"# updated panel\n"
        if not panel_broken:
            files["worker_gui/localgroup.py"] = b"# groups in the panel\n"
            files["worker_gui/static/index.html"] = b"<title>updated</title>\n"
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _make_panel(tmp_path: Path) -> Path:
    gui = tmp_path / "worker_gui"
    (gui / "static").mkdir(parents=True)
    (gui / "server.py").write_text("# old panel\n", encoding="utf-8")
    (gui / "static" / "index.html").write_text("<title>old</title>\n", encoding="utf-8")
    return gui


def _run_update(tmp_path, payload: bytes):
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    manifest = {"version": "9.9.9", "url": "https://h/wa.tar.gz", "sha256": _sha(payload)}
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        respx.get("https://h/wa.tar.gz").respond(content=payload)
        res = self_update.check_and_update(
            update_url="https://h/manifest.json",
            current_version="0.2.2",
            target_dir=target,
        )
    return res, target


def test_a_bundle_carrying_the_panel_updates_the_panel(tmp_path):
    gui = _make_panel(tmp_path)
    res, _ = _run_update(tmp_path, _make_bundle_with_panel())
    assert res["updated"] is True
    assert (gui / "server.py").read_text(encoding="utf-8") == "# updated panel\n"
    # The whole point: a file that did not exist on this machine arrives.
    assert (gui / "localgroup.py").exists()
    assert "updated" in (gui / "static" / "index.html").read_text(encoding="utf-8")


def test_a_bundle_without_a_panel_is_a_normal_update_not_a_failure(tmp_path):
    """Every manifest built before this change looks exactly like this."""
    gui = _make_panel(tmp_path)
    res, target = _run_update(tmp_path, _make_bundle_with_panel(panel=False))
    assert res["updated"] is True
    assert (target / "auth.py").read_text(encoding="utf-8") == "# updated auth\n"
    assert (gui / "server.py").read_text(encoding="utf-8") == "# old panel\n"


def test_a_directory_named_worker_gui_that_is_not_the_panel_is_left_alone(tmp_path):
    gui = _make_panel(tmp_path)
    res, target = _run_update(tmp_path, _make_bundle_with_panel(panel_broken=True))
    # The agent still updates - the two are independent on purpose.
    assert res["updated"] is True
    assert (target / "auth.py").read_text(encoding="utf-8") == "# updated auth\n"
    assert (gui / "server.py").read_text(encoding="utf-8") == "# old panel\n"


def test_a_machine_with_no_panel_yet_gets_one(tmp_path):
    """A worker installed from a package that predates worker_gui entirely."""
    res, target = _run_update(tmp_path, _make_bundle_with_panel())
    assert res["updated"] is True
    assert (target.parent / "worker_gui" / "localgroup.py").exists()


def test_the_panel_backup_does_not_survive_a_successful_update(tmp_path):
    _make_panel(tmp_path)
    _run_update(tmp_path, _make_bundle_with_panel())
    assert not (tmp_path / "worker_gui.bak").exists()


# ---------------------------------------------------------------------------
# which version am I?
#
# Getting this wrong is not cosmetic: an installed worker that misreports its
# version re-downloads and re-applies the same bundle on every start, forever.
# ---------------------------------------------------------------------------

def test_the_install_record_beats_the_source_constant(tmp_path, monkeypatch):
    """`worker_agent.__version__` is maintained by nobody -- it read 0.2.2
    across the whole 0.3.x line. version.json is what the build stamps and what
    this module bumps."""
    vf = tmp_path / "version.json"
    vf.write_text(json.dumps({"version": "0.3.4"}), encoding="utf-8")
    monkeypatch.setattr(self_update, "VERSION_FILE", vf)
    assert self_update._current_version() == "0.3.4"


def test_a_source_checkout_still_reports_something(tmp_path, monkeypatch):
    monkeypatch.setattr(self_update, "VERSION_FILE", tmp_path / "absent.json")
    from worker_agent import __version__ as src_version

    assert self_update._current_version() == src_version


def test_an_install_record_with_no_version_falls_through(tmp_path, monkeypatch):
    vf = tmp_path / "version.json"
    vf.write_text(json.dumps({"portable": True}), encoding="utf-8")
    monkeypatch.setattr(self_update, "VERSION_FILE", vf)
    from worker_agent import __version__ as src_version

    assert self_update._current_version() == src_version


def test_an_applied_update_settles_instead_of_repeating(tmp_path, monkeypatch):
    """The regression this came from: apply, then ask again and be told
    up-to-date rather than being handed the same bundle a second time."""
    respx = pytest.importorskip("respx")
    vf = tmp_path / ".worker" / "version.json"
    vf.parent.mkdir()
    vf.write_text(json.dumps({"version": "0.2.2"}), encoding="utf-8")
    monkeypatch.setattr(self_update, "VERSION_FILE", vf)
    target = _make_target(tmp_path)
    payload = _make_bundle_with_panel()
    manifest = {"version": "9.9.9", "url": "https://h/wa.tar.gz", "sha256": _sha(payload)}
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        respx.get("https://h/wa.tar.gz").respond(content=payload)
        first = self_update.check_and_update(
            update_url="https://h/manifest.json", target_dir=target
        )
        second = self_update.check_and_update(
            update_url="https://h/manifest.json", target_dir=target
        )
    assert first["updated"] is True
    assert second["updated"] is False
    assert second["reason"] == "up-to-date"


# ---------------------------------------------------------------------------
# who signed this?
#
# The channel downloads code that the launcher then runs. `sha256` is a digest
# of a payload named by the same manifest, so it proves integrity in transit and
# nothing about authorship: whoever can serve the manifest can serve a matching
# tarball. Signing closes that.
# ---------------------------------------------------------------------------

def _keypair():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    sk = Ed25519PrivateKey.generate()
    pub = sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    import base64

    return sk, base64.urlsafe_b64encode(pub).decode().rstrip("=")


def _sign(manifest: dict, sk) -> dict:
    import base64

    sig = sk.sign(self_update._signed_bytes(manifest))
    return {**manifest, "signature": base64.urlsafe_b64encode(sig).decode().rstrip("=")}


def _use_key(monkeypatch, key_b64: str) -> None:
    import worker_agent.config as cfg

    monkeypatch.setattr(cfg, "AGENT_RELEASE_KEY", key_b64, raising=False)


def _try(tmp_path, manifest: dict, payload: bytes):
    respx = pytest.importorskip("respx")
    target = _make_target(tmp_path)
    with respx.mock:
        respx.get("https://h/manifest.json").respond(json=manifest)
        respx.get("https://h/wa.tar.gz").respond(content=payload)
        return self_update.check_and_update(
            update_url="https://h/manifest.json", current_version="0.2.2", target_dir=target
        ), target


def test_no_key_configured_keeps_todays_behaviour(tmp_path, monkeypatch):
    """Every worker already installed is here. Making signing mandatory
    retroactively would brick all of them."""
    _use_key(monkeypatch, "")
    payload = _make_worker_agent_tar()
    res, _ = _try(tmp_path, {"version": "9.9.9", "url": "https://h/wa.tar.gz",
                             "sha256": _sha(payload)}, payload)
    assert res["updated"] is True


def test_a_signed_manifest_is_accepted(tmp_path, monkeypatch):
    sk, pub = _keypair()
    _use_key(monkeypatch, pub)
    payload = _make_worker_agent_tar()
    m = _sign({"version": "9.9.9", "url": "https://h/wa.tar.gz", "sha256": _sha(payload)}, sk)
    res, target = _try(tmp_path, m, payload)
    assert res["updated"] is True
    assert (target / "new_marker.py").exists()


def test_an_unsigned_manifest_is_refused_when_a_key_is_set(tmp_path, monkeypatch):
    _sk, pub = _keypair()
    _use_key(monkeypatch, pub)
    payload = _make_worker_agent_tar()
    res, target = _try(tmp_path, {"version": "9.9.9", "url": "https://h/wa.tar.gz",
                                  "sha256": _sha(payload)}, payload)
    assert res["updated"] is False
    assert res["reason"] == "untrusted-manifest"
    assert not (target / "new_marker.py").exists()


def test_a_manifest_signed_by_somebody_else_is_refused(tmp_path, monkeypatch):
    """The attack the checksum cannot see: a valid manifest naming a valid
    tarball, both served by whoever took over the bucket."""
    theirs, _ = _keypair()
    _mine, pub = _keypair()
    _use_key(monkeypatch, pub)
    payload = _make_worker_agent_tar()
    m = _sign({"version": "9.9.9", "url": "https://h/wa.tar.gz", "sha256": _sha(payload)}, theirs)
    res, target = _try(tmp_path, m, payload)
    assert res["reason"] == "untrusted-manifest"
    assert not (target / "new_marker.py").exists()


def test_editing_a_signed_manifest_invalidates_it(tmp_path, monkeypatch):
    sk, pub = _keypair()
    _use_key(monkeypatch, pub)
    payload = _make_worker_agent_tar()
    m = _sign({"version": "9.9.9", "url": "https://h/wa.tar.gz", "sha256": _sha(payload)}, sk)
    m["url"] = "https://evil/wa.tar.gz"  # repoint the download, keep the signature
    res, _ = _try(tmp_path, m, payload)
    assert res["reason"] == "untrusted-manifest"


def test_a_broken_release_key_refuses_rather_than_downgrades(tmp_path, monkeypatch):
    """A typo in the key must not silently mean "accept anything"."""
    _use_key(monkeypatch, "not-base64-at-all!!")
    payload = _make_worker_agent_tar()
    res, _ = _try(tmp_path, {"version": "9.9.9", "url": "https://h/wa.tar.gz",
                             "sha256": _sha(payload)}, payload)
    assert res["reason"] == "untrusted-manifest"


def test_the_signature_survives_a_cdn_reserialising_the_json(tmp_path, monkeypatch):
    """Signing the raw body would break on any proxy that re-encodes JSON;
    the signature covers canonical fields, so key order and spacing are free."""
    sk, pub = _keypair()
    _use_key(monkeypatch, pub)
    payload = _make_worker_agent_tar()
    m = _sign({"version": "9.9.9", "url": "https://h/wa.tar.gz", "sha256": _sha(payload)}, sk)
    shuffled = {k: m[k] for k in sorted(m, reverse=True)}
    res, _ = _try(tmp_path, shuffled, payload)
    assert res["updated"] is True


def test_refusing_an_update_never_stops_a_worker(tmp_path, monkeypatch):
    """The whole module's guarantee. Refusing is not the same as failing."""
    _sk, pub = _keypair()
    _use_key(monkeypatch, pub)
    payload = _make_worker_agent_tar()
    res, _ = _try(tmp_path, {"version": "9.9.9", "url": "https://h/wa.tar.gz",
                             "sha256": _sha(payload)}, payload)
    assert set(res) >= {"updated", "from", "to", "reason"}
    assert res["updated"] is False
