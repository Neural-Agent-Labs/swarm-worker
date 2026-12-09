"""Access-control (IDOR) tests for the generate API.

These tests prove the multi-tenant ownership gates added to:
  * GET /api/status/{job_id}
  * GET /api/videos/{path}  (incl. the encrypted .enc branch)
  * GET /api/jobs
  * POST /api/cancel/{job_id}
  * JobManager.is_owner / get_job_response / list_jobs / cancel_job

They exercise the access-control logic directly against a JobManager whose
GPU/queue dependencies are stubbed, and the routes via a lightweight FastAPI
app so no real engine bootstrap is required.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.api import generate as generate_api
from app.models.schemas import JobStatus
from app.services.job_manager import JobManager

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _make_manager(auth_enabled: bool) -> JobManager:
    """Build a JobManager with stubbed GPU dependencies."""
    mgr = JobManager.__new__(JobManager)
    mgr._output = None
    mgr._smart_queue = None
    mgr._jobs = {}
    mgr._cancelled = set()
    mgr._wan2gp_resolved = "/tmp/wan2gp"
    mgr._encryption_enabled = False
    mgr._auth_enabled = auth_enabled
    return mgr


def _seed_job(
    mgr: JobManager,
    job_id: str,
    user_id: str | None,
    videos: list[dict] | None = None,
    encryption_key_b64: str | None = None,
) -> dict:
    job = {
        "id": job_id,
        "status": JobStatus.completed,
        "progress": 1.0,
        "progress_text": "Completed",
        "output_type": "video",
        "videos": videos or [],
        "result": None,
        "error": None,
        "model_type": "t2v",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "request": None,
        "user_id": user_id,
    }
    if encryption_key_b64:
        job["_encryption_key_b64"] = encryption_key_b64
    mgr._jobs[job_id] = job
    return job


class _FakeOutputManager:
    """Minimal OutputManager stub for serve_video route tests."""

    def __init__(self, files: dict[str, bytes], enc_decrypted: bytes = b"plain"):
        # map of relative path -> bytes; presence means "exists"
        self._files = files
        self._enc_decrypted = enc_decrypted

    def get_local_path(self, path: str):
        from pathlib import Path

        if path in self._files:
            # Return a Path whose suffix drives the .enc branch. The file does
            # not need to physically exist because the route only inspects
            # .suffix before delegating to read_encrypted (stubbed) or
            # FileResponse (only reached for non-.enc paths that we register
            # as real temp files).
            return Path(path)
        return None

    def read_encrypted(self, enc_path, key, aad=None):
        return self._enc_decrypted


def _build_app(mgr: JobManager, output_manager, user_id: str | None) -> FastAPI:
    """Build a FastAPI app mounting the generate router with state + auth."""
    app = FastAPI()
    app.state.job_manager = mgr
    app.state.output_manager = output_manager
    app.state.smart_queue = None

    @app.middleware("http")
    async def _inject_user(request: Request, call_next):
        if user_id is not None:
            request.state.user_id = user_id
        return await call_next(request)

    app.include_router(generate_api.router, prefix="/api")
    return app


# ---------------------------------------------------------------------------
# JobManager.is_owner
# ---------------------------------------------------------------------------


def test_is_owner_auth_disabled_allows_everyone():
    mgr = _make_manager(auth_enabled=False)
    job = _seed_job(mgr, "j1", user_id="alice")
    assert mgr.is_owner(job, "bob") is True
    assert mgr.is_owner(job, None) is True


def test_is_owner_auth_enabled_matches_owner():
    mgr = _make_manager(auth_enabled=True)
    job = _seed_job(mgr, "j1", user_id="alice")
    assert mgr.is_owner(job, "alice") is True
    assert mgr.is_owner(job, "bob") is False


def test_is_owner_auth_enabled_denies_missing_ids():
    mgr = _make_manager(auth_enabled=True)
    # Missing requesting user -> denied (fail closed)
    job = _seed_job(mgr, "j1", user_id="alice")
    assert mgr.is_owner(job, None) is False
    assert mgr.is_owner(job, "") is False
    # Missing job owner -> denied (fail closed)
    orphan = _seed_job(mgr, "j2", user_id=None)
    assert mgr.is_owner(orphan, "alice") is False


# ---------------------------------------------------------------------------
# JobManager.get_job_response / list_jobs / cancel_job
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_job_response_owner_vs_nonowner():
    mgr = _make_manager(auth_enabled=True)
    _seed_job(mgr, "j1", user_id="alice")
    assert (await mgr.get_job_response("j1", requesting_user_id="alice")) is not None
    assert (await mgr.get_job_response("j1", requesting_user_id="bob")) is None
    assert (await mgr.get_job_response("j1", requesting_user_id=None)) is None


@pytest.mark.asyncio
async def test_get_job_response_auth_disabled_allows():
    mgr = _make_manager(auth_enabled=False)
    _seed_job(mgr, "j1", user_id="alice")
    assert (await mgr.get_job_response("j1", requesting_user_id="bob")) is not None
    assert (await mgr.get_job_response("j1", requesting_user_id=None)) is not None


def test_list_jobs_scopes_to_owner_when_auth_enabled():
    mgr = _make_manager(auth_enabled=True)
    _seed_job(mgr, "j1", user_id="alice")
    _seed_job(mgr, "j2", user_id="bob")
    alice_jobs = mgr.list_jobs(requesting_user_id="alice")
    assert {j["id"] for j in alice_jobs} == {"j1"}
    # Missing requester with auth on -> empty (fail closed)
    assert mgr.list_jobs(requesting_user_id=None) == []


def test_list_jobs_auth_disabled_returns_all():
    mgr = _make_manager(auth_enabled=False)
    _seed_job(mgr, "j1", user_id="alice")
    _seed_job(mgr, "j2", user_id="bob")
    assert len(mgr.list_jobs(requesting_user_id=None)) == 2


@pytest.mark.asyncio
async def test_cancel_job_denies_nonowner():
    mgr = _make_manager(auth_enabled=True)
    _seed_job(mgr, "j1", user_id="alice")
    # Pending so it is cancellable in principle
    mgr._jobs["j1"]["status"] = JobStatus.pending

    # Non-owner cannot cancel (returns False, same as not found)
    async def _noop_redis(_):
        return None

    mgr._mark_cancelled_redis = _noop_redis  # type: ignore[assignment]
    mgr._store_job = _noop_store  # type: ignore[assignment]

    assert (await mgr.cancel_job("j1", requesting_user_id="bob")) is False
    assert mgr._jobs["j1"]["status"] == JobStatus.pending
    # Owner can cancel
    assert (await mgr.cancel_job("j1", requesting_user_id="alice")) is True
    assert mgr._jobs["j1"]["status"] == JobStatus.cancelled


async def _noop_store(job_id, data):  # noqa: ANN001
    return None


# ---------------------------------------------------------------------------
# Route-level: GET /api/status/{job_id}
# ---------------------------------------------------------------------------


def test_status_route_owner_200_nonowner_404():
    mgr = _make_manager(auth_enabled=True)
    _seed_job(mgr, "j1", user_id="alice")

    owner_client = TestClient(_build_app(mgr, _FakeOutputManager({}), user_id="alice"))
    assert owner_client.get("/api/status/j1").status_code == 200

    other_client = TestClient(_build_app(mgr, _FakeOutputManager({}), user_id="bob"))
    assert other_client.get("/api/status/j1").status_code == 404


# ---------------------------------------------------------------------------
# Route-level: GET /api/videos/{path}
# ---------------------------------------------------------------------------


def test_serve_video_requires_job_id():
    mgr = _make_manager(auth_enabled=True)
    _seed_job(
        mgr,
        "j1",
        user_id="alice",
        videos=[{"url": "/api/videos/scenes/s1/take_1.mp4"}],
    )
    out = _FakeOutputManager({"scenes/s1/take_1.mp4": b"data"})
    client = TestClient(_build_app(mgr, out, user_id="alice"))
    # No job_id -> 400
    resp = client.get("/api/videos/scenes/s1/take_1.mp4")
    assert resp.status_code == 400


def test_serve_video_nonowner_gets_404():
    mgr = _make_manager(auth_enabled=True)
    _seed_job(
        mgr,
        "j1",
        user_id="alice",
        videos=[{"url": "/api/videos/scenes/s1/take_1.mp4"}],
    )
    out = _FakeOutputManager({"scenes/s1/take_1.mp4": b"data"})
    client = TestClient(_build_app(mgr, out, user_id="bob"))
    resp = client.get("/api/videos/scenes/s1/take_1.mp4?job_id=j1")
    assert resp.status_code == 404


def test_serve_video_path_not_in_job_gets_404():
    """A valid, owned job_id cannot be used to serve an arbitrary file."""
    mgr = _make_manager(auth_enabled=True)
    _seed_job(
        mgr,
        "j1",
        user_id="alice",
        videos=[{"url": "/api/videos/scenes/s1/take_1.mp4"}],
    )
    # The attacker requests a different existing file not tied to job j1.
    out = _FakeOutputManager(
        {
            "scenes/s1/take_1.mp4": b"data",
            "scenes/victim/take_1.mp4": b"secret",
        }
    )
    client = TestClient(_build_app(mgr, out, user_id="alice"))
    resp = client.get("/api/videos/scenes/victim/take_1.mp4?job_id=j1")
    assert resp.status_code == 404


def test_serve_video_encrypted_owner_ok_nonowner_404():
    import base64

    key_b64 = base64.b64encode(b"0" * 32).decode()
    mgr = _make_manager(auth_enabled=True)
    _seed_job(
        mgr,
        "j1",
        user_id="alice",
        videos=[{"url": "/api/videos/scenes/s1/take_1.enc"}],
        encryption_key_b64=key_b64,
    )
    out = _FakeOutputManager(
        {"scenes/s1/take_1.enc": b"cipher"}, enc_decrypted=b"PLAINTEXT"
    )

    owner = TestClient(_build_app(mgr, out, user_id="alice"))
    resp = owner.get("/api/videos/scenes/s1/take_1.enc?job_id=j1")
    assert resp.status_code == 200
    assert resp.content == b"PLAINTEXT"

    # Non-owner cannot decrypt another tenant's encrypted output.
    attacker = TestClient(_build_app(mgr, out, user_id="bob"))
    resp = attacker.get("/api/videos/scenes/s1/take_1.enc?job_id=j1")
    assert resp.status_code == 404


def test_serve_video_auth_disabled_still_works():
    """With auth off, ownership is not enforced but path must match the job."""
    mgr = _make_manager(auth_enabled=False)
    _seed_job(
        mgr,
        "j1",
        user_id=None,
        videos=[{"url": "/api/videos/out.mp4"}],
    )

    # Register a real temp file so the non-.enc FileResponse branch can read it.
    import tempfile
    from pathlib import Path

    tmpdir = Path(tempfile.mkdtemp())
    real = tmpdir / "out.mp4"
    real.write_bytes(b"video-bytes")

    class _RealOut(_FakeOutputManager):
        def get_local_path(self, path: str):
            if path == "out.mp4":
                return real
            return None

    client = TestClient(_build_app(mgr, _RealOut({"out.mp4": b"x"}), user_id=None))
    resp = client.get("/api/videos/out.mp4?job_id=j1")
    assert resp.status_code == 200
    assert resp.content == b"video-bytes"
