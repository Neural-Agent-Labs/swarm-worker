"""`HubTransport` must produce exactly the requests the loop used to build inline.

This is the seam the mesh will plug into
(`nal-net/docs/design/2026-07-22-nal-net-decentralization.md`), so the point of
these tests is not that HTTP works — it is that extracting the seam changed no
request. Each one pins a detail that had a reason to be there, and several of
those reasons are recorded incidents.
"""
from __future__ import annotations

import httpx
import pytest

from worker_agent.transport import HubTransport, Transport, TransportPollError


def _transport(handler) -> HubTransport:
    """A HubTransport whose socket is a function.

    `httpx.MockTransport` keeps the real client — URL joining, query encoding,
    JSON serialisation and timeout plumbing all still run — so what these
    tests observe is what would go on the wire.
    """
    client = httpx.AsyncClient(
        base_url="http://hub",
        timeout=15.0,
        headers={"Authorization": "Bearer tok"},
        transport=httpx.MockTransport(handler),
    )
    return HubTransport("http://hub", "tok", client=client)


@pytest.mark.asyncio
async def test_hub_transport_satisfies_the_protocol():
    assert isinstance(_transport(lambda r: httpx.Response(200, json={})), Transport)


@pytest.mark.asyncio
async def test_poll_returns_none_on_204():
    """204 is the ordinary idle case, not an error.

    The loop distinguishes "no job" from "poll failed" by this, and only the
    latter sleeps 5s. Collapsing them would turn an idle network into a worker
    that polls at a fifth of its rate.
    """
    t = _transport(lambda r: httpx.Response(204))
    assert await t.poll("w1", "video_gen", 10) is None
    await t.aclose()


@pytest.mark.asyncio
async def test_poll_sends_worker_id_capabilities_and_timeout():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = request.url
        return httpx.Response(200, json={"job_id": "j1"})

    t = _transport(handler)
    job = await t.poll("w1", "video_gen,t2i", 10)
    assert job == {"job_id": "j1"}
    assert seen["url"].path == "/api/workers/poll"
    assert dict(seen["url"].params) == {
        "worker_id": "w1",
        "capabilities": "video_gen,t2i",
        "timeout": "10",
    }
    await t.aclose()


@pytest.mark.asyncio
async def test_poll_raises_with_the_status_on_anything_else():
    """The loop logs the status code. Losing it would leave "poll failed" with
    no way to tell a 401 (bad key, never recovers) from a 502 (retry)."""
    t = _transport(lambda r: httpx.Response(503))
    with pytest.raises(TransportPollError) as exc:
        await t.poll("w1", "x", 10)
    assert exc.value.status_code == 503
    await t.aclose()


@pytest.mark.asyncio
async def test_poll_waits_longer_than_the_long_poll_it_asked_for():
    """A read timeout at or below the server's hold time would abort every
    idle poll as an error. The inline code used POLL_TIMEOUT + 5; keep it."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["timeout"] = request.extensions["timeout"]["read"]
        return httpx.Response(204)

    t = _transport(handler)
    await t.poll("w1", "x", 10)
    assert seen["timeout"] == 15
    await t.aclose()


@pytest.mark.asyncio
async def test_upload_url_sends_worker_id():
    """audit P0-F: the hub authorizes the upload URL against this worker's live
    Redis claim. Drop `worker_id` and every file-output job 403s."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = request.url
        return httpx.Response(200, json={"upload_url": "u", "result_url": "r"})

    t = _transport(handler)
    info = await t.upload_url("j1", "w1", "out.mp4", "video/mp4")
    assert info == {"upload_url": "u", "result_url": "r"}
    assert seen["url"].path == "/api/jobs/j1/upload-url"
    assert dict(seen["url"].params) == {
        "filename": "out.mp4",
        "content_type": "video/mp4",
        "worker_id": "w1",
    }
    await t.aclose()


@pytest.mark.asyncio
async def test_upload_url_raises_rather_than_returning_a_broken_dict():
    """The caller indexes ["upload_url"] straight away. A silent non-2xx would
    surface as a KeyError from somewhere else entirely."""
    t = _transport(lambda r: httpx.Response(403, json={"detail": "no claim"}))
    with pytest.raises(httpx.HTTPStatusError):
        await t.upload_url("j1", "w1", "out.mp4", "video/mp4")
    await t.aclose()


@pytest.mark.asyncio
async def test_complete_posts_the_body_and_returns_the_completion():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = request.url
        seen["body"] = request.read()
        return httpx.Response(200, json={"earned": 1.25})

    t = _transport(handler)
    result = await t.complete("j1", "w1", {"result_url": "r"})
    assert result == {"earned": 1.25}
    assert seen["url"].path == "/api/jobs/j1/complete"
    assert dict(seen["url"].params) == {"worker_id": "w1"}
    assert b'"result_url"' in seen["body"]
    await t.aclose()


@pytest.mark.asyncio
async def test_complete_raises_so_the_job_is_not_recorded_as_earned():
    """`run_worker` turns a raised complete into a /fail. Swallowing it here
    would post a dashboard earning for a job the hub never accepted."""
    t = _transport(lambda r: httpx.Response(409))
    with pytest.raises(httpx.HTTPStatusError):
        await t.complete("j1", "w1", {})
    await t.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("op,path", [("fail", "fail"), ("release", "release")])
async def test_fail_and_release_hit_their_own_endpoints(op, path):
    """These two are not interchangeable: /release re-queues, /fail is terminal
    and is the only thing that moves reputation down."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = request.url
        return httpx.Response(200, json={})

    t = _transport(handler)
    await getattr(t, op)("j1", "w1", {"reason": "x"})
    assert seen["url"].path == f"/api/jobs/j1/{path}"
    assert dict(seen["url"].params) == {"worker_id": "w1"}
    await t.aclose()


@pytest.mark.asyncio
async def test_register_returns_the_body_on_200_and_none_otherwise():
    """Registration is advisory — the hub re-learns the worker from its first
    poll — so a non-200 must not stop the worker starting."""
    t = _transport(lambda r: httpx.Response(200, json={"worker_id": "w1"}))
    assert await t.register({"worker_name": "w1"}) == {"worker_id": "w1"}
    await t.aclose()

    t = _transport(lambda r: httpx.Response(500, text="boom"))
    assert await t.register({"worker_name": "w1"}) is None
    await t.aclose()


@pytest.mark.asyncio
async def test_one_client_serves_every_call():
    """The old code opened an AsyncClient per call, so a 90-minute video paid a
    TLS handshake to api.nal.digital every PROGRESS_INTERVAL (2s) — ~2700 of
    them to deliver 2700 small JSON bodies. Connection reuse is the point."""
    t = _transport(lambda r: httpx.Response(200, json={}))
    client = t._client
    await t.progress("j1", "w1", {"progress": 0.1})
    await t.progress("j1", "w1", {"progress": 0.2})
    await t.complete("j1", "w1", {})
    assert t._client is client
    await t.aclose()


@pytest.mark.asyncio
async def test_auth_header_rides_every_request():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={})

    t = _transport(handler)
    await t.register({})
    await t.progress("j1", "w1", {})
    await t.complete("j1", "w1", {})
    assert seen == ["Bearer tok"] * 3
    await t.aclose()


@pytest.mark.parametrize("op", ["fail", "release", "progress"])
@pytest.mark.asyncio
async def test_a_refused_report_is_not_silence(op):
    """These three used to discard the response without reading its status.

    `run_worker._hand_back` exists to log "could not hand this job back on the
    hub", and it wraps precisely `fail` and `release` — so its `except` could
    never fire. A hub answering 500 left the worker certain it had reported,
    while the job sat claimed until the watchdog expired it (~11 min, three
    times over), and `jobs_failed` never moved. `jobs_failed` is the only thing
    that lowers reputation, so a worker dropping every job kept a spotless
    record and a clean log at the same time.
    """
    t = _transport(lambda r: httpx.Response(500, json={"detail": "nope"}))
    with pytest.raises(httpx.HTTPStatusError):
        await getattr(t, op)("job1", "w1", {"error": "boom"})
    await t.aclose()


@pytest.mark.parametrize("op", ["fail", "release", "progress"])
@pytest.mark.asyncio
async def test_a_report_the_hub_accepted_stays_quiet(op):
    t = _transport(lambda r: httpx.Response(200, json={}))
    assert await getattr(t, op)("job1", "w1", {"error": "boom"}) is None
    await t.aclose()


@pytest.mark.asyncio
async def test_hand_back_now_logs_what_it_promised_to_log(caplog):
    """The other half of the same defect, from the caller's side."""
    import logging

    from worker_agent.agent import _hand_back

    t = _transport(lambda r: httpx.Response(503))
    with caplog.at_level(logging.WARNING, logger="worker_agent.agent"):
        await _hand_back(t, "w1", "job1", endpoint="fail", payload={"error": "boom"})
    await t.aclose()

    assert any("Could not fail job job1" in r.getMessage() for r in caplog.records)
