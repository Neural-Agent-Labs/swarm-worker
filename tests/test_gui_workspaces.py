"""Worker-panel side of trusted groups (W2/C.3).

The hub has isolated private workspaces since Phase 2 and `poll_for_job`
re-reads this owner's memberships on every poll — so joining a group needs no
restart and no change to worker_agent. The only missing piece was a place for
a person to paste the invite. These tests pin that place, and in particular the
two things a worker owner would notice if they broke: an unreachable hub must
read as a message rather than a stack trace, and the panel must never claim the
worker is in no pools at all.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from worker_gui import server


class _Cfg:
    hub_url = "https://hub.example/"
    api_key = "key-123"


def _no_config():
    return patch.object(server, "_hub", MagicMock(return_value=("", "")))


def _with_config():
    return patch("worker_agent.config.load_config", MagicMock(return_value=_Cfg()))


def _response(status=200, payload=None):
    r = MagicMock()
    r.status_code = status
    r.json = MagicMock(return_value=payload if payload is not None else {})
    return r


@pytest.mark.asyncio
async def test_listing_without_a_login_is_a_message_not_a_crash():
    with _no_config():
        out = await server.list_workspaces()
    assert out["ok"] is False
    assert "Log in" in out["error"]
    assert out["groups"] == []


@pytest.mark.asyncio
async def test_the_open_pools_are_always_reported():
    """A worker that has joined nothing still earns from `public` and `free`.
    Showing an empty list would read as 'this worker gets no jobs at all'."""
    with _with_config(), patch("httpx.request", MagicMock(return_value=_response(200, []))):
        out = await server.list_workspaces()
    assert out["ok"] is True
    assert out["pools"] == ["public", "free"]
    assert out["groups"] == []


@pytest.mark.asyncio
async def test_joined_groups_are_listed():
    payload = [{"workspace_id": "abc", "name": "Studio", "type": "private", "owner_id": 5}]
    with _with_config(), patch("httpx.request", MagicMock(return_value=_response(200, payload))):
        out = await server.list_workspaces()
    assert [g["name"] for g in out["groups"]] == ["Studio"]


@pytest.mark.asyncio
async def test_an_unreachable_hub_reads_as_a_message():
    with _with_config(), patch("httpx.request", MagicMock(side_effect=OSError("no route"))):
        out = await server.list_workspaces()
    assert out["ok"] is False
    assert "Hub unreachable" in out["error"]


@pytest.mark.asyncio
async def test_an_empty_invite_never_reaches_the_hub():
    call = MagicMock()
    with _with_config(), patch("httpx.request", call):
        out = await server.join_workspace(server.JoinBody(invite="   "))
    assert out["ok"] is False
    call.assert_not_called()


@pytest.mark.asyncio
async def test_a_pasted_invite_is_trimmed_before_it_is_sent():
    """A paste out of a messenger carries whitespace and a newline; the hub
    tolerates that too, but sending it dirty would make one side's tolerance
    the only thing standing between the user and a rejected invite."""
    call = MagicMock(return_value=_response(200, {"joined": True, "name": "Studio"}))
    with _with_config(), patch("httpx.request", call):
        out = await server.join_workspace(server.JoinBody(invite="  nn1.deadbeef.code \n"))
    assert out["ok"] is True
    assert call.call_args.kwargs["json"] == {"invite": "nn1.deadbeef.code"}


@pytest.mark.asyncio
async def test_a_rejected_invite_surfaces_the_hub_message():
    call = MagicMock(return_value=_response(403, {"detail": "Invite is not valid"}))
    with _with_config(), patch("httpx.request", call):
        out = await server.join_workspace(server.JoinBody(invite="nn1.x.y"))
    assert out == {"ok": False, "error": "Invite is not valid"}


@pytest.mark.asyncio
async def test_a_non_json_error_body_still_produces_an_error_string():
    r = MagicMock()
    r.status_code = 502
    r.json = MagicMock(side_effect=ValueError("not json"))
    with _with_config(), patch("httpx.request", MagicMock(return_value=r)):
        out = await server.join_workspace(server.JoinBody(invite="nn1.x.y"))
    assert out["ok"] is False
    assert "502" in out["error"]


@pytest.mark.asyncio
async def test_leaving_calls_the_membership_route_with_delete():
    call = MagicMock(return_value=_response(200, {"left": True}))
    with _with_config(), patch("httpx.request", call):
        out = await server.leave_workspace(server.LeaveBody(workspace_id="ws-1"))
    assert out["ok"] is True
    assert call.call_args.args[0] == "DELETE"
    assert call.call_args.args[1].endswith("/api/workspaces/ws-1/membership")


@pytest.mark.asyncio
async def test_leaving_without_an_id_is_refused_locally():
    call = MagicMock()
    with _with_config(), patch("httpx.request", call):
        out = await server.leave_workspace(server.LeaveBody(workspace_id=""))
    assert out["ok"] is False
    call.assert_not_called()


@pytest.mark.asyncio
async def test_the_bearer_token_is_sent():
    call = MagicMock(return_value=_response(200, []))
    with _with_config(), patch("httpx.request", call):
        await server.list_workspaces()
    assert call.call_args.kwargs["headers"]["Authorization"] == "Bearer key-123"
