"""The panel refuses to be driven by a web page the user happens to have open.

Every test here is a shape that reached a live handler before the guard
existed. The two that matter most:

* DNS rebinding -- a page on `evil.example` repoints its own name at
  127.0.0.1, so its requests arrive on loopback and it can read the replies.
  `POST /api/localgroup/invite` handed such a page a live ticket, and a ticket
  carries the group PSK.
* A bodyless cross-origin POST -- `fetch(url, {method:'POST', mode:'no-cors'})`
  sends no content type, FastAPI falls back to the route's default body, and
  `/api/localgroup/leave` destroyed a membership that cannot be re-minted.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI

from worker_gui.localonly import host_of, install, is_local

PANEL = "http://127.0.0.1:8765"


@pytest.fixture
def app():
    application = FastAPI()
    install(application)

    @application.get("/api/thing")
    async def _read() -> dict[str, str]:
        return {"read": "yes"}

    @application.post("/api/thing")
    async def _write(body: dict | None = None) -> dict[str, str]:
        return {"wrote": "yes"}

    return application


@pytest.fixture
def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=PANEL)


# -- the rebinding case ----------------------------------------------------


async def test_a_request_naming_another_host_is_refused(client):
    """The Host header is what a rebound page cannot launder: the socket is
    loopback, but the URL bar still says evil.example."""
    r = await client.get("/api/thing", headers={"host": "evil.example:8765"})
    await client.aclose()
    assert r.status_code == 403
    assert "different host" in r.json()["error"]


async def test_a_page_from_elsewhere_cannot_post_even_with_the_right_host(client):
    """Belt and braces: if the Host somehow reads as loopback, the Origin the
    browser attaches still names the page that sent it."""
    r = await client.post(
        "/api/thing",
        json={},
        headers={"origin": "http://evil.example:8765"},
    )
    await client.aclose()
    assert r.status_code == 403


async def test_the_panels_own_browser_is_let_through(client):
    """The guard is worthless if it also stops the product working. Both
    spellings of loopback, with the Origin a real browser sends on POST."""
    ok_get = await client.get("/api/thing")
    ok_post = await client.post("/api/thing", json={}, headers={"origin": PANEL})
    localhost = await client.get("/api/thing", headers={"host": "localhost:8765"})
    v6 = await client.get("/api/thing", headers={"host": "[::1]:8765"})
    await client.aclose()
    assert [r.status_code for r in (ok_get, ok_post, localhost, v6)] == [200, 200, 200, 200]


# -- the bodyless POST -----------------------------------------------------


async def test_a_post_without_a_json_content_type_never_reaches_a_handler(client):
    """`mode: 'no-cors'` cannot set a content type, and cannot ask for a
    preflight. Requiring one turns the whole shape into a non-request."""
    r = await client.post("/api/thing", headers={"host": "127.0.0.1:8765"})
    await client.aclose()
    assert r.status_code == 415
    assert "JSON" in r.json()["error"]


@pytest.mark.parametrize(
    "kind",
    ["text/plain", "application/x-www-form-urlencoded", "multipart/form-data", ""],
)
async def test_the_content_types_a_form_can_send_are_all_refused(client, kind):
    """These three are exactly what an HTML form can produce without the
    browser asking this app for permission first."""
    r = await client.post("/api/thing", content=b"{}", headers={"content-type": kind})
    await client.aclose()
    assert r.status_code == 415


async def test_reading_is_still_open_to_the_panels_own_page(client):
    """The content-type rule applies to methods that change something. A GET
    that demanded a JSON body would break the page itself."""
    r = await client.get("/api/thing")
    await client.aclose()
    assert r.status_code == 200


# -- the host parser -------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("127.0.0.1:8765", "127.0.0.1"),
        ("LocalHost:8765", "localhost"),
        ("[::1]:8765", "[::1]"),
        ("[::1]", "[::1]"),
        ("http://127.0.0.1:8765", "127.0.0.1"),
        ("", ""),
    ],
)
def test_the_host_is_read_the_same_way_out_of_both_headers(value, expected):
    assert host_of(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "0.0.0.0:8765",
        "127.0.0.1.evil.example",
        "evil.example",
        "127.0.0.1evil.example",
        "",
    ],
)
def test_names_that_only_look_like_loopback_are_not_loopback(value):
    """`0.0.0.0` is a bind address, not a destination, and a suffix match would
    let `127.0.0.1.evil.example` -- a name an attacker can simply register --
    through."""
    assert is_local(value) is False
