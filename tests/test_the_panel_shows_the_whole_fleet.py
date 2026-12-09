"""The panel could always describe this machine and nothing else.

That is the wrong shape for the question people actually ask. A second box is
switched on downstairs; is the hub seeing it? `/api/state` cannot answer -- it
is local by construction -- and the hub's per-worker route needs a worker id
that nothing in the API would hand you.

So these two routes are a pass-through, and what is worth testing about a
pass-through is the failure direction. A hub one version behind has no such
route and answers 404. The panel's job view, model downloads and start/stop
button have nothing to do with the hub's fleet endpoint, and must not go dark
because it is missing.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from worker_gui import server as panel


@pytest.fixture
def client():
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=panel.app),
        base_url="http://127.0.0.1:8765",
    )


@pytest.fixture
def hub(monkeypatch):
    """Records what the panel asked the hub, answers what the test wants."""
    calls: list[tuple[str, str]] = []
    answers: dict[str, dict] = {}

    def _call(method, path, payload=None):
        calls.append((method, path))
        return answers.get(path, {"ok": False, "error": "not stubbed"})

    monkeypatch.setattr(panel, "_hub_call", _call)
    return calls, answers


async def test_the_panel_asks_the_hub_for_the_owners_whole_fleet(client, hub):
    calls, answers = hub
    answers["/api/workers/mine"] = {
        "ok": True,
        "data": {
            "workers": [
                {
                    "id": "w-5060",
                    "gpu_model": "NVIDIA GeForce RTX 5060 Ti",
                    "online": True,
                    "heartbeating": True,
                    "in_flight": 1,
                }
            ],
            "total": 1,
            "online": 1,
        },
    }

    async with client as c:
        r = await c.get("/api/fleet")

    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["data"]["workers"][0]["gpu_model"] == "NVIDIA GeForce RTX 5060 Ti"
    assert ("GET", "/api/workers/mine") in calls


async def test_the_stats_route_is_a_separate_call(client, hub):
    """Separate because it costs differently on the hub: the windowed totals are
    the only queries behind either page that touch the jobs table."""
    calls, answers = hub
    answers["/api/workers/mine/stats"] = {
        "ok": True,
        "data": {"windows": {"last_24h": {"completed": 7, "escrowed": 0.56}}},
    }

    async with client as c:
        r = await c.get("/api/fleet/stats")

    assert r.json()["data"]["windows"]["last_24h"]["completed"] == 7
    assert ("GET", "/api/workers/mine/stats") in calls
    assert ("GET", "/api/workers/mine") not in calls, "the two must not be one call"


async def test_an_older_hub_without_the_route_is_a_line_of_text_not_a_failure(client, hub):
    """The panel is what somebody opens when something is wrong. A 500 here
    because a dependency is a version behind removes the tool at the moment it
    is wanted."""
    _calls, answers = hub
    answers["/api/workers/mine"] = {"ok": False, "error": "HTTP 404"}

    async with client as c:
        r = await c.get("/api/fleet")

    assert r.status_code == 200
    assert r.json() == {"ok": False, "error": "HTTP 404"}


async def test_a_signed_out_panel_says_so_rather_than_erroring(client, monkeypatch):
    """`_hub_call` itself answers this way when there is no key, so the route
    inherits it -- asserted through the real helper rather than the stub, since
    the point is that nothing here overrides it."""
    monkeypatch.setattr(panel, "_hub", lambda: (None, None))

    async with client as c:
        r = await c.get("/api/fleet")

    assert r.json()["ok"] is False
    assert "Log in" in r.json()["error"]


# --------------------------------------------------------------------------
# the page
# --------------------------------------------------------------------------


def _page() -> str:
    return Path("worker_gui/static/index.html").read_text(encoding="utf-8")


def test_the_page_renders_three_states_and_not_two():
    """"On, taking no work" is the state the whole feature exists to surface: the
    process is running and saying so, and the dispatcher is skipping it. A page
    that only branched on `online` would show it as off, which is the answer
    that sends its owner to reboot a machine that is already up."""
    page = _page()
    assert "w.in_flight > 0" in page
    assert "w.online" in page
    assert "w.heartbeating" in page
    assert "taking no work" in page
    assert "w.not_ready_reason" in page, "when the worker says why, say why"


def test_an_unreadable_card_shows_no_percentage_rather_than_zero():
    """A machine with no NVIDIA driver reports no utilisation at all. Rendering
    that as 0% would read as "idle" -- and on the hub a measured 0% across a long
    render is evidence of a bill for work the card did not do."""
    page = _page()
    assert "t.gpu_utilization_pct !== null" in page
    assert "t.gpu_utilization_pct !== undefined" in page


def test_the_page_says_when_a_machine_will_not_be_paid_at_all():
    """The fourth state, and the one the owner cannot deduce from the other
    three. A card can be on, heartbeating, ready and finishing jobs and still
    earn nothing forever, because payouts are off on the hub or the machine
    posted no stake. Both reasons were logged at debug level on the hub -- that
    is, nowhere -- so the only observable was a number that never moved."""
    page = _page()
    assert "w.payable === false" in page, (
        "must test for an explicit false: an older hub sends neither field, and "
        "'the hub did not say' must not render as 'you are not getting paid'"
    )
    assert "w.payout_blocked_reason" in page
    assert "payout_disabled" in page
    assert "no_stake" in page
    assert "not earning" in page
    # And it is actually put on the card. Building the string and never
    # concatenating it is the shape this file cannot otherwise catch: every
    # assertion above passes on a page that renders none of it.
    assert "held + done + pay" in page


def test_a_sub_cent_days_earnings_is_not_rendered_as_zero():
    """The hub floors a worker's share in tenths of a cent, so a day of chat
    turns owes something like $0.008. `toFixed(2)` would print "$0.00
    escrowed" -- the same false report, in the same place, that the payout fix
    was about, arriving from the formatting side."""
    page = _page()
    assert "toFixed(3)" in page
    assert "toFixed(2)" not in page.split("function renderFleetStats")[-1].split("}")[0]


def test_the_money_is_called_escrowed_on_the_page_too():
    """nal-net escrows; nal-users settles. A panel promising "earned" would be
    making a promise the hub cannot keep, to the one person who would notice."""
    page = _page()
    assert "escrowed" in page
    assert "settles separately" in page


def test_the_fleet_is_loaded_when_the_groups_are():
    page = _page()
    assert 'id="fleet"' in page
    assert "loadFleet();" in page
