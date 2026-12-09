"""The panel's group API, and the firewall helper underneath it.

These exist because the feature was unreachable from the product for its whole
first life: everything was a CLI, and the packaged worker's entry point is a
browser panel. A test that the routes work is a test that the feature ships.

The store is redirected to a temp file in every test. Without that these would
write a real Ed25519 founder key into the developer's `.worker/`, and worse,
would make plain `python -m worker_agent` on that machine silently choose group
mode afterwards.
"""

from __future__ import annotations

import json
import socket

import httpx
import pytest

from worker_agent.group import Discovery, Group


@pytest.fixture(autouse=True)
def _isolated_store(tmp_path, monkeypatch):
    store = tmp_path / "groups.json"
    monkeypatch.setattr("worker_agent.group_cli.GROUPS_FILE", store)
    return store


@pytest.fixture(autouse=True)
def _forget_firewall_checks():
    """`_needs_admin` is module state, so without this one test's firewall
    check authorises the next test's consent dialog."""
    from worker_gui import localgroup

    localgroup._needs_admin.clear()
    yield
    localgroup._needs_admin.clear()


@pytest.fixture
def client():
    from fastapi import FastAPI

    from worker_gui.localgroup import router

    app = FastAPI()
    app.include_router(router)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://panel")


def _group(name: str = "Studio") -> Group:
    return Group.create(name, Discovery(profile="lan"))


def _free_port() -> int:
    """A port the OS says is free, rather than one we hoped was.

    `/api/localgroup/serve` defaults to 47900 when no port is asked for -- the
    right default for a person clicking a button, and the wrong one for a test
    suite: a fixed number collides with whatever else is on the CI box, and
    with this file running against itself, which is exactly what the
    concurrency check on this suite does. See `test_relay.py`, which hit the
    same thing first.
    """
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# -- state -----------------------------------------------------------------


async def test_a_machine_in_no_group_says_so_without_erroring(client):
    body = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert body["ok"] is True
    assert body["groups"] == []
    assert body["founded"] == []
    assert body["serving"] is False


async def test_creating_a_group_makes_this_machine_a_member_of_it(client):
    created = (await client.post("/api/localgroup/create", json={"name": "Studio"})).json()
    assert created["ok"] is True
    body = (await client.get("/api/localgroup")).json()
    await client.aclose()
    # A founder should never have to "join" the group it just created.
    assert body["groups"][0]["name"] == "Studio"
    assert body["groups"][0]["founder"] is True
    assert body["founded"][0]["gid"].startswith("nalgid1.")


async def test_a_second_group_of_the_same_name_is_refused(client):
    await client.post("/api/localgroup/create", json={"name": "Studio"})
    again = (await client.post("/api/localgroup/create", json={"name": "Studio"})).json()
    await client.aclose()
    # Silently replacing the key would orphan every ticket already handed out.
    assert again["ok"] is False
    assert "already exists" in again["error"]


async def test_an_unnamed_group_is_refused(client):
    body = (await client.post("/api/localgroup/create", json={"name": "   "})).json()
    await client.aclose()
    assert body["ok"] is False


# -- joining ---------------------------------------------------------------


async def test_joining_with_a_ticket(client):
    g = _group("Elsewhere")
    body = (await client.post("/api/localgroup/join", json={"ticket": g.issue()})).json()
    await client.aclose()
    assert body["ok"] is True
    assert body["name"] == "Elsewhere"
    assert body["pinned"] is False


async def test_joining_reports_whether_the_id_was_pinned(client):
    """Pinning is the only check that a ticket is from who you think."""
    g = _group()
    body = (
        await client.post(
            "/api/localgroup/join", json={"ticket": g.issue(), "gid": f"nalgid1.{g.gid}"}
        )
    ).json()
    await client.aclose()
    assert body["ok"] is True and body["pinned"] is True


async def test_a_ticket_pinned_to_the_wrong_id_is_refused(client):
    mine, theirs = _group("Mine"), _group("Theirs")
    body = (
        await client.post(
            "/api/localgroup/join",
            json={"ticket": theirs.issue(), "gid": f"nalgid1.{mine.gid}"},
        )
    ).json()
    await client.aclose()
    assert body["ok"] is False
    assert "different group" in body["error"]


@pytest.mark.parametrize("junk", ["", "   ", "not-a-ticket", "nalgrp1.aaa.bbb"])
async def test_rubbish_in_the_ticket_box_is_an_error_not_a_traceback(client, junk):
    body = (await client.post("/api/localgroup/join", json={"ticket": junk})).json()
    await client.aclose()
    assert body["ok"] is False
    assert body["error"]


async def test_a_ticket_without_a_transport_key_is_refused_with_a_reason(client):
    g = _group()
    g.psk = b""  # a group minted before groups could talk
    body = (await client.post("/api/localgroup/join", json={"ticket": g.issue()})).json()
    await client.aclose()
    assert body["ok"] is False
    assert "new one" in body["error"]


async def test_an_expired_ticket_reads_as_lapsed_not_as_absent(client, _isolated_store):
    """"No group" would be a lie: the user set this up and it ran out."""
    import time

    g = _group("Lapsed")
    stale = g.issue(ttl=60, now=int(time.time()) - 100_000)
    _isolated_store.write_text(
        json.dumps({"groups": {}, "membership": {g.gid: {"ticket": stale, "name": "Lapsed"}}}),
        encoding="utf-8",
    )
    body = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert len(body["groups"]) == 1
    assert body["groups"][0]["expired"] is True


async def test_leaving(client):
    g = _group()
    await client.post("/api/localgroup/join", json={"ticket": g.issue()})
    left = (await client.post("/api/localgroup/leave", json={})).json()
    body = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert left["ok"] is True
    assert body["groups"] == []


# -- inviting --------------------------------------------------------------


async def test_a_machine_that_only_joined_cannot_invite(client):
    """Only the founder holds the key that can mint a ticket."""
    g = _group()
    await client.post("/api/localgroup/join", json={"ticket": g.issue()})
    body = (await client.post("/api/localgroup/invite", json={"days": 7})).json()
    await client.aclose()
    assert body["ok"] is False


async def test_an_invite_is_a_real_ticket_and_says_it_is_bearer(client):
    from worker_agent.group import verify

    await client.post("/api/localgroup/create", json={"name": "Studio"})
    body = (await client.post("/api/localgroup/invite", json={"days": 7})).json()
    await client.aclose()
    assert body["ok"] is True
    t = verify(body["ticket"], expected_gid=body["gid"])
    assert t.name == "Studio"
    assert t.psk is not None
    # The warning is not decoration: a leaked bearer ticket cannot be revoked
    # without rotating the whole group.
    assert "privately" in body["note"]


async def test_an_execute_only_invite_cannot_queue_work(client):
    from worker_agent.group import CAP_SUBMIT, verify

    await client.post("/api/localgroup/create", json={"name": "Studio"})
    body = (
        await client.post("/api/localgroup/invite", json={"days": 7, "execute_only": True})
    ).json()
    await client.aclose()
    assert CAP_SUBMIT not in verify(body["ticket"]).caps


# -- serving ---------------------------------------------------------------


async def test_serving_needs_a_group_first(client):
    body = (await client.post("/api/localgroup/serve", json={"on": True})).json()
    await client.aclose()
    assert body["ok"] is False
    assert "group" in body["error"].lower()


# -- invariants ------------------------------------------------------------


def test_the_panel_group_path_never_calls_the_hub():
    """The promise is "no NAL service". Enforced over the source."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[2] / "worker_gui" / "localgroup.py"
    ).read_text(encoding="utf-8")
    assert "_hub_call" not in src
    assert "nal.digital" not in src
    assert "api_key" not in src


def test_the_panel_does_not_call_these_trusted_groups():
    """`/api/workspaces` already owns that phrase for a different thing —
    account-bound, billed, hub-side. Reusing it is how the name-traps table in
    the NAL NET map gets another row."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "worker_gui"
    src = (root / "localgroup.py").read_text(encoding="utf-8")
    body = src.split('"""', 2)[-1]  # the docstring explains the trap; code must not repeat it
    assert "trusted group" not in body.lower()

    html = (root / "static" / "index.html").read_text(encoding="utf-8")
    assert "Local group" in html
    assert "Network groups" in html


# -- firewall helper -------------------------------------------------------


def test_the_firewall_helper_leaves_non_windows_alone(monkeypatch):
    from worker_agent.p2p import firewall

    monkeypatch.setattr(firewall, "is_windows", lambda: False)
    ok, msg = firewall.ensure_rules(47900, 47901)
    assert ok is True
    assert "not Windows" in msg


def test_an_unelevated_process_is_told_exactly_what_to_run(monkeypatch):
    from worker_agent.p2p import firewall

    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "is_admin", lambda: False)
    monkeypatch.setattr(firewall, "rules_present", lambda t, u: {"tcp": False, "udp": False})
    ok, msg = firewall.ensure_rules(47900, 47901)
    assert ok is False
    # Advice would be "add a firewall rule". This is a fix -- the exact line,
    # ending in the two ports, pointing at the entry point that cannot be
    # shadowed by whatever directory the admin shell happens to be in.
    assert msg.rstrip().endswith("_elevate.py\" 47900 47901")


def test_rules_already_there_is_not_a_failure(monkeypatch):
    from worker_agent.p2p import firewall

    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "rules_present", lambda t, u: {"tcp": True, "udp": True})
    ok, _msg = firewall.ensure_rules(47900, 47901)
    assert ok is True


def test_the_rules_are_scoped_to_the_local_subnet(monkeypatch):
    """The beacon is TTL 1, so nothing here should ever be reachable off-LAN."""
    import pathlib

    src = (
        pathlib.Path(__file__).resolve().parents[2]
        / "worker_agent" / "p2p" / "firewall.py"
    ).read_text(encoding="utf-8")
    assert src.count("-RemoteAddress LocalSubnet") == 2
    assert "-RemoteAddress Any" not in src


def test_the_panel_doctor_does_not_stop_one_step_short():
    """Finding a peer is not the same as being able to work with it.

    A ticket for a different group, a node on an older protocol, or one that
    simply refuses all leave every earlier check green. The panel's version
    originally ended at "Peer" while the CLI went on to a real encrypted round
    trip, so "Check setup" could report all-fine about a group that cannot
    talk.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2]
    for rel in ("worker_gui/localgroup.py", "worker_agent/p2p/doctor.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert "GroupTransport(" in src, rel
        assert 'require_cap=""' in src, rel  # reachability, not permission
        assert "handshake" in src.lower(), rel


# -- several groups at once -------------------------------------------------
#
# A machine in two groups was the case the singular panel got wrong in a way
# that lost data rather than merely looking odd, so these are the tests that
# matter most in this file.


async def test_every_group_is_listed_not_just_the_preferred_one(client):
    a, b = _group("Alpha"), _group("Beta")
    await client.post("/api/localgroup/join", json={"ticket": a.issue()})
    await client.post("/api/localgroup/join", json={"ticket": b.issue()})
    body = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert sorted(g["name"] for g in body["groups"]) == ["Alpha", "Beta"]


async def test_leaving_one_group_does_not_throw_away_the_other(client):
    """The bug this replaces: `leave` took no argument and emptied the whole
    membership map, so leaving one group deleted every ticket on the machine —
    and a member cannot re-mint a ticket, only the founder can."""
    a, b = _group("Alpha"), _group("Beta")
    await client.post("/api/localgroup/join", json={"ticket": a.issue()})
    await client.post("/api/localgroup/join", json={"ticket": b.issue()})
    left = (await client.post("/api/localgroup/leave", json={"gid": a.gid})).json()
    body = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert left["ok"] is True and left["name"] == "Alpha"
    assert [g["name"] for g in body["groups"]] == ["Beta"]


async def test_leaving_without_saying_which_is_refused_when_there_are_several(client):
    """Guessing here deletes a credential that cannot be recovered."""
    a, b = _group("Alpha"), _group("Beta")
    await client.post("/api/localgroup/join", json={"ticket": a.issue()})
    await client.post("/api/localgroup/join", json={"ticket": b.issue()})
    left = (await client.post("/api/localgroup/leave", json={})).json()
    body = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert left["ok"] is False
    assert len(body["groups"]) == 2


async def test_preference_decides_the_order_work_is_taken_in(client):
    a, b = _group("Alpha"), _group("Beta")
    await client.post("/api/localgroup/join", json={"ticket": a.issue()})
    await client.post("/api/localgroup/join", json={"ticket": b.issue()})
    # Alphabetical to begin with -- join order is an accident of setup.
    first = (await client.get("/api/localgroup")).json()
    assert first["groups"][0]["name"] == "Alpha"

    moved = (await client.post(
        "/api/localgroup/prefer", json={"gid": b.gid, "priority": -1}
    )).json()
    after = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert moved["ok"] is True
    assert after["groups"][0]["name"] == "Beta"
    # The worker builds its transport once at startup, so saying "done" without
    # saying "next time" would be a lie the user cannot see through.
    assert "start" in moved["applies"]


async def test_a_renewed_ticket_keeps_the_priority_it_was_given(client):
    """Joining a group already joined is a renewal. Resetting its priority
    would silently reorder the machine's work every time a ticket is topped
    up."""
    a, b = _group("Alpha"), _group("Beta")
    await client.post("/api/localgroup/join", json={"ticket": a.issue()})
    await client.post("/api/localgroup/join", json={"ticket": b.issue()})
    await client.post("/api/localgroup/prefer", json={"gid": b.gid, "priority": -1})
    await client.post("/api/localgroup/join", json={"ticket": b.issue()})
    body = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert body["groups"][0]["name"] == "Beta"


async def test_inviting_says_which_group_rather_than_guessing(client):
    """A minted ticket is a real credential for a real group and cannot be
    taken back, so picking the wrong one is not a recoverable mistake."""
    await client.post("/api/localgroup/create", json={"name": "Alpha"})
    await client.post("/api/localgroup/create", json={"name": "Beta"})
    blind = (await client.post("/api/localgroup/invite", json={"days": 7})).json()
    await client.aclose()
    assert blind["ok"] is False
    assert "which" in blind["error"].lower()


async def test_an_invite_for_a_named_group_is_minted_for_that_group(client):
    from worker_agent.group import verify

    created = (await client.post("/api/localgroup/create", json={"name": "Alpha"})).json()
    await client.post("/api/localgroup/create", json={"name": "Beta"})
    out = (await client.post(
        "/api/localgroup/invite", json={"days": 7, "gid": created["gid"]}
    )).json()
    await client.aclose()
    assert out["ok"] is True and out["group"] == "Alpha"
    assert verify(out["ticket"]).gid == created["gid"]


async def test_a_gid_that_matches_nothing_is_an_error_not_a_fallback(client):
    """Falling back to "the first group" here would act on a group the caller
    did not name — which, for leave, means deleting the wrong ticket."""
    a = _group("Alpha")
    await client.post("/api/localgroup/join", json={"ticket": a.issue()})
    left = (await client.post("/api/localgroup/leave", json={"gid": "ffff0000"})).json()
    served = (await client.post(
        "/api/localgroup/serve", json={"on": True, "gid": "ffff0000"}
    )).json()
    body = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert left["ok"] is False and served["ok"] is False
    assert len(body["groups"]) == 1


async def test_two_held_groups_do_not_land_on_one_port_or_one_queue_file(client):
    """Two nodes sharing a port cannot both bind, and two sharing a queue file
    take turns discarding each other's queue — `GroupNode._restore` drops a
    file belonging to another gid."""
    from worker_gui import localgroup

    a, b = _group("Alpha"), _group("Beta")
    await client.post("/api/localgroup/join", json={"ticket": a.issue()})
    await client.post("/api/localgroup/join", json={"ticket": b.issue()})
    first = (await client.post(
        "/api/localgroup/serve", json={"on": True, "port": _free_port()}
    )).json()
    second = (await client.post(
        "/api/localgroup/serve", json={"on": True, "gid": b.gid, "port": _free_port()}
    )).json()
    try:
        assert first["ok"] is True and second["ok"] is True
        assert first["port"] != second["port"]
        files = {h.node._state_file for h in localgroup._held.values()}
        assert len(files) == 2
        body = (await client.get("/api/localgroup")).json()
        assert [g["serving"] for g in body["groups"]] == [True, True]
    finally:
        await localgroup._stop_serving()
        await client.aclose()


# -- giving the group something to do ---------------------------------------
#
# The panel could create a group, hold its queue, invite machines, diagnose the
# firewall and reach members behind NAT, and had no way to put a single job in.
# These pin the step the product's own README stopped before.


async def test_a_group_with_a_queue_here_can_be_given_work(client):
    from worker_gui import localgroup

    g = _group("Studio")
    await client.post("/api/localgroup/join", json={"ticket": g.issue()})
    await client.post("/api/localgroup/serve", json={"on": True, "port": _free_port()})
    try:
        sent = (await client.post(
            "/api/localgroup/submit", json={"model": "t2v", "prompt": "a paper boat"}
        )).json()
        assert sent["ok"] is True and sent["job_id"]

        listed = (await client.post("/api/localgroup/jobs", json={})).json()
        assert listed["ok"] is True and listed["elsewhere"] is False
        assert [j["job_id"] for j in listed["jobs"]] == [sent["job_id"]]
        assert listed["jobs"][0]["prompt"] == "a paper boat"
        assert listed["jobs"][0]["state"] == "queued"
    finally:
        await localgroup._stop_serving()
        await client.aclose()


async def test_the_picker_offers_only_what_somebody_can_run(client):
    """A job for a model nobody has is never refused — `_take` simply never
    matches it — so it sits queued forever with nothing on screen saying why.
    Offering only what a registered member advertises is the fix that does not
    require inventing a rejection path."""
    from worker_gui import localgroup

    g = _group("Studio")
    await client.post("/api/localgroup/join", json={"ticket": g.issue()})
    await client.post("/api/localgroup/serve", json={"on": True, "port": _free_port()})
    try:
        empty = (await client.post("/api/localgroup/jobs", json={})).json()
        assert empty["servable"] == [] and empty["workers"] == 0

        held = next(iter(localgroup._held.values()))
        held.node._workers["rig-1"] = {
            "worker_name": "rig-1",
            "available_models": ["t2v", "i2v"],
            "seen": 0.0,
        }
        after = (await client.post("/api/localgroup/jobs", json={})).json()
        assert after["servable"] == ["i2v", "t2v"]
        assert after["workers"] == 1
    finally:
        await localgroup._stop_serving()
        await client.aclose()


async def test_a_queued_job_can_be_taken_back_and_a_running_one_cannot(client):
    """A running job is on somebody else's GPU and this node cannot interrupt
    it — the worker polls, it is not commanded. Saying "cancelled" would give
    the user a job the panel calls dead while a machine renders it for ten
    minutes and then reports a result nobody is waiting for."""
    from worker_gui import localgroup

    g = _group("Studio")
    await client.post("/api/localgroup/join", json={"ticket": g.issue()})
    await client.post("/api/localgroup/serve", json={"on": True, "port": _free_port()})
    try:
        first = (await client.post("/api/localgroup/submit", json={"model": "t2v"})).json()
        second = (await client.post("/api/localgroup/submit", json={"model": "t2v"})).json()

        gone = (await client.post(
            "/api/localgroup/cancel", json={"job_id": first["job_id"]}
        )).json()
        assert gone["ok"] is True

        held = next(iter(localgroup._held.values()))
        held.node.job(second["job_id"]).state = "running"
        refused = (await client.post(
            "/api/localgroup/cancel", json={"job_id": second["job_id"]}
        )).json()
        assert refused["ok"] is False

        listed = (await client.post("/api/localgroup/jobs", json={})).json()
        states = {j["job_id"]: j["state"] for j in listed["jobs"]}
        assert states[first["job_id"]] == "failed"
        assert states[second["job_id"]] == "running"
        # and it is out of the queue, not merely relabelled
        assert first["job_id"] not in held.node._queue
    finally:
        await localgroup._stop_serving()
        await client.aclose()


async def test_a_finished_artifact_comes_back_in_the_clear(client, tmp_path):
    """The node stores what it cannot read. Before this route the only way to
    collect a render was `group fetch` from a command line — encrypting the
    artifact (right) had removed the `curl` workaround (the only one there
    was), so the product went from "no submit UI but you can download" to
    neither."""
    from worker_agent.p2p.blobcrypt import blob_key, seal_bytes
    from worker_gui import localgroup

    payload = b"MP4 pretending to be a render" * 4096  # past one chunk
    g = _group("Studio")
    await client.post("/api/localgroup/join", json={"ticket": g.issue()})
    await client.post("/api/localgroup/serve", json={"on": True, "port": _free_port()})
    try:
        sent = (await client.post("/api/localgroup/submit", json={"model": "t2v"})).json()
        job_id = sent["job_id"]
        held = next(iter(localgroup._held.values()))
        node = held.node

        # Put a sealed artifact where a worker's upload would have left one.
        token = "a" * 32
        blob = node._blob_dir / job_id / "out.mp4"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"".join(seal_bytes(payload, blob_key(node.psk, token))))
        assert blob.read_bytes()[:8] == b"NALBLOB1"
        node._blobs[token] = (job_id, "rig-1", blob)

        job = node.job(job_id)
        job.state = "done"
        job.result = {"result_url": f"http://127.0.0.1:{held.port}/g/blob/{token}"}

        listed = (await client.post("/api/localgroup/jobs", json={})).json()
        assert listed["jobs"][0]["result_url"].endswith(token)

        got = await client.get(f"/api/localgroup/result/{job_id}")
        assert got.status_code == 200
        assert got.content == payload  # in the clear, and whole
        assert "attachment" in got.headers.get("content-disposition", "")
    finally:
        await localgroup._stop_serving()
        await client.aclose()


async def test_a_result_url_that_is_not_ours_is_refused(client):
    """The stored URL is reflected into an outbound request, so its last
    segment is checked rather than trusted."""
    from worker_gui import localgroup

    g = _group("Studio")
    await client.post("/api/localgroup/join", json={"ticket": g.issue()})
    await client.post("/api/localgroup/serve", json={"on": True, "port": _free_port()})
    try:
        sent = (await client.post("/api/localgroup/submit", json={"model": "t2v"})).json()
        job = next(iter(localgroup._held.values())).node.job(sent["job_id"])
        job.state = "done"
        job.result = {"result_url": "http://elsewhere.example/g/blob/../../etc/passwd"}
        got = await client.get(f"/api/localgroup/result/{sent['job_id']}")
        assert got.status_code == 400
    finally:
        await localgroup._stop_serving()
        await client.aclose()


async def test_submitting_with_no_queue_anywhere_says_what_to_do(client):
    """Not a traceback and not silence: the group is fine, nobody is holding
    it, and that is a thing the user fixes with one checkbox."""
    g = _group("Studio")
    await client.post("/api/localgroup/join", json={"ticket": g.issue()})
    sent = (await client.post("/api/localgroup/submit", json={"model": "t2v"})).json()
    await client.aclose()
    assert sent["ok"] is False
    assert "Hold this group" in sent["error"]


async def test_an_execute_only_member_is_told_why_it_cannot_submit(client):
    """`--submit-only`'s mirror image. Without the explicit refusal this reads
    as a broken group rather than the invite it was given."""
    from worker_agent.group import CAP_EXECUTE

    g = _group("Studio")
    await client.post(
        "/api/localgroup/join", json={"ticket": g.issue(caps=[CAP_EXECUTE])}
    )
    sent = (await client.post("/api/localgroup/submit", json={"model": "t2v"})).json()
    await client.aclose()
    assert sent["ok"] is False
    assert "submit" in sent["error"]


# -- how a group finds itself ----------------------------------------------
#
# The panel minted every group with `Discovery(profile="lan")`. So the
# rendezvous server, the relay and the whole answer to "my two machines are in
# different buildings" existed, were tested, and could only be reached by
# typing a CLI command into a product whose entire interface is this panel.


async def test_a_group_can_be_founded_to_meet_somewhere_that_is_not_the_lan(client):
    from worker_agent.group import verify

    created = (await client.post(
        "/api/localgroup/create",
        json={"name": "Studio", "discovery": "custom", "nodes": ["rv.example.com:47902"]},
    )).json()
    assert created["ok"] is True
    assert created["discovery"] == "custom"
    assert created["contacts_nal"] is False

    listed = (await client.get("/api/localgroup")).json()
    await client.aclose()
    entry = listed["groups"][0]
    assert entry["discovery"] == "custom"
    assert entry["rendezvous"] == ["rv.example.com:47902"]

    # And it is in the ticket, which is what actually matters: a member reads
    # its own copy, so a choice that lived only in this machine's store would
    # be a choice nobody else ever sees.
    from worker_agent.group_cli import active_memberships
    from worker_gui.localgroup import _store

    rec = active_memberships(_store())[0]
    assert verify(rec["ticket"]).discovery.nodes == ("rv.example.com:47902",)


async def test_a_relay_can_be_named_for_a_machine_that_cannot_be_dialled(client):
    from worker_agent.group import verify

    created = (await client.post(
        "/api/localgroup/create",
        json={"name": "Studio", "relays": ["relay.example.com:47903"]},
    )).json()
    assert created["ok"] is True
    # Still a LAN group: a relay is about reachability, not about discovery,
    # and conflating them would make every relay user announce to a server.
    assert created["discovery"] == "lan"

    from worker_agent.group_cli import active_memberships
    from worker_gui.localgroup import _store

    rec = active_memberships(_store())[0]
    await client.aclose()
    assert verify(rec["ticket"]).discovery.relays == ("relay.example.com:47903",)


async def test_a_meeting_point_with_no_address_is_refused_before_a_key_exists(client):
    """`Discovery` raises on this, and letting the raise escape would 500 the
    panel AFTER `Group.create` had already minted a founder key -- the group
    would exist, unusable, and the name would then be taken."""
    body = (await client.post(
        "/api/localgroup/create", json={"name": "Studio", "discovery": "custom"}
    )).json()
    listed = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert body["ok"] is False
    assert "at least one node" in body["error"]
    assert listed["founded"] == []


async def test_a_withdrawn_option_is_refused_with_the_reason_it_was_withdrawn(client):
    body = (await client.post(
        "/api/localgroup/create", json={"name": "Studio", "discovery": "dht"}
    )).json()
    await client.aclose()
    assert body["ok"] is False
    assert "never implemented" in body["error"]


async def test_choosing_nal_says_so_rather_than_leaving_the_user_to_infer_it(client):
    """The only option on this page that involves a NAL server. It is still
    unbilled and needs no account, but "no NAL server is involved" stops being
    true, and the panel has to be the thing that says so."""
    created = (await client.post(
        "/api/localgroup/create", json={"name": "Studio", "discovery": "nal"}
    )).json()
    await client.aclose()
    assert created["ok"] is True
    assert created["contacts_nal"] is True


async def test_blank_addresses_are_dropped_rather_than_signed_into_the_ticket(client):
    """A trailing comma in the form is not an instruction to look for a peer
    called "". The ticket is permanent, so anything it carries is permanent."""
    from worker_agent.group import verify

    created = (await client.post(
        "/api/localgroup/create",
        json={"name": "Studio", "discovery": "custom",
              "nodes": ["  rv.example.com:47902 ", "", "   "], "relays": [""]},
    )).json()
    assert created["ok"] is True

    from worker_agent.group_cli import active_memberships
    from worker_gui.localgroup import _store

    rec = active_memberships(_store())[0]
    await client.aclose()
    t = verify(rec["ticket"])
    assert t.discovery.nodes == ("rv.example.com:47902",)
    assert t.discovery.relays == ()


# -- taking an invite back --------------------------------------------------
#
# Revocation existed, was signed, spread peer to peer and was tested. It was
# also reachable only by typing `group revoke --jti <id>` -- and nothing in
# the product ever showed that id, so in practice the answer to "I sent that
# ticket to the wrong person" was to rotate the group and re-invite everyone.


async def test_an_invite_can_be_taken_back_from_the_panel(client):
    await client.post("/api/localgroup/create", json={"name": "Studio"})
    minted = (await client.post("/api/localgroup/invite", json={"days": 7})).json()

    listed = (await client.get("/api/localgroup")).json()
    invites = listed["groups"][0]["invites"]
    assert [i["jti"] for i in invites] == [minted["jti"]]
    assert invites[0]["state"] == "live"

    gone = (await client.post(
        "/api/localgroup/revoke", json={"jti": minted["jti"], "why": "sent to the wrong chat"}
    )).json()
    assert gone["ok"] is True
    assert minted["jti"] in gone["revoked"]

    after = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert after["groups"][0]["invites"][0]["state"] == "revoked"


async def test_a_revoked_ticket_stops_being_accepted(client):
    """The list in the panel is a display; this is the part that bites. A
    revocation the transport does not honour is decoration."""
    from worker_agent.group_cli import _known_revocations
    from worker_agent.revocation import RevocationList

    await client.post("/api/localgroup/create", json={"name": "Studio"})
    minted = (await client.post("/api/localgroup/invite", json={"days": 7})).json()
    await client.post("/api/localgroup/revoke", json={"jti": minted["jti"]})
    await client.aclose()

    from worker_agent.group import verify

    t = verify(minted["ticket"])
    known = RevocationList(t.gid, _known_revocations(t.gid))
    assert known.check(t) is not None


async def test_the_founder_key_is_what_revokes_so_a_plain_member_cannot(client):
    """A member holds a ticket, not the group. Its panel has nothing to sign
    a revocation with, and saying so beats a 500 from a missing secret."""
    g = _group("Studio")
    await client.post("/api/localgroup/join", json={"ticket": g.issue()})
    body = (await client.post("/api/localgroup/revoke", json={"jti": "whatever"})).json()

    listed = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert body["ok"] is False
    assert "did not found" in body["error"]
    # ...and it is not offered a list of invites it could not act on either.
    assert listed["groups"][0]["invites"] == []


async def test_revoking_nothing_in_particular_is_refused(client):
    """`revoke()` with no predicate would sign a record that covers no ticket
    at all, which reads in the list as "I took it back" while changing
    nothing."""
    await client.post("/api/localgroup/create", json={"name": "Studio"})
    body = (await client.post("/api/localgroup/revoke", json={})).json()
    await client.aclose()
    assert body["ok"] is False


async def test_taking_everything_back_catches_tickets_issued_before_it(client):
    """The rotation case, and the only one that works on a ticket whose id was
    never written down."""
    created_gid = (await client.post(
        "/api/localgroup/create", json={"name": "Studio"}
    )).json()["gid"]
    old = (await client.post("/api/localgroup/invite", json={"days": 7})).json()

    done = (await client.post(
        "/api/localgroup/revoke", json={"everything_before_now": True}
    )).json()
    assert done["ok"] is True

    # A ticket minted AFTER the cutoff is deliberately not caught -- otherwise
    # a rotation would revoke the replacement it exists to let you issue.
    fresh = (await client.post("/api/localgroup/invite", json={"days": 7})).json()
    listed = (await client.get("/api/localgroup")).json()
    await client.aclose()
    states = {i["jti"]: i["state"] for i in listed["groups"][0]["invites"]}
    assert states[old["jti"]] == "revoked"
    assert states[fresh["jti"]] == "live"

    # And that is the transport's verdict, not just the panel's. The cutoff is
    # written `now + 1` (a `<` comparison would otherwise miss the same second
    # it is meant to catch), so a replacement minted in that same second is
    # issued INSIDE the revoked window and joins nothing, for a reason nothing
    # displays. `mint_ticket` stamps past the cutoff to remove the case.
    from worker_agent.group import verify
    from worker_agent.group_cli import _known_revocations
    from worker_agent.revocation import RevocationList

    known = RevocationList(verify(fresh["ticket"]).gid, _known_revocations(created_gid))
    assert known.check(verify(fresh["ticket"])) is None
    assert known.check(verify(old["ticket"])) is not None


async def test_the_ticket_itself_is_never_written_to_disk(client):
    """It carries the group PSK. A file listing every credential ever issued
    would be a worse leak than the one revocation protects against."""
    import json as _json

    from worker_agent.group_cli import GROUPS_FILE

    await client.post("/api/localgroup/create", json={"name": "Studio"})
    minted = (await client.post("/api/localgroup/invite", json={"days": 7})).json()
    await client.aclose()

    raw = _json.loads(GROUPS_FILE.read_text(encoding="utf-8"))
    assert minted["ticket"] not in _json.dumps(raw)
    assert minted["jti"] in _json.dumps(raw)


async def test_the_panel_and_the_command_line_share_one_record(client):
    """Two lists of what was handed out would disagree the first time somebody
    used both, and the disagreement is invisible until a revocation is needed."""
    from worker_agent.group_cli import issued_for

    created = (await client.post("/api/localgroup/create", json={"name": "Studio"})).json()
    minted = (await client.post("/api/localgroup/invite", json={"days": 7})).json()
    await client.aclose()

    assert [e["jti"] for e in issued_for(created["gid"])] == [minted["jti"]]


async def test_the_panel_and_the_command_line_reach_the_same_verdict(client):
    """They shared the record but judged it separately, and had already
    diverged: after `revoke --subject laptop-7` the panel greyed both tickets
    out while `group issued` still showed them with hours left. A founder who
    took a ticket back and then checked from the terminal was told it was fine.

    The unlabelled ticket is in here on purpose -- a missing "is there a label
    at all" guard makes the first revocation by name swallow every ticket that
    never had one."""
    from worker_agent.group_cli import judge_issued

    created = (await client.post("/api/localgroup/create", json={"name": "Studio"})).json()
    named = [
        (await client.post("/api/localgroup/invite", json={"subject": "laptop-7"})).json()
        for _ in range(2)
    ]
    plain = (await client.post("/api/localgroup/invite", json={})).json()
    await client.post("/api/localgroup/revoke", json={"subject": "laptop-7"})
    listed = (await client.get("/api/localgroup")).json()["groups"][0]["invites"]
    await client.aclose()

    from_cli = {e["jti"]: e["state"] for e in judge_issued(created["gid"])}
    from_panel = {e["jti"]: e["state"] for e in listed}
    assert from_cli == from_panel
    assert [from_cli[t["jti"]] for t in named] == ["revoked", "revoked"]
    assert from_cli[plain["jti"]] == "live"


# -- asking Windows for permission -----------------------------------------
#
# `ensure_rules` printing the exact command is honest and is also where a
# consumer stops: opening an Administrator PowerShell is not a step somebody
# who downloaded a .zip takes, and the entire feature is behind it.


def test_asking_for_permission_on_a_machine_that_already_has_it_just_does_it(monkeypatch):
    """An elevated panel has nothing to ask. Raising a consent dialog anyway
    would train people to click through them."""
    from worker_agent.p2p import firewall

    asked = []
    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "is_admin", lambda: True)
    monkeypatch.setattr(firewall, "rules_present", lambda t, u: {"tcp": False, "udp": False})
    monkeypatch.setattr(firewall, "_run_ps", lambda script, timeout=20.0: (
        asked.append(script) or (0, "created")
    ))
    ok, msg = firewall.request_elevation(47900, 47901)
    assert ok is True
    assert "opened TCP 47900" in msg
    assert all("RunAs" not in script for script in asked)


def test_a_declined_prompt_is_a_decline_and_not_a_failure(monkeypatch):
    """Saying no is a normal answer. Reporting it as an error would send
    somebody debugging a firewall that is behaving exactly as asked."""
    from worker_agent.p2p import firewall

    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "is_admin", lambda: False)
    monkeypatch.setattr(
        firewall, "_run_ps", lambda script, timeout=20.0: (0, "declined:The operation was cancelled")
    )
    ok, msg = firewall.request_elevation(47900, 47901)
    assert ok is False
    assert "not given" in msg
    assert "Nothing else changed" in msg


def test_permission_granted_is_believed_only_if_the_rules_appear(monkeypatch):
    """The elevated child writes to its own hidden console, so its exit code
    never reaches us. The rules themselves are the only evidence."""
    from worker_agent.p2p import firewall

    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "is_admin", lambda: False)
    monkeypatch.setattr(firewall, "_run_ps", lambda script, timeout=20.0: (0, "elevated"))

    monkeypatch.setattr(firewall, "rules_present", lambda t, u: {"tcp": True, "udp": True})
    assert firewall.request_elevation(47900, 47901)[0] is True

    monkeypatch.setattr(firewall, "rules_present", lambda t, u: {"tcp": True, "udp": False})
    ok, msg = firewall.request_elevation(47900, 47901)
    assert ok is False
    assert "did not appear" in msg


def test_the_prompt_runs_this_interpreter_and_not_whatever_python_is_on_path(monkeypatch):
    """A packaged worker's Python is inside the install folder. Elevating
    `python` would find a different one, or none, and the rules would be made
    for the wrong port or not at all."""
    import sys

    from worker_agent.p2p import firewall

    seen = []
    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "is_admin", lambda: False)
    monkeypatch.setattr(firewall, "_run_ps", lambda script, timeout=20.0: (
        seen.append(script) or (0, "declined:no")
    ))
    firewall.request_elevation(47900, 47901)
    assert sys.executable in seen[0]
    assert "'47900','47901'" in seen[0]
    assert "-Verb RunAs" in seen[0]


def test_the_elevated_child_cannot_be_given_somebody_elses_worker_agent(monkeypatch):
    """`-m worker_agent` reads the working directory, and the shipped launcher
    also exports PYTHONPATH at the unzipped folder -- both user-writable. Drop
    a `worker_agent/` beside the panel, wait for the firewall button, and the
    consent dialog names the real python.exe while the code that runs as
    Administrator is yours. `-I` plus an absolute path is the answer, and the
    arguments have to stay space-free: `-ArgumentList` joins on spaces, and a
    `-c` payload reached the child in pieces and died on `import` alone."""
    from pathlib import Path

    from worker_agent.p2p import firewall

    seen = []
    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "is_admin", lambda: False)
    monkeypatch.setattr(firewall, "_run_ps", lambda script, timeout=20.0: (
        seen.append(script) or (0, "declined:no")
    ))
    firewall.request_elevation(47900, 47901)

    entry = Path(firewall.__file__).resolve().with_name("_elevate.py")
    assert entry.exists(), "the entry point the elevated child runs must ship"
    assert f"'-I','{entry}'" in seen[0]
    assert "-m worker_agent" not in seen[0]
    assert "-WorkingDirectory" in seen[0]
    # And the same for the line a person is told to paste into an admin shell.
    pasted = firewall.elevated_command(47900, 47901)
    assert str(entry) in pasted
    assert "-m worker_agent" not in pasted


async def test_the_panel_does_not_raise_a_consent_dialog_unless_asked(client):
    """The first press must not summon UAC: a button that does that unbidden
    is indistinguishable from something you would not want running.

    The gate this pins is `is_admin()`-driven, not Windows-specific code, so
    the test fakes `ensure_rules`/`request_elevation` to run it on any OS. But
    the route also calls the real `is_admin()` to decide whether the first
    press needs a second one, and that function is real on Linux too --
    `geteuid() == 0`. A GitLab CI job runs as root in its container, so on the
    shared Linux runner the ambient answer is "yes, admin", the gate never
    opens, and `request_elevation` is silently never called: the elevate leg
    of this test is only exercising a real "not admin" account by accident,
    on whoever's Windows machine happens to run it unelevated. Faking
    `is_admin` too makes the scenario -- not elevated, needs to ask -- true on
    purpose instead of true by coincidence of who runs the suite where."""
    from worker_agent.p2p import firewall

    calls = []

    def _plain(tcp, udp):
        calls.append(("plain", tcp, udp))
        return False, "not elevated"

    def _elevated(tcp, udp, timeout=120.0):
        calls.append(("elevated", tcp, udp))
        return True, "opened"

    firewall_ensure = firewall.ensure_rules
    firewall_request = firewall.request_elevation
    firewall_is_admin = firewall.is_admin
    firewall.ensure_rules = _plain
    firewall.request_elevation = _elevated
    firewall.is_admin = lambda: False
    try:
        await client.post("/api/localgroup/firewall", json={})
        await client.post("/api/localgroup/firewall", json={"elevate": True})
    finally:
        firewall.ensure_rules = firewall_ensure
        firewall.request_elevation = firewall_request
        firewall.is_admin = firewall_is_admin
        await client.aclose()

    assert [c[0] for c in calls] == ["plain", "elevated"]


# -- naming who an invite is for -------------------------------------------


async def test_an_invite_can_carry_the_name_of_the_machine_it_is_for(client):
    from worker_agent.group import verify

    await client.post("/api/localgroup/create", json={"name": "Studio"})
    minted = (await client.post(
        "/api/localgroup/invite", json={"days": 7, "subject": "laptop-7"}
    )).json()

    listed = (await client.get("/api/localgroup")).json()
    await client.aclose()
    assert verify(minted["ticket"]).subject == "laptop-7"
    assert listed["groups"][0]["invites"][0]["subject"] == "laptop-7"


async def test_everything_sent_to_one_name_can_be_taken_back_at_once(client):
    """The case a ticket id cannot answer: a machine is lost, and every ticket
    ever issued to it should stop working — including the ones the founder has
    forgotten about."""
    from worker_agent.group import verify
    from worker_agent.group_cli import _known_revocations
    from worker_agent.revocation import RevocationList

    created = (await client.post("/api/localgroup/create", json={"name": "Studio"})).json()
    a = (await client.post(
        "/api/localgroup/invite", json={"days": 7, "subject": "laptop-7"}
    )).json()
    b = (await client.post(
        "/api/localgroup/invite", json={"days": 7, "subject": "laptop-7"}
    )).json()
    other = (await client.post(
        "/api/localgroup/invite", json={"days": 7, "subject": "desk-1"}
    )).json()

    done = (await client.post(
        "/api/localgroup/revoke", json={"subject": "laptop-7", "why": "stolen"}
    )).json()
    assert done["ok"] is True

    listed = (await client.get("/api/localgroup")).json()
    await client.aclose()
    states = {i["jti"]: i["state"] for i in listed["groups"][0]["invites"]}
    assert states[a["jti"]] == "revoked"
    assert states[b["jti"]] == "revoked"
    assert states[other["jti"]] == "live"

    # And the transport agrees, which is the half that actually stops anybody.
    known = RevocationList(created["gid"], _known_revocations(created["gid"]))
    assert known.check(verify(a["ticket"])) is not None
    assert known.check(verify(other["ticket"])) is None


async def test_an_unnamed_invite_is_not_swept_up_by_a_name(client):
    """`""` is not a name. Treating it as one would make every unlabelled
    ticket vanish the first time somebody revoked a label."""
    await client.post("/api/localgroup/create", json={"name": "Studio"})
    plain = (await client.post("/api/localgroup/invite", json={"days": 7})).json()
    await client.post("/api/localgroup/revoke", json={"subject": "laptop-7"})

    listed = (await client.get("/api/localgroup")).json()
    await client.aclose()
    states = {i["jti"]: i["state"] for i in listed["groups"][0]["invites"]}
    assert states[plain["jti"]] == "live"


# -- one stamp rule, and a cutoff nobody can outrun -------------------------
#
# `mint_ticket` clears a rotation it just made. The founder's OWN membership
# ticket is minted somewhere else entirely -- `active_memberships` synthesises
# it from the founder key, because `create` writes no membership record -- and
# skipped that rule, so the founder's node ran on a ticket its own members
# refused.


async def test_the_founders_own_node_is_not_running_on_a_revoked_ticket(client):
    """Every member checks the node's ticket against the revocations it holds.
    A founder who rotates and then serves was handing out a ticket dated inside
    the second it had just taken back, and every member said so: "is running on
    a revoked ticket"."""
    from worker_agent.group import verify
    from worker_agent.group_cli import _known_revocations, active_memberships
    from worker_agent.revocation import RevocationList
    from worker_gui.localgroup import _store

    created = (await client.post("/api/localgroup/create", json={"name": "Studio"})).json()
    await client.post("/api/localgroup/revoke", json={"everything_before_now": True})
    await client.aclose()

    rec = active_memberships(_store())[0]
    t = verify(rec["ticket"], expected_gid=created["gid"])
    known = RevocationList(created["gid"], _known_revocations(created["gid"]))
    assert known.check(t) is None, "the founder's own node ticket was born revoked"


async def test_a_ticket_no_peer_will_accept_says_so_in_the_reply(client):
    """A cutoff dated in the future -- a restored founder key on a machine with
    a bad clock, a rolled-back VM -- is signed, valid, and merged by everybody.
    Tickets minted under it are refused everywhere. The panel used to hand one
    over as an ordinary success; the founder found out when the other machine
    failed to join."""
    import time

    from worker_agent.group import Discovery, Group
    from worker_agent.group_cli import _known_revocations, _remember_revocations
    from worker_gui.localgroup import _founded, _store

    created = (await client.post("/api/localgroup/create", json={"name": "Studio"})).json()
    name, rec = _founded(_store(), created["gid"])
    g = Group.from_secret(
        name, rec["secret"], Discovery.from_json(rec.get("discovery")), psk=rec.get("psk")
    )
    record = g.revoke(before=int(time.time()) + 30 * 86400, why="clock was wrong")
    _remember_revocations(created["gid"], [*_known_revocations(created["gid"]), record])

    body = (await client.post("/api/localgroup/invite", json={})).json()
    await client.aclose()

    assert body["ok"] is True
    assert "in the future" in body["warning"]
    assert "clock" in body["warning"]


async def test_an_ordinary_invite_carries_no_warning(client):
    """The warning has to be absent in the normal case or the panel learns to
    ignore it."""
    await client.post("/api/localgroup/create", json={"name": "Studio"})
    body = (await client.post("/api/localgroup/invite", json={})).json()
    await client.aclose()
    assert body["warning"] == ""


def test_expired_means_what_the_node_means_by_expired(tmp_path, monkeypatch):
    """`group.verify` accepts a ticket for CLOCK_SKEW past its expiry. Judging
    it expired the second the clock passes `exp` made both the panel and the
    terminal say "expired" about a ticket that still worked."""
    import time

    from worker_agent import group_cli
    from worker_agent.group import CLOCK_SKEW, Discovery, Group

    monkeypatch.setattr(group_cli, "GROUPS_FILE", tmp_path / "groups.json")
    g = Group.create("Studio", Discovery(profile="lan"))
    now = int(time.time())
    group_cli.remember_issued(
        g.gid, jti="inside", caps=["execute"], until=now - CLOCK_SKEW + 60, at=now - 9999
    )
    group_cli.remember_issued(
        g.gid, jti="outside", caps=["execute"], until=now - CLOCK_SKEW - 60, at=now - 9999
    )
    states = {e["jti"]: e["state"] for e in group_cli.judge_issued(g.gid)}
    assert states["inside"] == "live"
    assert states["outside"] == "expired"


# -- the firewall rules name their port ------------------------------------


def test_the_rules_asked_about_are_the_rules_for_this_port(monkeypatch):
    """`rules_present` took two ports and used neither. Serving a second group
    asked to open 47901, saw the 47900 rule, and answered "already in place" --
    so the panel showed a tick over a port the firewall was still blocking."""
    from worker_agent.p2p import firewall

    seen = []
    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(
        firewall, "_run_ps", lambda script, timeout=20.0: (seen.append(script) or (0, "tcp=True"))
    )
    firewall.rules_present(47901, 47902)
    assert "47901" in seen[0]
    assert "47902" in seen[0]


def test_opening_a_second_port_does_not_close_the_first(monkeypatch):
    """A machine serving two groups holds two queues on two ports at once.
    Sweeping "our" old rule away here would cut a live group off mid-session,
    so only the rule for this exact port is touched."""
    from worker_agent.p2p import firewall

    seen = []
    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "is_admin", lambda: True)
    monkeypatch.setattr(firewall, "rules_present", lambda t, u: {"tcp": False, "udp": False})
    monkeypatch.setattr(
        firewall, "_run_ps", lambda script, timeout=20.0: (seen.append(script) or (0, "created"))
    )
    firewall.ensure_rules(47901, 47902)
    removals = [ln for ln in seen[0].split("; ") if ln.startswith("Remove-NetFirewallRule")]
    assert len(removals) == 2
    assert all("47901" in ln or "47902" in ln for ln in removals)


def test_a_path_with_an_apostrophe_in_it_still_produces_a_command(monkeypatch):
    """C:/Users/O'Brien is a legal Windows account. Unescaped, the quote ends
    the PowerShell string early, the command does not parse, and the user is
    told "could not ask for permission" with nowhere to go."""
    from worker_agent.p2p import firewall

    seen = []
    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "is_admin", lambda: False)
    monkeypatch.setattr(firewall.sys, "executable", "C:/Users/O'Brien/py/python.exe")
    monkeypatch.setattr(
        firewall, "_run_ps", lambda script, timeout=20.0: (seen.append(script) or (0, "declined:no"))
    )
    firewall.request_elevation(47900, 47901)
    assert "O''Brien" in seen[0]
    body = seen[0].split("-FilePath ", 1)[1]
    assert body.startswith("'C:/Users/O''Brien/py/python.exe'")


def test_an_unanswered_dialog_is_not_reported_as_a_failure(monkeypatch):
    """Killing powershell.exe does not take the dialog away -- the elevated
    child belongs to the AppInfo service. Saying "it failed" about a prompt the
    user can still answer sends them looking for a problem that is on screen."""
    from worker_agent.p2p import firewall

    monkeypatch.setattr(firewall, "is_windows", lambda: True)
    monkeypatch.setattr(firewall, "is_admin", lambda: False)
    monkeypatch.setattr(
        firewall, "_run_ps", lambda script, timeout=20.0: (firewall.TIMED_OUT, "timed out")
    )
    ok, msg = firewall.request_elevation(47900, 47901)
    assert ok is False
    assert "not answered" in msg


async def test_pressing_the_button_again_does_not_stack_consent_dialogs(client):
    """The button only disables itself on success, so a slow answer used to
    queue up one UAC dialog per press, each holding a thread for the timeout."""
    import asyncio
    import threading

    from worker_agent.p2p import firewall

    started = asyncio.Event()
    release = threading.Event()
    calls = []
    loop = asyncio.get_running_loop()

    def _slow(tcp, udp, timeout=90.0):
        # Runs on a thread-pool worker. `Event.set` is not thread-safe, so the
        # wake-up goes back through the loop; a bare `started.set()` here left
        # the awaiting test hanging until the suite timed out.
        calls.append((tcp, udp))
        loop.call_soon_threadsafe(started.set)
        release.wait(10)
        return True, "opened"

    originals = (firewall.ensure_rules, firewall.request_elevation, firewall.is_admin)
    firewall.ensure_rules = lambda t, u: (False, "not elevated")
    firewall.is_admin = lambda: False
    firewall.request_elevation = _slow
    try:
        # The server only honours `elevate` after a check has reported the
        # rules missing, so the flow starts where a user's would.
        await client.post("/api/localgroup/firewall", json={})
        first = asyncio.create_task(
            client.post("/api/localgroup/firewall", json={"elevate": True})
        )
        await started.wait()
        second = await client.post("/api/localgroup/firewall", json={"elevate": True})
        release.set()
        await first
    finally:
        firewall.ensure_rules, firewall.request_elevation, firewall.is_admin = originals
        await client.aclose()

    assert len(calls) == 1
    assert "already asking" in second.json()["message"]


async def test_a_single_request_cannot_summon_the_consent_dialog(client):
    """The "dialog only on the second press" rule was one line of JavaScript
    deciding whether to send `elevate: true`. Anything that reaches the route
    skipped it. The first press is a real check, so its answer can be a real
    prerequisite -- held by the server."""
    from worker_agent.p2p import firewall

    calls = []

    def _elevated(tcp, udp, timeout=90.0):
        calls.append((tcp, udp))
        return True, "opened"

    original = firewall.request_elevation
    firewall.request_elevation = _elevated
    try:
        refused = await client.post("/api/localgroup/firewall", json={"elevate": True})
    finally:
        firewall.request_elevation = original
        await client.aclose()

    assert calls == []
    assert refused.json()["ok"] is False
    assert "Check the firewall first" in refused.json()["message"]


async def test_a_check_that_reported_missing_rules_authorises_the_dialog(client):
    """And the legitimate flow still works: press once, be told the rules are
    missing and that Administrator is needed, press again."""
    from worker_agent.p2p import firewall

    calls = []
    originals = (firewall.ensure_rules, firewall.request_elevation, firewall.is_admin)
    firewall.ensure_rules = lambda t, u: (False, "not elevated")
    firewall.is_admin = lambda: False
    firewall.request_elevation = lambda t, u, timeout=90.0: (calls.append((t, u)) or (True, "opened"))
    try:
        first = await client.post("/api/localgroup/firewall", json={})
        second = await client.post("/api/localgroup/firewall", json={"elevate": True})
    finally:
        firewall.ensure_rules, firewall.request_elevation, firewall.is_admin = originals
        await client.aclose()

    assert first.json()["needs_admin"] is True
    assert len(calls) == 1
    assert second.json()["ok"] is True


async def test_a_port_a_process_cannot_bind_is_refused_before_anything_believes_it(client):
    """`_held[gid]` is written before the bind is confirmed, so an unchecked
    number became this group's port for everything downstream: the doctor
    reported on it, and pressing "Open the firewall" raised a consent dialog to
    make a rule for a port that cannot exist."""
    await client.post("/api/localgroup/create", json={"name": "Studio"})
    low = await client.post("/api/localgroup/serve", json={"on": True, "port": 80})
    high = await client.post("/api/localgroup/serve", json={"on": True, "port": 99999})
    await client.aclose()

    assert low.json()["ok"] is False
    assert "not a port" in low.json()["error"]
    # Out of range for a port at all: refused by the model, before the handler.
    assert high.status_code == 422
