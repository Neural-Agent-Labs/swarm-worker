"""A queue that survives the machine holding it being restarted.

The node kept everything in memory, so closing the panel — or a Windows
update, or someone's cat and a power cable — lost every queued job. Nothing
reported it either: the submitter saw its jobs stop moving and had no way to
tell that from a worker being slow.

The subtle case is the job that was *running*. Requeueing it on start
duplicates a render that may be nearly done; trusting the old claim forever
strands it if the worker is gone. Neither is a guess worth making at startup,
so the claim clock restarts and the stale-claim reaper — which exists already —
decides within CLAIM_STALE.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager

import httpx
import pytest

from worker_agent.group import Discovery, Group
from worker_agent.p2p.beacon import StaticOnly
from worker_agent.p2p.client import GroupTransport
from worker_agent.p2p.node import CLAIM_STALE, MAX_FINISHED, GroupNode

ENDPOINT = "http://test"


def _group(name: str = "Studio") -> Group:
    return Group.create(name, Discovery(profile="lan"))


@pytest.fixture
def state(tmp_path):
    return tmp_path / "group-queue.json"


@contextmanager
def _without_saving(node: GroupNode):
    """Fill a queue without writing the whole of it to disk for every job.

    Two tests below need several hundred jobs to START from; writing each one
    out took them four and a half minutes on Windows. What they assert happens
    after this block, with saving back on.
    """
    node._persist = lambda: None
    try:
        yield
    finally:
        del node._persist


# -- the basic promise ------------------------------------------------------


def test_queued_work_comes_back(state):
    g = _group()
    first = GroupNode(g.issue(), state_file=state)
    a = first.submit_local("t2v", "wan2gp", {"prompt": "a cat"})
    b = first.submit_local("t2v", "wan2gp", {"prompt": "a dog"})

    second = GroupNode(g.issue(), state_file=state)
    assert {j.job_id for j in second.jobs()} == {a, b}
    assert second.job(a).params == {"prompt": "a cat"}


def test_the_queue_keeps_its_order(state):
    g = _group()
    first = GroupNode(g.issue(), state_file=state)
    ids = [first.submit_local("t2v", "wan2gp", {"n": i}) for i in range(5)]

    second = GroupNode(g.issue(), state_file=state)
    assert list(second._queue) == ids


def test_a_finished_job_is_still_there_to_ask_about(state):
    """The submitter's `group status` has to keep working across a restart —
    otherwise a completed render looks like a lost one."""
    g = _group()
    first = GroupNode(g.issue(), state_file=state)
    job_id = first.submit_local("t2v", "wan2gp", {})
    first._jobs[job_id].state = "done"
    first._jobs[job_id].result = {"result_url": "http://peer/g/blob/tok"}
    first._persist()

    second = GroupNode(g.issue(), state_file=state)
    assert second.job(job_id).state == "done"
    assert second.job(job_id).result["result_url"].endswith("/tok")


def test_without_a_state_file_nothing_is_written(tmp_path):
    """Memory-only is still the default: tests and short probes should not
    leave a queue behind, and two nodes in one process must not share one."""
    g = _group()
    node = GroupNode(g.issue())
    node.submit_local("t2v", "wan2gp", {})
    assert not list(tmp_path.iterdir())


# -- the running job --------------------------------------------------------


def test_a_running_job_is_not_requeued_on_the_spot(state):
    """Its worker may be thirty minutes into a render."""
    g = _group()
    first = GroupNode(g.issue(), state_file=state)
    job_id = first.submit_local("t2v", "wan2gp", {})
    first._jobs[job_id].state = "running"
    first._jobs[job_id].claimed_by = "worker-1"
    first._jobs[job_id].claimed_at = time.time()
    first._queue.clear()
    first._persist()

    second = GroupNode(g.issue(), state_file=state)
    assert second.job(job_id).state == "running"
    assert list(second._queue) == []


def test_a_running_job_whose_worker_never_comes_back_is_requeued(state):
    """The other half: the claim clock restarts, so the reaper gets the answer
    within CLAIM_STALE instead of the job being stranded forever."""
    g = _group()
    first = GroupNode(g.issue(), state_file=state)
    job_id = first.submit_local("t2v", "wan2gp", {})
    first._jobs[job_id].state = "running"
    first._jobs[job_id].claimed_by = "worker-1"
    first._jobs[job_id].claimed_at = time.time()
    first._queue.clear()
    first._persist()

    second = GroupNode(g.issue(), state_file=state)
    second._jobs[job_id].claimed_at = time.time() - CLAIM_STALE - 1
    second._reap_stale_claims()
    assert second.job(job_id).state == "queued"
    assert list(second._queue) == [job_id]


def test_the_stale_claim_sweep_survives_a_node_that_has_done_a_lot_of_work(state):
    """`_persist` prunes the dict the sweep is walking.

    `_reap_stale_claims` iterated `self._jobs.values()` and called `_persist()`
    inside the loop; `_persist` calls `_forget_old_results`, which pops from
    `self._jobs` once there are more than `MAX_FINISHED` finished ones. So on
    any node that had done a few hundred jobs, the first requeue raised
    `RuntimeError: dictionary changed size during iteration` out of whichever
    `poll` happened to run the sweep -- and then out of every poll after it,
    for as long as the condition held.

    Only a node with a state file reaches it, which is every node the CLI or
    the panel starts. The single-job test above cannot see it: with one job
    there is nothing to prune.

    Two stale jobs, so the loop has to continue past its first `_persist` --
    with one it would raise on an iteration nobody looks at again.
    """
    g = _group()
    node = GroupNode(g.issue(), state_file=state)
    # Submit everything FIRST, mark states after. `submit_local` persists, and
    # persisting prunes -- so marking as we went left exactly `MAX_FINISHED`
    # behind and the sweep had nothing to trip over. The setup was quietly
    # doing the thing the test exists to catch.
    with _without_saving(node):
        finished_ids = [node.submit_local("t2v", "wan2gp", {}) for _ in range(MAX_FINISHED + 5)]
        stale = [node.submit_local("t2v", "wan2gp", {}) for _ in range(2)]
    for job_id in finished_ids:
        node._jobs[job_id].state = "done"
    for job_id in stale:
        node._jobs[job_id].state = "running"
        node._jobs[job_id].claimed_by = "worker-1"
        node._jobs[job_id].claimed_at = time.time() - CLAIM_STALE - 1
    node._queue.clear()
    assert len([j for j in node._jobs.values() if j.state == "done"]) > MAX_FINISHED, (
        "the setup pruned before the sweep ran -- there is nothing here to catch"
    )

    node._reap_stale_claims()

    assert all(node.job(j).state == "queued" for j in stale)
    assert sorted(node._queue) == sorted(stale)
    # And the pruning still happened -- the sweep did not simply stop writing.
    finished = [j for j in node._jobs.values() if j.state in ("done", "failed")]
    assert len(finished) == MAX_FINISHED


def test_the_restored_claim_is_dated_now_not_then(state):
    """If the stored timestamp were trusted, a node down for an hour would
    requeue every running job the instant it came back."""
    g = _group()
    first = GroupNode(g.issue(), state_file=state)
    job_id = first.submit_local("t2v", "wan2gp", {})
    first._jobs[job_id].state = "running"
    first._jobs[job_id].claimed_at = time.time() - 10_000
    first._persist()

    second = GroupNode(g.issue(), state_file=state)
    assert time.time() - second.job(job_id).claimed_at < 5


# -- refusing to load the wrong thing ---------------------------------------


def test_a_queue_from_another_group_is_not_served(state):
    """The machine left one group and joined another. Someone else's queue is
    not ours to hold."""
    a, b = _group("A"), _group("B")
    GroupNode(a.issue(), state_file=state).submit_local("t2v", "wan2gp", {})
    fresh = GroupNode(b.issue(), state_file=state)
    assert fresh.jobs() == []


def test_a_corrupt_file_does_not_stop_the_node_coming_up(state):
    """Losing the queue is what a node without persistence does every restart.
    Refusing to start is strictly worse."""
    state.write_text("{ this is not json", encoding="utf-8")
    node = GroupNode(_group().issue(), state_file=state)
    assert node.jobs() == []


def test_an_unrecognised_field_in_an_old_file_is_dropped_not_fatal(state):
    g = _group()
    node = GroupNode(g.issue(), state_file=state)
    job_id = node.submit_local("t2v", "wan2gp", {})
    data = json.loads(state.read_text(encoding="utf-8"))
    data["jobs"][0]["a_field_from_the_future"] = 1
    state.write_text(json.dumps(data), encoding="utf-8")

    second = GroupNode(g.issue(), state_file=state)
    assert [j.job_id for j in second.jobs()] == [job_id]


def test_a_save_interrupted_mid_write_leaves_the_previous_queue(state, monkeypatch):
    """The write goes beside the file and is renamed over it, so a node killed
    part-way through leaves the last good queue rather than a truncated one.

    The earlier version of this test wrote a `.tmp` by hand and asserted the
    state file was untouched — which passes just as well against a `_persist`
    with no atomicity at all, because nothing in it ever called `_persist`.
    """
    import worker_agent.secretfile as secretfile

    g = _group()
    node = GroupNode(g.issue(), state_file=state)
    node.submit_local("t2v", "wan2gp", {"prompt": "the one that survives"})
    good = state.read_text(encoding="utf-8")

    def die(*_a, **_k):
        raise OSError("killed mid-write")

    monkeypatch.setattr(secretfile.os, "replace", die)
    node.submit_local("t2v", "wan2gp", {"prompt": "the one that is lost"})

    assert state.read_text(encoding="utf-8") == good
    monkeypatch.undo()
    reborn = GroupNode(g.issue(), state_file=state)
    assert [j.params["prompt"] for j in reborn.jobs()] == ["the one that survives"]


def test_a_queue_pointing_outside_the_blob_directory_is_not_honoured(state, tmp_path):
    """The queue file names filesystem destinations, and `PUT /g/blob/{token}`
    writes to one without authenticating anybody. On a shared machine that is
    an arbitrary-file-write for whoever can edit the file — so the destination
    is checked on the way back in, not trusted because it was on disk."""
    g = _group()
    node = GroupNode(g.issue(), blob_dir=tmp_path / "blobs", state_file=state)
    node.submit_local("t2v", "wan2gp", {})

    data = json.loads(state.read_text(encoding="utf-8"))
    data["blobs"] = {"tok": ["j", "w", str(tmp_path / "elsewhere" / "startup.bat")]}
    state.write_text(json.dumps(data), encoding="utf-8")

    reborn = GroupNode(g.issue(), blob_dir=tmp_path / "blobs", state_file=state)
    assert "tok" not in reborn._blobs


def test_a_destination_inside_the_blob_directory_still_comes_back(state, tmp_path):
    g = _group()
    blobs = tmp_path / "blobs"
    node = GroupNode(g.issue(), blob_dir=blobs, state_file=state)
    node.submit_local("t2v", "wan2gp", {})

    data = json.loads(state.read_text(encoding="utf-8"))
    data["blobs"] = {"tok": ["j", "w", str(blobs / "job" / "out.mp4")]}
    state.write_text(json.dumps(data), encoding="utf-8")

    reborn = GroupNode(g.issue(), blob_dir=blobs, state_file=state)
    assert "tok" in reborn._blobs


def test_finished_jobs_do_not_pile_up_forever(state):
    """Every save re-serialises the whole dict, so keeping a month of history
    made saving cost more the longer the node had been useful."""
    from worker_agent.p2p.node import MAX_FINISHED

    g = _group()
    node = GroupNode(g.issue(), state_file=state)
    with _without_saving(node):
        for i in range(MAX_FINISHED + 40):
            job_id = node.submit_local("t2v", "wan2gp", {"n": i})
            node._jobs[job_id].state = "done"
            # Written out, or a fast machine gives them all the same moment and
            # "the oldest go first" is not a question any more.
            node._jobs[job_id].submitted_at = 1000.0 + i
    assert len(node.jobs()) > MAX_FINISHED
    node._persist()

    assert len(node.jobs()) == MAX_FINISHED
    # and it is the recent ones that survive
    assert {j.params["n"] for j in node.jobs()} == set(range(40, MAX_FINISHED + 40))


# -- through a real session -------------------------------------------------


async def test_a_worker_that_polls_moves_the_stored_state(state):
    g = _group()
    node = GroupNode(g.issue(), state_file=state)
    job_id = node.submit_local("t2v", "wan2gp", {})

    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT)
    transport = GroupTransport(g.issue(), client=http, discovery=StaticOnly([ENDPOINT]))
    try:
        await transport.poll("worker-1", "wan2gp", 1)
        await transport.complete(job_id, "worker-1", {"result_url": "http://peer/x"})
    finally:
        await transport.aclose()

    reborn = GroupNode(g.issue(), state_file=state)
    assert reborn.job(job_id).state == "done"
    assert reborn.job(job_id).claimed_by == "worker-1"


async def test_an_upload_in_flight_survives_the_node_restarting(state):
    """Otherwise the PUT 404s after a render that already cost an hour."""
    g = _group()
    node = GroupNode(g.issue(), state_file=state)
    job_id = node.submit_local("t2v", "wan2gp", {})

    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=node.app), base_url=ENDPOINT)
    transport = GroupTransport(g.issue(), client=http, discovery=StaticOnly([ENDPOINT]))
    try:
        await transport.poll("worker-1", "wan2gp", 1)
        info = await transport.upload_url(job_id, "worker-1", "out.mp4", "video/mp4")
    finally:
        await transport.aclose()

    token = info["upload_url"].rsplit("/", 1)[-1]
    reborn = GroupNode(g.issue(), state_file=state)
    assert token in reborn._blobs

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=reborn.app), base_url=ENDPOINT
    ) as c:
        assert (await c.put(f"/g/blob/{token}", content=b"sealed")).status_code == 200
