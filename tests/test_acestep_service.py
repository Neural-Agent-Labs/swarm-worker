"""Tests for the ACE-Step 1.5 FastAPI service (pipeline mocked, no GPU)."""
import os
import threading
import time
import types
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# No background model-load task during tests.
os.environ.setdefault("ACE_STEP_PREWARM", "0")


def _svc():
    from services import acestep_service
    acestep_service._jobs.clear()
    return acestep_service


def _wait_for_terminal(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    """Poll until the job is terminal, bounded by wall clock rather than a count.

    Carried over verbatim in intent from the version this file's predecessor
    grew (`856ef23`, "wait on a wall clock, not on a poll count"). That commit
    landed on main in August, after this migration was written, so the rewritten
    file reintroduced the `range(100)` + 50 ms sleep it removed -- a five-second
    budget only if each iteration costs nothing, which is true when the file
    runs alone and false in a loaded full suite. That is the shape that passes
    locally, fails in CI, and gets the test marked flaky and then ignored.
    """
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = client.get(f"/status/{job_id}").json()
        if last["state"] in ("completed", "failed"):
            return last
        time.sleep(0.05)
    pytest.fail(f"job {job_id} did not reach terminal state in {timeout}s; last was {last}")


def _wait_while(client: TestClient, job_id: str, state: str, timeout: float = 30.0) -> str:
    """Poll until the job leaves `state`, and return the state it moved to.

    `cancelled` is not terminal to `_wait_for_terminal`, and deliberately so:
    that helper answers "did the render finish", and a cancelled job never
    renders. Waiting for the job to LEAVE a known state answers the question
    a cancel test actually asks, without teaching the terminal set a word it
    does not mean.
    """
    deadline = time.monotonic() + timeout
    last = state
    while time.monotonic() < deadline:
        last = client.get(f"/status/{job_id}").json()["state"]
        if last != state:
            return last
        time.sleep(0.02)
    pytest.fail(f"job {job_id} was still {state!r} after {timeout}s")


def _no_splices(_path):
    """Stand in for beat detection: the render is a stub, so there is no file."""
    return types.SimpleNamespace(
        bpm=0.0, splice_in_candidates=[], splice_out_candidates=[], duration=0.0,
    )


def test_health_ok():
    svc = _svc()
    with TestClient(svc.app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_ready_reflects_pipeline_load_state():
    svc = _svc()
    with TestClient(svc.app) as client, \
         patch.object(svc.pipeline_v15, "is_loaded", return_value=False):
        assert client.get("/ready").status_code == 503
    with TestClient(svc.app) as client, \
         patch.object(svc.pipeline_v15, "is_loaded", return_value=True):
        assert client.get("/ready").json() == {"status": "ready"}


def test_generate_runs_to_completion_with_measured_duration():
    svc = _svc()

    def fake_generate(req, out_path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"FLACfake")

    # detect_splice_points returns the MEASURED duration (27.5), not the
    # requested 30 - the sidecar must carry the measured value (fix C4).
    fake_sidecar = type("S", (), {
        "bpm": 90.0, "duration": 27.5,
        "splice_in_candidates": [], "splice_out_candidates": [],
    })()

    with TestClient(svc.app) as client, \
         patch.object(svc.pipeline_v15, "generate", side_effect=fake_generate), \
         patch.object(svc, "_compress_to_opus", side_effect=lambda p: p), \
         patch.object(svc, "detect_splice_points", return_value=fake_sidecar):
        job_id = client.post(
            "/generate", json={"caption": "calm jazz", "duration_secs": 30}
        ).json()["job_id"]
        st = _wait_for_terminal(client, job_id)
        assert st["state"] == "completed", st
        assert st["sidecar"]["bpm"] == 90.0
        assert st["sidecar"]["duration_secs"] == 27.5
        # The requested value was 30. Asserting only `== 27.5` would also pass
        # if the sidecar reported the request, so say that it does not.
        assert st["sidecar"]["duration_secs"] != 30


def test_generate_marks_failed_when_pipeline_raises():
    svc = _svc()

    def boom(req, out_path):
        raise RuntimeError("GPU out of memory")

    with TestClient(svc.app) as client, \
         patch.object(svc.pipeline_v15, "generate", side_effect=boom):
        job_id = client.post(
            "/generate", json={"caption": "x", "duration_secs": 30}
        ).json()["job_id"]
        st = _wait_for_terminal(client, job_id)
        assert st["state"] == "failed", st
        assert "out of memory" in (st["error"] or "")


def test_generate_rejects_repaint_without_src_audio():
    svc = _svc()
    with TestClient(svc.app) as client:
        r = client.post("/generate", json={"caption": "x", "mode": "repaint"})
        assert r.status_code == 422


def test_status_404_for_unknown_job():
    svc = _svc()
    with TestClient(svc.app) as client:
        assert client.get("/status/nope").status_code == 404


# ------------------------------------------------------------------ cancel
#
# `POST /cancel/{id}`, its 404 arm, and BOTH `state == "cancelled"` checkpoints
# inside `_run_job` survive this migration byte-for-byte -- but the v1 suite's
# `test_cancel_sets_cancelled_state` did not, so the whole path arrived on the
# other side of the rewrite untested. Cancel is what the worker calls when it
# gives up on a job (`adapter.cancel` on the timeout path in
# `worker_agent.agent`), so a silently broken cancel means a job the worker has
# already failed keeps a GPU busy until the render finishes on its own.


def test_cancel_marks_the_job_cancelled():
    """Cancel arrives while the card is busy: the SECOND checkpoint.

    A patch on `pipeline_v15.generate` has to outlive the request that starts
    the job. `POST /generate` returns as soon as `asyncio.create_task` is
    scheduled; the pipeline is called later, from an executor thread. The
    version of this test that shipped closed its `with` block on the response,
    so the stub was gone before the job reached it, the real `generate` ran,
    and `import torch` -- absent on the runner -- put the job in `failed`.
    That is the single red test on main since 09.09, and it is this file's
    fault, not the environment's: on a machine that does have torch it would
    instead start a real render inside the unit suite.

    Holding the render open with an Event also removes the other race. With an
    instant stub, `_run_job` could reach `completed` before `/cancel` was even
    posted, so a green run said nothing about cancelling.
    """
    svc = _svc()
    entered, release = threading.Event(), threading.Event()

    def _render(_req, _path):
        entered.set()
        assert release.wait(30), "the test never released the render"

    with patch.object(svc.pipeline_v15, "generate", side_effect=_render), \
         patch.object(svc, "_compress_to_opus", side_effect=lambda p: p):
        with TestClient(svc.app) as client:
            job_id = client.post(
                "/generate", json={"caption": "x", "duration_secs": 30}
            ).json()["job_id"]
            assert entered.wait(30), "the render never started"
            assert client.get(f"/status/{job_id}").json()["state"] == "running"

            assert client.post(f"/cancel/{job_id}").json() == {"ok": True}
            release.set()

            assert _wait_while(client, job_id, "running") == "cancelled"


def test_a_job_cancelled_before_it_starts_never_reaches_the_card():
    """Cancel arrives while the job waits for the GPU: the FIRST checkpoint.

    This is the arm that matters to the fleet. `adapter.cancel` is what the
    worker calls on its timeout path, and a queued job is exactly what a
    timed-out worker leaves behind. If the checkpoint inside `_GPU_LOCK` were
    dropped, the job would still be reported `cancelled` by the status route
    the moment `/cancel` returned -- and would then load the model and render
    anyway, holding the card for a result nobody will collect. So the
    assertion that decides this test is the call count, not the state.
    """
    svc = _svc()
    first_entered, release_first = threading.Event(), threading.Event()
    rendered = []

    def _render(_req, path):
        rendered.append(str(path))
        if len(rendered) == 1:
            first_entered.set()
            assert release_first.wait(30), "the test never released the render"

    with patch.object(svc.pipeline_v15, "generate", side_effect=_render), \
         patch.object(svc, "_compress_to_opus", side_effect=lambda p: p), \
         patch.object(svc, "detect_splice_points", side_effect=_no_splices):
        with TestClient(svc.app) as client:
            busy = client.post(
                "/generate", json={"caption": "a", "duration_secs": 30}
            ).json()["job_id"]
            assert first_entered.wait(30), "the first render never started"

            queued = client.post(
                "/generate", json={"caption": "b", "duration_secs": 30}
            ).json()["job_id"]
            assert client.get(f"/status/{queued}").json()["state"] == "pending"
            assert client.post(f"/cancel/{queued}").json() == {"ok": True}

            release_first.set()
            assert _wait_while(client, queued, "pending") == "cancelled"
            _wait_for_terminal(client, busy)

    assert len(rendered) == 1, f"the cancelled job still rendered: {rendered}"


def test_cancelling_an_unknown_job_is_a_404():
    """The negative control. Without it `cancel` could return {"ok": True} for
    every string on earth and the test above would not notice."""
    svc = _svc()
    with TestClient(svc.app) as client:
        assert client.post("/cancel/nope").status_code == 404

