"""Integration tests: SmartQueue + JobManager + API endpoints.

Tests that the full wiring works correctly:
- Generation jobs flow through SmartQueue
- Vision/Enhance/Inpaint tasks route through SmartQueue
- Model-affinity ordering works end-to-end
- Mixed workloads (generation + vision) process correctly
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from app.models.schemas import GenerateRequest, JobStatus
from app.services.job_manager import JobManager
from app.services.output_manager import OutputManager
from app.services.smart_queue import SmartQueue, TaskCategory

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def smart_queue():
    """Create a SmartQueue with no managers (unit testing mode)."""
    return SmartQueue()


@pytest.fixture
def output_manager(tmp_path):
    """Create an OutputManager in a temp directory."""
    return OutputManager(output_dir=str(tmp_path / "output"))


@pytest.fixture
def job_manager(output_manager, smart_queue):
    """Create a JobManager wired to a SmartQueue.

    `auth_enabled=False` explicitly. These tests submit and then cancel or list
    with no user context, which under the default (auth on) fails closed --
    `cancel_job` returns False and `list_jobs` returns []. So the two tests
    that did so had been failing rather than testing anything, while the
    ownership rules they were tripping over are covered properly in
    `tests/test_generate_ownership.py`.
    """
    return JobManager(
        output_manager=output_manager,
        smart_queue=smart_queue,
        wan2gp_path="/tmp/fake_wan2gp",
        auth_enabled=False,
    )


def _gen_request(model_type: str = "t2v", prompt: str = "test") -> GenerateRequest:
    """Create a minimal GenerateRequest."""
    return GenerateRequest(prompt=prompt, model_type=model_type)


# ---------------------------------------------------------------------------
# SmartQueue integration
# ---------------------------------------------------------------------------


class TestSmartQueueIntegration:
    """Test SmartQueue handles mixed task types correctly."""

    @pytest.mark.asyncio
    async def test_mixed_gen_and_vision(self, smart_queue):
        """Generation and vision tasks process sequentially through SmartQueue."""
        smart_queue.start()
        order = []

        async def gen_task():
            order.append("gen")
            return "gen_result"

        async def vision_task():
            order.append("vision")
            return "vision_result"

        r1 = await smart_queue.submit(
            gen_task,
            category=TaskCategory.GENERATION,
            model_key="generation:wan2.2_t2v",
        )
        r2 = await smart_queue.submit(
            vision_task,
            category=TaskCategory.VISION,
            model_key="vision:molmo2-4b",
        )

        assert r1 == "gen_result"
        assert r2 == "vision_result"
        assert order == ["gen", "vision"]
        await smart_queue.stop()

    @pytest.mark.asyncio
    async def test_affinity_ordering(self, smart_queue):
        """Tasks with same model_key as current are prioritized."""
        smart_queue.start()

        # Manually set the queue state to pretend i2v model is loaded
        smart_queue._current_model_key = "generation:wan2.2_i2v"
        smart_queue._current_category = TaskCategory.GENERATION

        order = []

        async def track(name):
            order.append(name)
            return name

        # Submit 3 tasks: t2v, i2v, t2v
        # i2v should execute first (matches loaded model)
        f1 = await smart_queue.submit_nowait(
            lambda: track("t2v_1"),
            category=TaskCategory.GENERATION,
            model_key="generation:wan2.2_t2v",
        )
        f2 = await smart_queue.submit_nowait(
            lambda: track("i2v"),
            category=TaskCategory.GENERATION,
            model_key="generation:wan2.2_i2v",
        )
        f3 = await smart_queue.submit_nowait(
            lambda: track("t2v_2"),
            category=TaskCategory.GENERATION,
            model_key="generation:wan2.2_t2v",
        )

        await asyncio.gather(f1, f2, f3)
        assert order[0] == "i2v"  # Affinity match goes first
        await smart_queue.stop()

    @pytest.mark.asyncio
    async def test_light_tasks_batch_together(self, smart_queue):
        """Multiple light tasks can run back-to-back without heavy unloads."""
        smart_queue.start()
        order = []

        async def track(name):
            order.append(name)
            return name

        # Submit: heavy gen, then light vision, then light rife
        # Gen goes first (FIFO), then vision and rife batch together
        f1 = await smart_queue.submit_nowait(
            lambda: track("gen"),
            category=TaskCategory.GENERATION,
            model_key="generation:wan2.2_t2v",
        )
        f2 = await smart_queue.submit_nowait(
            lambda: track("vision"),
            category=TaskCategory.VISION,
            model_key="vision:molmo2-4b",
        )
        f3 = await smart_queue.submit_nowait(
            lambda: track("rife"),
            category=TaskCategory.RIFE,
            model_key="enhance:rife",
        )

        await asyncio.gather(f1, f2, f3)
        assert order[0] == "gen"  # FIFO - no model loaded initially
        # Light tasks follow gen
        assert set(order[1:]) == {"vision", "rife"}
        await smart_queue.stop()

    @pytest.mark.asyncio
    async def test_queue_status(self, smart_queue):
        """get_status() returns correct queue state."""
        smart_queue.start()
        status = smart_queue.get_status()

        assert status["running"] is True
        assert status["queue_depth"] == 0
        assert status["current_model_key"] == ""
        assert status["current_category"] is None
        await smart_queue.stop()

    @pytest.mark.asyncio
    async def test_error_propagation(self, smart_queue):
        """Errors in tasks propagate to the caller."""
        smart_queue.start()

        async def failing_task():
            raise ValueError("GPU out of memory")

        with pytest.raises(ValueError, match="GPU out of memory"):
            await smart_queue.submit(
                failing_task,
                category=TaskCategory.GENERATION,
                model_key="generation:test",
            )

        await smart_queue.stop()


# ---------------------------------------------------------------------------
# JobManager integration
# ---------------------------------------------------------------------------


class TestJobManagerIntegration:
    """Test JobManager submits generation jobs through SmartQueue."""

    @pytest.mark.asyncio
    async def test_submit_creates_pending_job(self, job_manager):
        """submit() creates a job with pending status and returns immediately."""
        request = _gen_request("wan2.2_t2v", "a beautiful sunset")

        # Mock the actual generation to avoid needing WanGPSession
        with patch("app.services.job_manager.run_generation_async") as mock_gen:
            mock_result = MagicMock()
            mock_result.success = True
            mock_result.generated_files = []
            mock_gen.return_value = mock_result

            response = await job_manager.submit(request)

        assert response.status == JobStatus.pending
        assert response.model_type == "wan2.2_t2v"
        assert response.id  # Non-empty ID

    @pytest.mark.asyncio
    async def test_cancel_pending_job(self, job_manager):
        """cancel_job() marks job as cancelled."""
        request = _gen_request()

        with patch("app.services.job_manager.run_generation_async") as mock_gen:
            mock_result = MagicMock()
            mock_result.success = True
            mock_result.generated_files = []
            mock_gen.return_value = mock_result

            response = await job_manager.submit(request)

        cancelled = await job_manager.cancel_job(response.id)
        assert cancelled is True

        job = await job_manager.get_job_response(response.id)
        assert job.status == JobStatus.cancelled

    @pytest.mark.asyncio
    async def test_get_nonexistent_job(self, job_manager):
        """get_job_response() returns None for unknown job."""
        result = await job_manager.get_job_response("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_list_jobs_order(self, job_manager):
        """list_jobs() returns jobs in reverse chronological order."""
        with patch("app.services.job_manager.run_generation_async") as mock_gen:
            mock_result = MagicMock()
            mock_result.success = True
            mock_result.generated_files = []
            mock_gen.return_value = mock_result

            r1 = await job_manager.submit(_gen_request("model_a"))
            r2 = await job_manager.submit(_gen_request("model_b"))

        jobs = job_manager.list_jobs()
        assert len(jobs) >= 2
        # Most recent first
        ids = [j["id"] for j in jobs]
        assert ids.index(r2.id) < ids.index(r1.id)


# ---------------------------------------------------------------------------
# API endpoint integration
# ---------------------------------------------------------------------------


class TestQueueStatusEndpoint:
    """Test GET /api/queue/status endpoint."""

    def test_queue_status_returns_info(self):
        """GET /api/queue/status returns SmartQueue state."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from app.api.generate import router

        app = FastAPI()
        app.include_router(router, prefix="/api")

        # Create a real SmartQueue (not started — just status)
        queue = SmartQueue()
        app.state.smart_queue = queue

        # Need minimal app state for other endpoints
        app.state.job_manager = MagicMock()
        app.state.output_manager = MagicMock()
        app.state.model_registry = MagicMock()

        client = TestClient(app)
        resp = client.get("/api/queue/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "queue_depth" in data
        assert "current_model_key" in data
        assert data["running"] is False  # Not started yet

    def test_queue_status_missing_queue(self):
        """GET /api/queue/status returns error when no SmartQueue."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from app.api.generate import router

        app = FastAPI()
        app.include_router(router, prefix="/api")

        app.state.job_manager = MagicMock()
        app.state.output_manager = MagicMock()
        app.state.model_registry = MagicMock()

        client = TestClient(app)
        resp = client.get("/api/queue/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "error" in data


# ---------------------------------------------------------------------------
# Ordering must not depend on the wall clock
#
# `created_at` is an ISO string off the system clock, and a system clock is not
# a sequence: it repeats (timer resolution), it jumps forward, and it goes
# BACKWARDS on an NTP correction, a DST change, a VM migration or somebody
# fixing a wrong clock. Ordering on it was wrong in all three directions.
# ---------------------------------------------------------------------------


class TestSubmissionOrderIsNotTheClock:
    async def test_two_jobs_in_the_same_clock_tick_keep_their_order(self, job_manager):
        """The Windows timer moves in ~15ms steps, so two ordinary API calls
        land on the identical ISO string. Sorting on it then fell through to
        Python's stable order -- insertion order -- and "most recent first"
        returned oldest-first."""
        frozen = "2026-08-27T12:00:00+00:00"
        with (
            patch("app.services.job_manager.run_generation_async") as mock_gen,
            patch("app.services.job_manager.datetime") as mock_dt,
        ):
            mock_gen.return_value = MagicMock(success=True, generated_files=[])
            mock_dt.now.return_value.isoformat.return_value = frozen

            first = await job_manager.submit(_gen_request("model_a"))
            second = await job_manager.submit(_gen_request("model_b"))

        jobs = job_manager.list_jobs()
        assert [j["created_at"] for j in jobs[:2]] == [frozen, frozen], "same tick"
        ids = [j["id"] for j in jobs]
        assert ids.index(second.id) < ids.index(first.id)

    async def test_a_clock_that_jumps_backwards_does_not_reorder_jobs(self, job_manager):
        """The failure no tie-breaker can fix: with the clock as the primary
        key, a backwards jump does not tie the two jobs, it confidently
        reverses them."""
        with (
            patch("app.services.job_manager.run_generation_async") as mock_gen,
            patch("app.services.job_manager.datetime") as mock_dt,
        ):
            mock_gen.return_value = MagicMock(success=True, generated_files=[])

            mock_dt.now.return_value.isoformat.return_value = "2026-08-27T12:00:00+00:00"
            first = await job_manager.submit(_gen_request("model_a"))
            # NTP steps the clock back an hour between the two submits.
            mock_dt.now.return_value.isoformat.return_value = "2026-08-27T11:00:00+00:00"
            second = await job_manager.submit(_gen_request("model_b"))

        ids = [j["id"] for j in job_manager.list_jobs()]
        assert ids.index(second.id) < ids.index(first.id), (
            "the job submitted second must still be listed first"
        )

    async def test_sequences_are_strictly_increasing(self, job_manager):
        with patch("app.services.job_manager.run_generation_async") as mock_gen:
            mock_gen.return_value = MagicMock(success=True, generated_files=[])
            for _ in range(5):
                await job_manager.submit(_gen_request("model_a"))

        seqs = [job_manager._jobs[j["id"]]["seq"] for j in job_manager.list_jobs()]
        assert seqs == sorted(seqs, reverse=True)
        assert len(set(seqs)) == len(seqs), "a sequence number was issued twice"

    async def test_losing_redis_does_not_reissue_a_used_sequence(self, job_manager):
        """A restart repopulates jobs from Redis with sequences this process
        never issued. If Redis then goes away, the local fallback must resume
        ABOVE them rather than from zero -- otherwise a new job silently sorts
        underneath an old one."""
        job_manager._note_seq(500)
        assert await job_manager._next_seq() > 500
        assert await job_manager._next_seq() > 501

    async def test_a_legacy_job_without_a_sequence_is_not_a_crash(self, job_manager):
        """Rows written before sequences existed are still in Redis under their
        TTL. They must sort, not raise."""
        job_manager._jobs["legacy"] = {
            "id": "legacy",
            "status": JobStatus.pending,
            "progress": 0.0,
            "progress_text": "Queued",
            "output_type": "video",
            "videos": [],
            "result": None,
            "error": None,
            "model_type": "model_a",
            "created_at": "2020-01-01T00:00:00+00:00",
            "request": _gen_request("model_a"),
            "user_id": None,
        }
        with patch("app.services.job_manager.run_generation_async") as mock_gen:
            mock_gen.return_value = MagicMock(success=True, generated_files=[])
            fresh = await job_manager.submit(_gen_request("model_b"))

        ids = [j["id"] for j in job_manager.list_jobs()]
        assert ids.index(fresh.id) < ids.index("legacy")
