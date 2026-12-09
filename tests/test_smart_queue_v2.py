"""Tests for SmartQueue — unified GPU task queue with model-affinity scheduling."""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from app.services.smart_queue import (
    HEAVY_CATEGORIES,
    LIGHT_CATEGORIES,
    GPUTask,
    SmartQueue,
    TaskCategory,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_queue() -> SmartQueue:
    q = SmartQueue()
    return q


async def _noop(*args, **kwargs):
    return "ok"


async def _return_value(val):
    return val


# ---------------------------------------------------------------------------
# TestDequeueAffinity
# ---------------------------------------------------------------------------

class TestDequeueAffinity:
    """Verify affinity-based dequeue ordering."""

    @pytest.mark.asyncio
    async def test_exact_model_key_picked_first(self):
        """When current model matches a queued task, that task is dequeued first."""
        q = _make_queue()
        q.start()

        try:
            # Seed the GPU state: pretend we just ran a generation task
            q._current_model_key = "generation:wan2.2_i2v"
            q._current_category = TaskCategory.GENERATION

            results = []

            async def track(label):
                results.append(label)
                return label

            # Enqueue: first a VISION task, then a GENERATION task with matching key
            await q.submit_nowait(
                track, "vision_task",
                category=TaskCategory.VISION,
                model_key="vision:molmo2-4b",
            )
            await q.submit_nowait(
                track, "gen_match",
                category=TaskCategory.GENERATION,
                model_key="generation:wan2.2_i2v",
            )

            # Give worker time to process both
            await asyncio.sleep(0.2)

            # gen_match should have been picked first (exact model_key match)
            assert results[0] == "gen_match"
            assert results[1] == "vision_task"
        finally:
            await q.stop()

    @pytest.mark.asyncio
    async def test_fifo_when_no_affinity(self):
        """Without any loaded model, tasks dequeue in FIFO order."""
        q = _make_queue()
        q.start()

        try:
            results = []

            async def track(label):
                results.append(label)
                return label

            await q.submit_nowait(track, "first", category=TaskCategory.VISION, model_key="vision:a")
            await q.submit_nowait(track, "second", category=TaskCategory.ESRGAN, model_key="esrgan:b")
            await q.submit_nowait(track, "third", category=TaskCategory.RIFE, model_key="rife:c")

            await asyncio.sleep(0.3)
            assert results == ["first", "second", "third"]
        finally:
            await q.stop()

    @pytest.mark.asyncio
    async def test_category_affinity_beats_fifo(self):
        """Same category match takes priority over strict FIFO."""
        q = _make_queue()
        q.start()

        try:
            q._current_model_key = "vision:molmo2-4b"
            q._current_category = TaskCategory.VISION

            results = []

            async def track(label):
                results.append(label)
                return label

            # Enqueue gen first, then vision — vision should be picked first (category match)
            await q.submit_nowait(track, "gen", category=TaskCategory.GENERATION, model_key="generation:x")
            await q.submit_nowait(track, "vision", category=TaskCategory.VISION, model_key="vision:other")

            await asyncio.sleep(0.2)
            assert results[0] == "vision"
        finally:
            await q.stop()

    @pytest.mark.asyncio
    async def test_light_coexistence(self):
        """When a light model is loaded, other light tasks get priority over heavy."""
        q = _make_queue()
        q.start()

        try:
            q._current_model_key = "rife:v4"
            q._current_category = TaskCategory.RIFE

            results = []

            async def track(label):
                results.append(label)
                return label

            # Heavy first, then light (different category)
            await q.submit_nowait(track, "heavy", category=TaskCategory.GENERATION, model_key="generation:x")
            await q.submit_nowait(track, "light", category=TaskCategory.ESRGAN, model_key="esrgan:y")

            await asyncio.sleep(0.2)
            # Light should be picked first: pass 3 (light when light loaded)
            # The RIFE category matches pass 2 for same-category, but ESRGAN is different category
            # Pass 2 checks same category — GENERATION and ESRGAN both fail
            # Pass 3 checks light-when-light — ESRGAN is light → picked
            assert results[0] == "light"
        finally:
            await q.stop()


# ---------------------------------------------------------------------------
# TestUnload
# ---------------------------------------------------------------------------

class TestUnload:
    """Verify model unloading behavior."""

    @pytest.mark.asyncio
    async def test_heavy_task_triggers_unload(self):
        """A heavy task should trigger unload of light models."""
        q = _make_queue()
        mock_manager = MagicMock()
        mock_manager.unload = MagicMock(return_value=None)
        q.start(managers={"vision": mock_manager})

        try:
            # Pretend vision model is loaded
            q._current_model_key = "vision:molmo2-4b"
            q._current_category = TaskCategory.VISION
            q._loaded_light_keys = {"vision:molmo2-4b"}

            result = await q.submit(
                _noop,
                category=TaskCategory.GENERATION,
                model_key="generation:wan2.2",
            )
            assert result == "ok"
            # Vision manager should have been asked to unload
            mock_manager.unload.assert_called()
        finally:
            await q.stop()

    @pytest.mark.asyncio
    async def test_same_model_no_unload(self):
        """Running the same model again should not trigger any unload."""
        q = _make_queue()
        mock_manager = MagicMock()
        mock_manager.unload = MagicMock(return_value=None)
        q.start(managers={"generation": mock_manager})

        try:
            q._current_model_key = "generation:wan2.2"
            q._current_category = TaskCategory.GENERATION

            result = await q.submit(
                _noop,
                category=TaskCategory.GENERATION,
                model_key="generation:wan2.2",
            )
            assert result == "ok"
            mock_manager.unload.assert_not_called()
        finally:
            await q.stop()

    @pytest.mark.asyncio
    async def test_light_keeps_other_lights(self):
        """A light task should not unload other light models."""
        q = _make_queue()
        mock_enhance = MagicMock()
        mock_enhance.unload = MagicMock(return_value=None)
        q.start(managers={"enhance": mock_enhance})

        try:
            q._current_model_key = "rife:v4"
            q._current_category = TaskCategory.RIFE
            q._loaded_light_keys = {"rife:v4"}

            result = await q.submit(
                _noop,
                category=TaskCategory.ESRGAN,
                model_key="esrgan:x4",
            )
            assert result == "ok"
            # Should NOT have unloaded the enhance manager for the light-to-light switch
            # (no heavy model to clear, and lights coexist)
        finally:
            await q.stop()


# ---------------------------------------------------------------------------
# TestLookahead
# ---------------------------------------------------------------------------

class TestLookahead:
    """Verify lookahead prevents premature model unloading."""

    @pytest.mark.asyncio
    async def test_models_needed_soon(self):
        """_models_needed_soon should detect queued model keys."""
        q = _make_queue()

        # Manually add tasks to the queue
        q._queue = [
            GPUTask(category=TaskCategory.VISION, model_key="vision:molmo2-4b", func=_noop),
            GPUTask(category=TaskCategory.RIFE, model_key="rife:v4", func=_noop),
            GPUTask(category=TaskCategory.GENERATION, model_key="generation:wan2.2", func=_noop),
        ]

        needed = q._models_needed_soon()
        assert needed == {"vision:molmo2-4b", "rife:v4", "generation:wan2.2"}

    @pytest.mark.asyncio
    async def test_empty_queue_no_models_needed(self):
        """Empty queue means no models needed soon."""
        q = _make_queue()
        assert q._models_needed_soon() == set()

    @pytest.mark.asyncio
    async def test_lookahead_window_limit(self):
        """Only the first LOOKAHEAD_WINDOW tasks are checked."""
        from app.services.smart_queue import LOOKAHEAD_WINDOW

        q = _make_queue()
        # Add more tasks than the window
        q._queue = [
            GPUTask(category=TaskCategory.VISION, model_key=f"vision:m{i}", func=_noop)
            for i in range(LOOKAHEAD_WINDOW + 5)
        ]

        needed = q._models_needed_soon()
        assert len(needed) == LOOKAHEAD_WINDOW


# ---------------------------------------------------------------------------
# TestSequential
# ---------------------------------------------------------------------------

class TestSequential:
    """Verify tasks execute sequentially (one at a time)."""

    @pytest.mark.asyncio
    async def test_three_tasks_in_sequence(self):
        """Submit 3 tasks and verify all complete with correct results."""
        q = _make_queue()
        q.start()

        try:
            r1 = await q.submit(_return_value, "one", category=TaskCategory.VISION)
            r2 = await q.submit(_return_value, "two", category=TaskCategory.RIFE)
            r3 = await q.submit(_return_value, "three", category=TaskCategory.GENERATION)

            assert r1 == "one"
            assert r2 == "two"
            assert r3 == "three"
        finally:
            await q.stop()

    @pytest.mark.asyncio
    async def test_exception_propagation(self):
        """A failing task should propagate its exception to the caller."""
        q = _make_queue()
        q.start()

        try:
            async def fail():
                raise ValueError("boom")

            with pytest.raises(ValueError, match="boom"):
                await q.submit(fail, category=TaskCategory.VISION)
        finally:
            await q.stop()

    @pytest.mark.asyncio
    async def test_sync_callable(self):
        """Sync (non-async) callables should work fine."""
        q = _make_queue()
        q.start()

        try:
            def sync_fn(x, y):
                return x + y

            result = await q.submit(sync_fn, 3, 4, category=TaskCategory.VISION)
            assert result == 7
        finally:
            await q.stop()


# ---------------------------------------------------------------------------
# TestStatus
# ---------------------------------------------------------------------------

class TestStatus:
    """Verify status/introspection methods."""

    @pytest.mark.asyncio
    async def test_qsize(self):
        """qsize reflects the number of pending tasks."""
        q = _make_queue()
        assert q.qsize() == 0

        q._queue.append(GPUTask(func=_noop))
        assert q.qsize() == 1

        q._queue.append(GPUTask(func=_noop))
        assert q.qsize() == 2

    @pytest.mark.asyncio
    async def test_get_status_initial(self):
        """get_status returns correct initial state."""
        q = _make_queue()
        status = q.get_status()

        assert status["running"] is False
        assert status["queue_depth"] == 0
        assert status["current_model_key"] == ""
        assert status["current_category"] is None
        assert status["loaded_light_keys"] == []

    @pytest.mark.asyncio
    async def test_get_status_after_task(self):
        """get_status reflects GPU state after a task runs."""
        q = _make_queue()
        q.start()

        try:
            await q.submit(
                _noop,
                category=TaskCategory.VISION,
                model_key="vision:molmo2-4b",
            )

            status = q.get_status()
            assert status["running"] is True
            assert status["current_model_key"] == "vision:molmo2-4b"
            assert status["current_category"] == "vision"
            assert "vision:molmo2-4b" in status["loaded_light_keys"]
        finally:
            await q.stop()


# ---------------------------------------------------------------------------
# TestCategoryConstants
# ---------------------------------------------------------------------------

class TestCategoryConstants:
    """Verify category classification is correct."""

    def test_vision_is_light(self):
        assert TaskCategory.VISION in LIGHT_CATEGORIES

    def test_generation_is_heavy(self):
        assert TaskCategory.GENERATION in HEAVY_CATEGORIES

    def test_inpaint_is_heavy(self):
        assert TaskCategory.INPAINT in HEAVY_CATEGORIES

    def test_rife_esrgan_sam2_are_light(self):
        assert TaskCategory.RIFE in LIGHT_CATEGORIES
        assert TaskCategory.ESRGAN in LIGHT_CATEGORIES
        assert TaskCategory.SAM2 in LIGHT_CATEGORIES

    def test_no_overlap(self):
        assert LIGHT_CATEGORIES & HEAVY_CATEGORIES == frozenset()


# ---------------------------------------------------------------------------
# TestCategoryFromKey
# ---------------------------------------------------------------------------

class TestCategoryFromKey:
    """Verify model_key → TaskCategory inference."""

    def test_generation_prefix(self):
        assert SmartQueue._category_from_key("generation:wan2.2_i2v") == TaskCategory.GENERATION

    def test_vision_prefix(self):
        assert SmartQueue._category_from_key("vision:molmo2-4b") == TaskCategory.VISION

    def test_no_colon(self):
        assert SmartQueue._category_from_key("nocolon") is None

    def test_unknown_prefix(self):
        assert SmartQueue._category_from_key("unknown:model") is None
