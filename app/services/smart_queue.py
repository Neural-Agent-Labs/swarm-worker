"""Unified GPU task queue with model-affinity scheduling.

Replaces both GPUTaskQueue and _ModelAffinityQueue with a single worker loop.
All GPU operations (generation, vision, enhance, inpaint, segmentation) go through here.
"""
from __future__ import annotations

import asyncio
import enum
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Task categories & weight
# ---------------------------------------------------------------------------

class TaskCategory(enum.Enum):
    """GPU task categories ordered by typical VRAM weight."""
    GENERATION = "generation"
    VISION = "vision"        # Light — can coexist with other lights
    RIFE = "rife"            # Light
    ESRGAN = "esrgan"        # Light
    SAM2 = "sam2"            # Light
    DEPTH = "depth"          # Light (DepthAnythingV2 ~1.3GB VRAM for vitl)
    GS = "gs"                # Medium (LGM ~3GB VRAM, diff-gaussian-rasterization)
    INPAINT = "inpaint"      # Heavy (uses generation model)
    T2I = "t2i"              # Heavy (z-image ~13GB, qwen-edit ~20-40GB, flux ~12GB)


# Categories that can coexist with each other on GPU
LIGHT_CATEGORIES: frozenset[TaskCategory] = frozenset({
    TaskCategory.VISION,
    TaskCategory.RIFE,
    TaskCategory.ESRGAN,
    TaskCategory.SAM2,
    TaskCategory.DEPTH,
    TaskCategory.GS,
})

HEAVY_CATEGORIES: frozenset[TaskCategory] = frozenset({
    TaskCategory.GENERATION,
    TaskCategory.INPAINT,
    TaskCategory.T2I,
})

# How many queued tasks to look ahead before deciding to unload a light model
LOOKAHEAD_WINDOW = 10

# Phase 6B P1-2 (T2I thrash): when two callers request different T2I aliases,
# the LRU model-swap costs 5-30s per request. Within the T2I category we
# therefore drain all pending jobs for the currently-loaded alias before
# swapping — unless the head of the queue has been waiting longer than this
# threshold (starvation guard).
T2I_ALIAS_STARVATION_SECONDS = 30.0


# ---------------------------------------------------------------------------
# Task wrapper
# ---------------------------------------------------------------------------

@dataclass
class GPUTask:
    """A unit of work submitted to the SmartQueue."""
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    category: TaskCategory = TaskCategory.GENERATION
    model_key: str = ""          # e.g. "generation:wan2.2_i2v", "vision:molmo2-4b"
    func: Callable[..., Any] = field(default=None)  # type: ignore[assignment]
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    future: asyncio.Future = field(default=None)  # type: ignore[assignment]
    created_at: float = field(default_factory=time.monotonic)

    def __repr__(self) -> str:
        return f"GPUTask({self.task_id}, {self.category.value}, model={self.model_key!r})"


# ---------------------------------------------------------------------------
# SmartQueue
# ---------------------------------------------------------------------------

class SmartQueue:
    """Single-worker GPU scheduler with model-affinity dequeue.

    Dequeue priority:
    1. Exact model_key match → zero-cost (model already loaded)
    2. Same category match → cheaper than full switch
    3. Light task when a light model is loaded → can coexist
    4. FIFO fallback
    """

    def __init__(self) -> None:
        self._queue: list[GPUTask] = []
        self._lock = asyncio.Lock()
        self._notify = asyncio.Event()
        self._running = False
        self._worker_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        # Current GPU state
        self._current_model_key: str = ""
        self._current_category: TaskCategory | None = None
        self._loaded_light_keys: set[str] = set()

        # Manager references (set via start())
        self._managers: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self, managers: dict[str, Any] | None = None) -> None:
        """Start the worker loop. Call from an async context.

        Args:
            managers: Optional dict of manager instances keyed by category name,
                      e.g. {"vision": vision_manager, "enhance": enhance_manager}.
                      Used for unloading models when switching categories.
        """
        if self._running:
            return
        self._loop = asyncio.get_running_loop()
        self._managers = managers or {}
        self._running = True
        self._worker_task = asyncio.create_task(self._worker_loop(), name="smart-queue-worker")
        logger.info("SmartQueue started")

    async def stop(self) -> None:
        """Gracefully stop the worker loop."""
        if not self._running:
            return
        self._running = False
        self._notify.set()
        if self._worker_task is not None:
            try:
                await asyncio.wait_for(self._worker_task, timeout=30.0)
            except asyncio.TimeoutError:
                logger.warning("SmartQueue worker did not stop in time, cancelling")
                self._worker_task.cancel()
            self._worker_task = None
        logger.info("SmartQueue stopped")

    async def submit(
        self,
        func: Callable[..., Any],
        *args: Any,
        category: TaskCategory = TaskCategory.GENERATION,
        model_key: str = "",
        **kwargs: Any,
    ) -> Any:
        """Submit a task and wait for its result.

        Args:
            func: Callable to execute (can be sync or async).
            category: GPU task category.
            model_key: Model identifier for affinity matching.

        Returns:
            The return value of func.

        Raises:
            Exception: Any exception raised by func.
        """
        future = await self.submit_nowait(func, *args, category=category, model_key=model_key, **kwargs)
        return await future

    async def submit_nowait(
        self,
        func: Callable[..., Any],
        *args: Any,
        category: TaskCategory = TaskCategory.GENERATION,
        model_key: str = "",
        **kwargs: Any,
    ) -> asyncio.Future:
        """Submit a task without waiting. Returns a Future for the result."""
        loop = asyncio.get_running_loop()
        future = loop.create_future()

        task = GPUTask(
            category=category,
            model_key=model_key,
            func=func,
            args=args,
            kwargs=kwargs,
            future=future,
        )

        async with self._lock:
            self._queue.append(task)

        logger.debug("Enqueued %s (queue depth: %d)", task, len(self._queue))
        self._safe_notify()
        return future

    def qsize(self) -> int:
        """Return current queue depth (non-blocking snapshot)."""
        return len(self._queue)

    def get_status(self) -> dict[str, Any]:
        """Return queue status for health/debug endpoints."""
        return {
            "running": self._running,
            "queue_depth": len(self._queue),
            "current_model_key": self._current_model_key,
            "current_category": self._current_category.value if self._current_category else None,
            "loaded_light_keys": sorted(self._loaded_light_keys),
        }

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------

    async def _worker_loop(self) -> None:
        """Single-threaded worker: dequeue one task at a time."""
        logger.info("SmartQueue worker loop started")
        while self._running:
            self._notify.clear()

            task = await self._dequeue()
            if task is None:
                # Nothing in queue — wait for notification
                await self._notify.wait()
                continue

            await self._execute(task)

        logger.info("SmartQueue worker loop exited")

    async def _dequeue(self) -> GPUTask | None:
        """Pick the best task from the queue using affinity heuristics."""
        async with self._lock:
            if not self._queue:
                return None

            # Phase 6B P1-2 (T2I thrash guard): inside the T2I category the
            # cost of swapping aliases is 5-30s of weight reload. If the
            # currently-loaded T2I alias is still represented in the queue
            # (i.e. another user just submitted with the same model), prefer
            # those jobs over a same-category-but-different-alias job that
            # would force a swap. Bounded by starvation: if the head of the
            # queue is older than T2I_ALIAS_STARVATION_SECONDS we drop the
            # preference for THIS dequeue pass and fall through to the FIFO
            # tail (so the older job can finally swap weights and run).
            t2i_alias_starving = False
            if (
                self._current_category == TaskCategory.T2I
                and self._current_model_key
                and self._current_model_key.startswith("t2i:")
            ):
                head_age = time.monotonic() - self._queue[0].created_at
                t2i_alias_starving = head_age >= T2I_ALIAS_STARVATION_SECONDS

            # Pass 1: exact model_key match (zero-cost switch). Skip when the
            # T2I head is starving so the older job can swap weights.
            if self._current_model_key and not t2i_alias_starving:
                for i, t in enumerate(self._queue):
                    if t.model_key and t.model_key == self._current_model_key:
                        return self._queue.pop(i)

            # Pass 2: same category match (cheaper switch). Skip when the
            # T2I head is starving — falling through to FIFO at Pass 4
            # ensures the oldest different-alias job finally runs.
            if self._current_category is not None and not t2i_alias_starving:
                for i, t in enumerate(self._queue):
                    if t.category == self._current_category:
                        return self._queue.pop(i)

            # Pass 3: light task when a light model is loaded (can coexist)
            if self._current_category in LIGHT_CATEGORIES:
                for i, t in enumerate(self._queue):
                    if t.category in LIGHT_CATEGORIES:
                        return self._queue.pop(i)

            # Pass 4: FIFO fallback
            return self._queue.pop(0)

    async def _execute(self, task: GPUTask) -> None:
        """Execute a single task, handling model switching and error propagation."""
        logger.debug("Executing %s", task)

        try:
            # Handle model switching / unloading
            await self._prepare_gpu(task)

            # Run the callable
            result = task.func(*task.args, **task.kwargs)
            if asyncio.iscoroutine(result) or asyncio.isfuture(result):
                result = await result

            # Update GPU state
            self._current_model_key = task.model_key
            self._current_category = task.category
            if task.category in LIGHT_CATEGORIES and task.model_key:
                self._loaded_light_keys.add(task.model_key)

            if not task.future.done():
                task.future.set_result(result)

        except Exception as exc:
            logger.error("Task %s failed: %s", task.task_id, exc, exc_info=True)
            if not task.future.done():
                task.future.set_exception(exc)

    async def _prepare_gpu(self, task: GPUTask) -> None:
        """Unload models as needed before running a new task."""
        # Same model — nothing to do
        if task.model_key and task.model_key == self._current_model_key:
            return

        # Heavy task: must unload all light models and previous heavy model
        if task.category in HEAVY_CATEGORIES:
            await self._unload_lights()
            if self._current_category in HEAVY_CATEGORIES and self._current_model_key != task.model_key:
                await self._unload_category(self._current_category)
            return

        # Light task: check if we need to unload previous heavy model
        if self._current_category in HEAVY_CATEGORIES:
            # Heavy model must be unloaded for light task
            await self._unload_category(self._current_category)

        # Light task with different model_key in same category — unload old if not needed soon
        if (
            task.category == self._current_category
            and task.model_key
            and task.model_key != self._current_model_key
        ):
            needed = self._models_needed_soon()
            if self._current_model_key not in needed:
                await self._unload_category(self._current_category)

    def _models_needed_soon(self) -> set[str]:
        """Check next LOOKAHEAD_WINDOW tasks to see which models are needed."""
        needed: set[str] = set()
        for t in self._queue[:LOOKAHEAD_WINDOW]:
            if t.model_key:
                needed.add(t.model_key)
        return needed

    async def _unload_lights(self) -> None:
        """Unload all currently loaded light models, unless needed soon."""
        needed = self._models_needed_soon()
        keys_to_unload = self._loaded_light_keys - needed

        for key in keys_to_unload:
            # Determine category from key prefix
            cat = self._category_from_key(key)
            if cat is not None:
                await self._unload_category(cat)

        self._loaded_light_keys -= keys_to_unload

    async def _unload_category(self, category: TaskCategory | None) -> None:
        """Unload models for a given category via its manager."""
        if category is None:
            return

        manager_map: dict[TaskCategory, str] = {
            TaskCategory.VISION: "vision",
            TaskCategory.RIFE: "enhance",
            TaskCategory.ESRGAN: "enhance",
            TaskCategory.SAM2: "segment",
            TaskCategory.DEPTH: "depth",
            TaskCategory.GS: "gs",
            TaskCategory.GENERATION: "generation",
            TaskCategory.INPAINT: "generation",
            TaskCategory.T2I: "t2i",
        }

        manager_name = manager_map.get(category)
        if manager_name is None:
            return

        manager = self._managers.get(manager_name)
        if manager is None:
            logger.debug("No manager registered for %s, skipping unload", category.value)
            return

        unload_fn = getattr(manager, "unload", None) or getattr(manager, "release_model", None)
        if unload_fn is None:
            logger.debug("Manager %s has no unload method", manager_name)
            return

        logger.info("Unloading %s (category: %s)", manager_name, category.value)
        try:
            result = unload_fn()
            if asyncio.iscoroutine(result):
                await result
        except Exception:
            logger.warning("Failed to unload %s", manager_name, exc_info=True)

        # Clear state for this category
        if category == self._current_category:
            self._current_model_key = ""
            self._current_category = None
        self._loaded_light_keys.discard(self._current_model_key)

    @staticmethod
    def _category_from_key(model_key: str) -> TaskCategory | None:
        """Infer TaskCategory from a model_key prefix like 'vision:molmo2-4b'."""
        if ":" not in model_key:
            return None
        prefix = model_key.split(":")[0].lower()
        mapping = {
            "generation": TaskCategory.GENERATION,
            "vision": TaskCategory.VISION,
            "rife": TaskCategory.RIFE,
            "esrgan": TaskCategory.ESRGAN,
            "sam2": TaskCategory.SAM2,
            "enhance": TaskCategory.RIFE,  # generic enhance → RIFE
            "depth": TaskCategory.DEPTH,
            "gs": TaskCategory.GS,
            "inpaint": TaskCategory.INPAINT,
            "t2i": TaskCategory.T2I,
        }
        return mapping.get(prefix)

    def _safe_notify(self) -> None:
        """Thread-safe notification (Critic H2 fix).

        When submit_nowait is called from a different thread,
        use call_soon_threadsafe to avoid race conditions on the event.
        """
        loop = self._loop
        if loop is None:
            self._notify.set()
            return

        try:
            if loop.is_running() and loop != asyncio._get_running_loop():
                loop.call_soon_threadsafe(self._notify.set)
            else:
                self._notify.set()
        except RuntimeError:
            # No running loop in current thread — direct set is fine
            self._notify.set()
