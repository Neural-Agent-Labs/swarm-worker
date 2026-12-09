"""Async job manager for Wan2GP video generation.

Maintains an in-memory job store, submits generation tasks through the
SmartQueue (model-affinity scheduling), and provides status/cancel/list
operations.

Generation runs via WanGPSession (official shared/api.py) — no more
direct wgp.generate_video() calls, ProgressBridge, or 106-parameter
build_full_args.

Job data is persisted to Redis (wan2gp:job:{id}, TTL 3600s) when
available, with automatic in-memory fallback when Redis is down.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.models.schemas import (
    GenerateRequest,
    JobResponse,
    JobStatus,
    VideoOutput,
)
from app.services.output_manager import OutputManager
from app.services.redis_client import get_redis
from app.services.smart_queue import SmartQueue, TaskCategory
from app.services.wangp_session import (
    build_generation_settings,
    collect_output_files,
    run_generation_async,
)

logger = logging.getLogger(__name__)

# Maximum age for completed/failed jobs before cleanup (seconds)
_JOB_TTL = 3600  # 1 hour

# Redis key prefixes
_REDIS_JOB_PREFIX = "wan2gp:job:"
_REDIS_CANCELLED_KEY = "wan2gp:cancelled"
# Authoritative submission order. See `JobManager._next_seq`.
_REDIS_SEQ_KEY = "wan2gp:job:seq"


class JobManager:
    """Manages the lifecycle of video generation jobs.

    All generation is submitted through SmartQueue for unified
    model-affinity scheduling. The SmartQueue picks the optimal
    task order to minimize GPU model reloads.
    """

    def __init__(
        self,
        output_manager: OutputManager,
        smart_queue: SmartQueue,
        wan2gp_path: str,
        encryption_enabled: bool = False,
        auth_enabled: bool = True,
    ) -> None:
        self._output = output_manager
        self._smart_queue = smart_queue
        self._jobs: dict[str, dict[str, Any]] = {}
        # Submission order, and the ONLY thing `list_jobs` orders on.
        #
        # It used to order on `created_at`, an ISO string off the wall clock,
        # which is wrong in two different ways. Two submits inside one clock
        # tick produce the SAME string -- the Windows timer moves in ~15ms
        # steps, so that is two ordinary API calls, not a stress test -- and
        # sorting on it then fell back to Python's stable order, i.e. INSERTION
        # order, so "most recent first" quietly returned oldest-first for the
        # tied pair. Worse, a wall clock can go BACKWARDS: an NTP correction, a
        # DST change, a VM migration, or somebody fixing a wrong clock. Then the
        # order is not merely tied, it is confidently reversed, and no amount of
        # tie-breaking helps because the primary key itself is lying.
        #
        # So the clock is no longer load-bearing. `created_at` stays for
        # display; the order comes from a counter that only ever goes up.
        self._local_seq = itertools.count(1)
        # Floor under the local counter, raised by every sequence we observe
        # (including ones read back from Redis after a restart), so a process
        # that loses Redis cannot start re-issuing numbers it already used.
        self._seq_floor = 0
        self._cancelled: set[str] = set()
        self._wan2gp_resolved = str(Path(wan2gp_path).resolve())
        self._encryption_enabled = encryption_enabled
        self._auth_enabled = auth_enabled

    # ------------------------------------------------------------------
    # Ownership enforcement
    # ------------------------------------------------------------------

    def is_owner(
        self, job_data: dict[str, Any], requesting_user_id: str | None
    ) -> bool:
        """Return True if the requester is allowed to access this job.

        When auth is ENABLED, the requesting user must be non-empty and must
        match the job owner; a job with no recorded owner is treated as
        inaccessible (fail closed) so a missing user_id never leaks data.

        When auth is DISABLED (local dev / tests), ownership is not enforced
        and all access is allowed.
        """
        if not self._auth_enabled:
            return True
        job_owner = job_data.get("user_id")
        if not requesting_user_id or not job_owner:
            return False
        return job_owner == requesting_user_id

    # ------------------------------------------------------------------
    # Redis persistence helpers
    # ------------------------------------------------------------------

    async def _next_seq(self) -> int:
        """The next submission sequence number. Strictly increasing, always.

        Redis `INCR` is atomic and shared, so it is the authority: it survives a
        restart, and two API workers submitting at the same instant get
        different numbers without coordinating. That is the property the wall
        clock never had.

        Without Redis (local dev, tests, or an outage) it degrades to a process
        counter held above every sequence this process has ever seen. That is
        weaker -- two processes sharing no Redis can collide -- but it is
        strictly better than the clock, and it cannot go backwards.
        """
        r = get_redis()
        if r:
            try:
                seq = int(await r.incr(_REDIS_SEQ_KEY))
                self._note_seq(seq)
                return seq
            except Exception as exc:
                logger.warning("Redis sequence unavailable, using local order: %s", exc)

        seq = max(next(self._local_seq), self._seq_floor + 1)
        self._note_seq(seq)
        return seq

    def _note_seq(self, seq: int) -> None:
        """Remember the highest sequence seen, from any source."""
        if seq > self._seq_floor:
            self._seq_floor = seq

    async def _store_job(self, job_id: str, data: dict[str, Any]) -> None:
        """Store job in Redis (with in-memory fallback)."""
        self._jobs[job_id] = data
        r = get_redis()
        if r:
            try:
                serializable = self._serialize_job(data)
                await r.setex(
                    f"{_REDIS_JOB_PREFIX}{job_id}",
                    _JOB_TTL,
                    json.dumps(serializable, default=str),
                )
            except Exception as exc:
                logger.warning("Redis store failed for job %s: %s", job_id, exc)

    async def _load_job(self, job_id: str) -> dict[str, Any] | None:
        """Load job -- try in-memory first, then Redis."""
        if job_id in self._jobs:
            return self._jobs[job_id]
        r = get_redis()
        if r:
            try:
                raw = await r.get(f"{_REDIS_JOB_PREFIX}{job_id}")
                if raw:
                    data = json.loads(raw)
                    # A job restored after a restart carries a sequence this
                    # process never issued. Raising the floor keeps the local
                    # fallback from re-issuing it if Redis later goes away.
                    self._note_seq(int(data.get("seq") or 0))
                    self._jobs[job_id] = data
                    return data
            except Exception as exc:
                logger.warning("Redis load failed for job %s: %s", job_id, exc)
        return None

    async def _mark_cancelled_redis(self, job_id: str) -> None:
        r = get_redis()
        if r:
            try:
                await r.sadd(_REDIS_CANCELLED_KEY, job_id)
            except Exception as exc:
                logger.warning("Redis cancel mark failed for %s: %s", job_id, exc)

    async def _discard_cancelled_redis(self, job_id: str) -> None:
        r = get_redis()
        if r:
            try:
                await r.srem(_REDIS_CANCELLED_KEY, job_id)
            except Exception as exc:
                logger.warning("Redis cancel discard failed for %s: %s", job_id, exc)

    async def _delete_job_redis(self, job_id: str) -> None:
        r = get_redis()
        if r:
            try:
                await r.delete(f"{_REDIS_JOB_PREFIX}{job_id}")
            except Exception as exc:
                logger.warning("Redis delete failed for job %s: %s", job_id, exc)

    @staticmethod
    def _serialize_job(data: dict[str, Any]) -> dict[str, Any]:
        """Create a JSON-serializable copy of job data."""
        out: dict[str, Any] = {}
        for k, v in data.items():
            if k == "request":
                if hasattr(v, "model_dump"):
                    out[k] = v.model_dump()
                else:
                    out[k] = str(v)
            elif k == "videos":
                out[k] = [
                    vo.model_dump() if hasattr(vo, "model_dump") else vo
                    for vo in (v or [])
                ]
            elif isinstance(v, JobStatus):
                out[k] = v.value
            else:
                out[k] = v
        return out

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def submit(self, request: GenerateRequest, user_id: str | None = None) -> JobResponse:
        """Submit a new generation job.

        The job is enqueued in the SmartQueue and a response with
        status=pending is returned immediately. The SmartQueue worker
        will pick it up based on model-affinity scheduling.

        Args:
            request: The generation request payload.
            user_id: Submitting user identity from the Kong-injected header.
                     Stored on the job and enforced on cancel/list/status.
        """
        job_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        seq = await self._next_seq()

        job_data: dict[str, Any] = {
            "id": job_id,
            "status": JobStatus.pending,
            "progress": 0.0,
            "progress_text": "Queued",
            "output_type": "video",
            "videos": [],
            "result": None,
            "error": None,
            "model_type": request.model_type,
            "created_at": now,
            "seq": seq,
            "request": request,
            "user_id": user_id,  # stored for ownership checks on cancel/list
        }
        if self._encryption_enabled:
            import base64

            from app.services.crypto import JobCrypto
            key = JobCrypto.generate_key()
            job_data["_encryption_key_b64"] = base64.b64encode(key).decode()

        await self._store_job(job_id, job_data)

        # Build the generation settings from the request
        settings = build_generation_settings(request)
        model_key = f"generation:{request.model_type}"

        # Submit to SmartQueue — the async _run_job callable will be
        # picked up by the single GPU worker based on model affinity.
        async def _run_job():
            return await self._execute_generation(job_id, request, settings)

        # Fire-and-forget via SmartQueue
        future = await self._smart_queue.submit_nowait(
            _run_job,
            category=TaskCategory.GENERATION,
            model_key=model_key,
        )

        # Wire up a callback to handle results/errors
        future.add_done_callback(
            lambda f: asyncio.ensure_future(
                self._on_generation_done(job_id, request, f)
            )
        )

        logger.info("Job %s submitted (model_type=%s)", job_id, request.model_type)
        await self._cleanup_old_jobs()

        return self._to_response(job_data)

    async def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Return job data by ID, or None if not found."""
        return await self._load_job(job_id)

    async def get_job_response(
        self, job_id: str, requesting_user_id: str | None = None
    ) -> JobResponse | None:
        """Return a JobResponse for the given ID, or None.

        Args:
            job_id: Job to look up.
            requesting_user_id: Identity of the caller (from X-User-ID header).
                When auth is enabled, a job owned by a different user is
                treated as not found (returns None) to avoid leaking job
                existence.
        """
        job_data = await self._load_job(job_id)
        if job_data is None:
            return None
        if not self.is_owner(job_data, requesting_user_id):
            logger.warning(
                "User %s denied status access to job %s owned by %s",
                requesting_user_id,
                job_id,
                job_data.get("user_id"),
            )
            return None
        return self._to_response(job_data)

    async def cancel_job(self, job_id: str, requesting_user_id: str | None = None) -> bool:
        """Mark a job as cancelled.

        Args:
            job_id: Job to cancel.
            requesting_user_id: Identity of the caller (from X-User-ID header).
                If provided and the job was submitted by a different user,
                returns False (same as not found) to avoid leaking job existence.
        """
        job_data = await self._load_job(job_id)
        if job_data is None:
            return False

        # Ownership check: when auth is enabled, only the submitting user may
        # cancel their own job. Returns False (same as not found) on mismatch
        # to avoid leaking job existence.
        if not self.is_owner(job_data, requesting_user_id):
            logger.warning(
                "User %s attempted to cancel job %s owned by %s",
                requesting_user_id,
                job_id,
                job_data.get("user_id"),
            )
            return False

        if job_data["status"] in (JobStatus.completed, JobStatus.failed):
            return False

        self._cancelled.add(job_id)
        await self._mark_cancelled_redis(job_id)
        job_data["status"] = JobStatus.cancelled
        job_data["progress_text"] = "Cancelled"
        await self._store_job(job_id, job_data)
        logger.info("Job %s cancelled", job_id)
        return True

    def list_jobs(self, requesting_user_id: str | None = None) -> list[dict[str, Any]]:
        """Return jobs visible to the requesting user (most recent first).

        Args:
            requesting_user_id: Identity of the caller. When provided,
                only jobs submitted by that user are returned. Internal
                callers that pass None (no auth context) receive all jobs.
        """
        jobs: Any = self._jobs.values()
        if self._auth_enabled:
            # Auth on: only ever return jobs owned by this exact user. A
            # missing requesting_user_id yields an empty list (fail closed).
            jobs = (
                [j for j in jobs if j.get("user_id") == requesting_user_id]
                if requesting_user_id
                else []
            )
        elif requesting_user_id:
            # Auth off but a user context was supplied: still scope to owner.
            jobs = [j for j in jobs if j.get("user_id") == requesting_user_id]
        return [
            self._to_response(j).model_dump()
            for j in sorted(
                jobs,
                # Sequence only -- see `_next_seq` for why the clock is not
                # trusted here. `created_at` is the last resort for rows
                # written before sequences existed; among themselves it is all
                # they have, and they sort below everything that has one.
                key=lambda x: (int(x.get("seq") or 0), x.get("created_at") or ""),
                reverse=True,
            )
        ]

    # ------------------------------------------------------------------
    # Generation execution (runs inside SmartQueue worker)
    # ------------------------------------------------------------------

    async def _execute_generation(
        self,
        job_id: str,
        request: GenerateRequest,
        settings: dict[str, Any],
    ) -> Any:
        """Run generation via WanGPSession.

        Called from the SmartQueue worker. Uses run_in_executor()
        because session.run_task() is blocking (holds _GENERATION_LOCK).
        """
        job_data = self._jobs.get(job_id)
        if job_data is None:
            raise RuntimeError(f"Job {job_id} not found")

        if job_id in self._cancelled:
            self._cancelled.discard(job_id)
            await self._discard_cancelled_redis(job_id)
            raise RuntimeError("Job cancelled before execution")

        # Update status to running
        job_data["status"] = JobStatus.running
        job_data["progress_text"] = "Starting generation..."
        await self._store_job(job_id, job_data)

        # Snapshot output dirs before generation
        before_files = self._output.snapshot_output_dir()
        wan2gp_output = Path(self._wan2gp_resolved) / "outputs"
        before_wan2gp: set[str] = set()
        if wan2gp_output.exists():
            before_wan2gp = {
                str(p) for p in wan2gp_output.iterdir()
                if p.is_file() and p.suffix in (".mp4", ".webm", ".gif")
            }

        # Run generation via WanGPSession (blocking → run_in_executor).
        #
        # The callback fires on the generation thread, so it does nothing but
        # assign into the dict the status route already reads. It deliberately
        # does NOT call `_store_job`: that is async, and awaiting from the
        # render thread would either deadlock or need a scheduler hop per step.
        # The cost is that a hub restart loses the current step, and the next
        # callback puts it back a second later.
        def _progress(step, total_steps, text) -> None:
            if total_steps:
                job_data["progress"] = max(0.0, min(1.0, float(step or 0) / float(total_steps)))
                job_data["step"] = int(step or 0)
                job_data["total_steps"] = int(total_steps)
            if text:
                job_data["progress_text"] = text

        result = await run_generation_async(settings, on_progress=_progress)

        return {
            "result": result,
            "request": request,
            "before_files": before_files,
            "before_wan2gp": before_wan2gp,
        }

    async def _on_generation_done(
        self,
        job_id: str,
        request: GenerateRequest,
        future: asyncio.Future,
    ) -> None:
        """Callback when a generation future completes."""
        job_data = self._jobs.get(job_id)
        if job_data is None:
            return

        try:
            if future.cancelled():
                job_data["status"] = JobStatus.cancelled
                job_data["progress_text"] = "Cancelled"
                await self._store_job(job_id, job_data)
                return

            exc = future.exception()
            if exc is not None:
                logger.exception("Job %s failed: %s", job_id, exc)
                job_data["status"] = JobStatus.failed
                job_data["error"] = str(exc)
                job_data["progress_text"] = f"Failed: {exc}"
                await self._store_job(job_id, job_data)
                return

            data = future.result()
            self._collect_outputs(
                job_id=job_id,
                request=data["request"],
                gen_result=data["result"],
                before_files=data["before_files"],
                before_wan2gp=data["before_wan2gp"],
            )
            await self._store_job(job_id, job_data)

        except Exception as exc:
            logger.exception("Error in _on_generation_done for job %s", job_id)
            job_data["status"] = JobStatus.failed
            job_data["error"] = str(exc)
            await self._store_job(job_id, job_data)
        finally:
            self._cancelled.discard(job_id)
            await self._discard_cancelled_redis(job_id)

    def _collect_outputs(
        self,
        job_id: str,
        request: GenerateRequest,
        gen_result: Any,
        before_files: set[str],
        before_wan2gp: set[str],
    ) -> None:
        """Collect generated files and update job with video outputs.

        Uses GenerationResult.generated_files from WanGPSession when
        available, falling back to before/after snapshot comparison.
        """
        job_data = self._jobs.get(job_id)
        if job_data is None:
            return

        # Check GenerationResult for errors
        if gen_result is not None and not getattr(gen_result, "success", True):
            errors = getattr(gen_result, "errors", [])
            error_msg = "; ".join(str(e) for e in errors) if errors else "Generation failed"
            job_data["status"] = JobStatus.failed
            job_data["error"] = error_msg
            job_data["progress_text"] = f"Failed: {error_msg}"
            return

        # Try to get files from GenerationResult first (Critic H5 fix)
        result_files = collect_output_files(gen_result) if gen_result is not None else []
        new_files: list[str] = [f["path"] for f in result_files]

        # Fallback: before/after snapshot comparison for wan2gp output dir
        if not new_files:
            wan2gp_output = Path(self._wan2gp_resolved) / "outputs"
            if wan2gp_output.exists():
                after_wan2gp = {
                    str(p) for p in wan2gp_output.iterdir()
                    if p.is_file() and p.suffix in (".mp4", ".webm", ".gif")
                }
                new_files = sorted(after_wan2gp - before_wan2gp)

        videos: list[VideoOutput] = []

        # Check for encryption key
        encryption_key = None
        key_b64 = job_data.get("_encryption_key_b64")
        if key_b64:
            import base64
            encryption_key = base64.b64decode(key_b64)

        for source_path in new_files:
            try:
                if encryption_key and request.scene_id:
                    aad = job_id.encode() if job_id else None
                    info = self._output.encrypt_and_store(
                        source_path, request.scene_id, encryption_key, aad=aad,
                    )
                else:
                    info = self._output.organize_output(
                        source_path=source_path,
                        scene_id=request.scene_id,
                        filename=request.output_filename,
                    )
                videos.append(VideoOutput(
                    filename=info["filename"],
                    url=info["url"],
                    scene_url=info.get("scene_url"),
                    take_number=info.get("take_number"),
                ))
            except Exception as exc:
                logger.warning("Failed to organize output %s: %s", source_path, exc)

        # If no files found from WanGP output, check local new files
        if not videos:
            after_files = self._output.snapshot_output_dir()
            local_new = self._output.collect_new_files(before_files, after_files)
            for fname in local_new:
                local_path = self._output.get_local_path(fname)
                if local_path:
                    videos.append(VideoOutput(
                        filename=fname,
                        url=f"/api/videos/{fname}",
                        scene_url=None,
                        take_number=None,
                    ))

        job_data["videos"] = videos
        job_data["status"] = JobStatus.completed
        job_data["progress"] = 1.0
        job_data["progress_text"] = "Completed"
        logger.info("Job %s completed with %d video(s)", job_id, len(videos))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _to_response(self, job_data: dict[str, Any]) -> JobResponse:
        """Convert internal job dict to a JobResponse."""
        return JobResponse(
            id=job_data["id"],
            status=job_data["status"],
            progress=job_data.get("progress", 0.0),
            progress_text=job_data.get("progress_text", ""),
            step=job_data.get("step"),
            total_steps=job_data.get("total_steps"),
            output_type=job_data.get("output_type", "video"),
            videos=[
                v if isinstance(v, VideoOutput) else VideoOutput(**v)
                for v in job_data.get("videos", [])
            ],
            result=job_data.get("result"),
            error=job_data.get("error"),
            model_type=job_data.get("model_type", "t2v"),
            created_at=job_data.get("created_at", ""),
        )

    async def _cleanup_old_jobs(self) -> None:
        """Remove jobs older than the TTL that are completed or failed."""
        now = time.time()
        to_remove = []
        for jid, jdata in self._jobs.items():
            status = jdata["status"]
            if isinstance(status, str):
                terminal = status in (
                    JobStatus.completed.value,
                    JobStatus.failed.value,
                    JobStatus.cancelled.value,
                )
            else:
                terminal = status in (JobStatus.completed, JobStatus.failed, JobStatus.cancelled)
            if terminal:
                try:
                    created = datetime.fromisoformat(jdata["created_at"])
                    age = now - created.timestamp()
                    if age > _JOB_TTL:
                        to_remove.append(jid)
                except (ValueError, KeyError):
                    pass

        for jid in to_remove:
            del self._jobs[jid]
            self._cancelled.discard(jid)
            await self._delete_job_redis(jid)
            await self._discard_cancelled_redis(jid)

        if to_remove:
            logger.debug("Cleaned up %d old jobs", len(to_remove))
