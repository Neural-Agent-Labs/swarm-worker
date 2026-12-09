"""Thin FastAPI service wrapping ACE-Step 1.5-XL for the wan2gp worker.

All model, CUDA and DF11 concerns live in services.pipeline_v15. This module
owns only the HTTP contract, job bookkeeping, GPU serialization, splice-point
detection and Opus transcoding. It imports neither torch nor acestep.

Modes map to ACE-Step 1.5 task types in pipeline_v15:
  text2music / audio2audio(cover) / edit(cover) / repaint / retake
"""
from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from services import pipeline_v15
from services.beat_planner import detect_splice_points

OUTPUT_DIR = Path(os.environ.get("ACE_STEP_OUTPUT_DIR", "./output/acestep"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_jobs: dict[str, dict] = {}
# Serialize generation: one ACE-Step 1.5-XL inference saturates a 16 GB card,
# so queue concurrent /generate calls behind this lock instead of OOM'ing.
_GPU_LOCK = asyncio.Lock()

Mode = Literal["text2music", "audio2audio", "edit", "repaint", "retake"]


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Load the model in a background task so the server accepts connections
    immediately. /health reports liveness; /ready reports model readiness.
    The first cold load can take many minutes (torch.compile kernel build)."""
    if os.environ.get("ACE_STEP_PREWARM", "1") != "0":

        async def _prewarm() -> None:
            loop = asyncio.get_running_loop()
            try:
                await loop.run_in_executor(None, pipeline_v15.get_pipeline)
                print("[acestep] pipeline pre-warmed", flush=True)
            except Exception as exc:
                print(f"[acestep] pre-warm failed (retry on first job): {exc}",
                      flush=True)

        app.state.prewarm_task = asyncio.create_task(_prewarm())
    yield


app = FastAPI(title="ace-step-v15-service", lifespan=_lifespan)


class GenerateRequest(BaseModel):
    caption: str = ""
    lyrics: str = ""
    duration_secs: float = 120.0
    seed: int = -1
    mode: Mode = "text2music"

    bpm: int | None = None
    keyscale: str = ""
    instrumental: bool = False
    inference_steps: int = 8
    guidance_scale: float = 7.0

    # cover / repaint inputs
    src_audio_path: str | None = None
    ref_audio_input: str | None = None
    ref_audio_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    repaint_start: float = 0.0
    repaint_end: float = -1.0

    @model_validator(mode="after")
    def _check_mode_requirements(self) -> GenerateRequest:
        if self.mode in ("text2music", "audio2audio") and not self.caption.strip():
            raise ValueError("caption is required for text2music/audio2audio")
        if self.mode in ("audio2audio", "edit", "repaint") and not self.src_audio_path:
            raise ValueError(f"src_audio_path is required for {self.mode}")
        if self.mode == "repaint" and self.repaint_end >= 0 \
                and self.repaint_end <= self.repaint_start:
            raise ValueError("repaint_end must be greater than repaint_start")
        return self


class GenerateResponse(BaseModel):
    job_id: str


class StatusResponse(BaseModel):
    state: str
    progress: float = 0.0
    output_path: str | None = None
    sidecar: dict | None = None
    error: str | None = None


@app.get("/health")
def health() -> dict:
    """Liveness: the process is up. Does not imply the model is loaded."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """Readiness: 200 only once the model is loaded onto the GPU; 503 while
    it is still downloading / compiling."""
    if not pipeline_v15.is_loaded():
        raise HTTPException(503, "pipeline still loading")
    return {"status": "ready"}


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "state": "pending", "progress": 0.0, "output_path": None,
        "sidecar": None, "error": None,
    }
    asyncio.create_task(_run_job(job_id, req))
    return GenerateResponse(job_id=job_id)


def _compress_to_opus(src_path: Path) -> Path:
    """Transcode the FLAC render to OGG/Opus 96 kbps - ~10x smaller, sounds
    indistinguishable for ambient music. Falls back to the source file if
    ffmpeg is unavailable or fails."""
    import shutil
    import subprocess

    ogg_path = src_path.with_suffix(".ogg")
    ffmpeg = (
        os.environ.get("FFMPEG_BIN")
        or shutil.which("ffmpeg")
        or next(
            (p for p in (r"B:\Soft\ffmpeg.exe", "/usr/bin/ffmpeg",
                         "/usr/local/bin/ffmpeg") if Path(p).exists()),
            None,
        )
    )
    if ffmpeg is None:
        return src_path
    try:
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(src_path),
             "-c:a", "libopus", "-b:a", "96k", "-vbr", "on",
             "-application", "audio", str(ogg_path)],
            check=True, timeout=60,
        )
        try:
            src_path.unlink()
        except OSError:
            pass
        return ogg_path
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return src_path


async def _run_job(job_id: str, req: GenerateRequest) -> None:
    job = _jobs[job_id]
    out_path = OUTPUT_DIR / f"{job_id}.flac"
    loop = asyncio.get_running_loop()
    try:
        async with _GPU_LOCK:
            if job["state"] == "cancelled":
                return
            job["state"] = "running"
            await loop.run_in_executor(
                None, lambda: pipeline_v15.generate(req.model_dump(), out_path))
        if job["state"] == "cancelled":
            return
        # Splice detection runs on the lossless FLAC before transcoding;
        # beat detection on Opus would degrade.
        sidecar = detect_splice_points(out_path)
        served_path = await loop.run_in_executor(None, _compress_to_opus, out_path)
        job["sidecar"] = {
            "bpm": sidecar.bpm,
            "splice_in_candidates": sidecar.splice_in_candidates,
            "splice_out_candidates": sidecar.splice_out_candidates,
            # Measured length of the rendered audio, not the requested value -
            # ACE-Step does not guarantee exact duration. Falls back to the
            # request only if measurement is unavailable.
            "duration_secs": getattr(sidecar, "duration", 0.0) or req.duration_secs,
            "mode": req.mode,
        }
        job["output_path"] = str(served_path)
        job["progress"] = 1.0
        job["state"] = "completed"
    except Exception as e:
        import traceback as _tb

        print(f"[acestep] _run_job {job_id} failed:\n{_tb.format_exc()}",
              flush=True)
        job["state"] = "failed"
        job["error"] = f"{type(e).__name__}: {e}"


@app.get("/status/{job_id}", response_model=StatusResponse)
def status(job_id: str) -> StatusResponse:
    if job_id not in _jobs:
        raise HTTPException(404, "unknown job")
    return StatusResponse(**_jobs[job_id])


@app.post("/cancel/{job_id}")
def cancel(job_id: str) -> dict:
    if job_id not in _jobs:
        raise HTTPException(404, "unknown job")
    _jobs[job_id]["state"] = "cancelled"
    return {"ok": True}
