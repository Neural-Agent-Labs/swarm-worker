"""Enhance manager — load, unload, and run RIFE + Real-ESRGAN.

Shares GPU with Wan2GP generation via engine_lock.
Models are loaded lazily on first request, unloaded before generation.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.enhance.esrgan_model import ESRGANModel
from app.enhance.esrgan_model import packages_installed as _esrgan_packages_installed
from app.enhance.rife_model import RIFEModel

if TYPE_CHECKING:
    from PIL import Image as PILImage

logger = logging.getLogger(__name__)


def _ffmpeg_available() -> bool:
    """Check if ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


def _ffprobe_fps(video_path: str) -> float:
    """Probe a video file for its frame rate using ffprobe.

    Falls back to 16.0 if ffprobe is unavailable or fails.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=r_frame_rate",
                "-of", "csv=p=0",
                video_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            fps_str = result.stdout.strip()
            if "/" in fps_str:
                num, den = fps_str.split("/")
                if float(den) == 0:
                    return 16.0
                return max(float(num) / float(den), 1.0)
            return max(float(fps_str), 1.0)
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        pass
    return 16.0


def _extract_frames_ffmpeg(video_path: str, output_dir: str) -> tuple[int, float]:
    """Extract all frames from a video using ffmpeg.

    Args:
        video_path: Path to input video.
        output_dir: Directory to write frame PNGs.

    Returns:
        Tuple of (frame_count, original_fps).
    """
    fps = _ffprobe_fps(video_path)

    subprocess.run(
        [
            "ffmpeg",
            "-i", video_path,
            "-vsync", "0",
            os.path.join(output_dir, "%06d.png"),
        ],
        capture_output=True,
        timeout=120,
        check=True,
    )

    frame_count = len([f for f in os.listdir(output_dir) if f.endswith(".png")])
    return frame_count, fps


def _extract_frames_pil(video_path: str, output_dir: str) -> tuple[int, float]:
    """Extract frames using imageio (fallback when ffmpeg unavailable).

    Returns:
        Tuple of (frame_count, estimated_fps).
    """
    import imageio.v3 as iio

    frames = iio.imread(video_path, plugin="pyav")
    fps = 16.0  # default estimate

    # Try to get fps from metadata
    try:
        meta = iio.immeta(video_path, plugin="pyav")
        fps = meta.get("fps", 16.0)
    except Exception:
        pass

    from PIL import Image as PILImage

    for i, frame in enumerate(frames):
        img = PILImage.fromarray(frame)
        img.save(os.path.join(output_dir, f"{i + 1:06d}.png"))

    return len(frames), fps


def _assemble_video_ffmpeg(
    frames_dir: str,
    output_path: str,
    fps: int,
) -> None:
    """Assemble frames back into a video using ffmpeg.

    Args:
        frames_dir: Directory with sequentially numbered PNG frames.
        output_path: Output video path.
        fps: Target frame rate.
    """
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate", str(fps),
            "-i", os.path.join(frames_dir, "%06d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            output_path,
        ],
        capture_output=True,
        timeout=120,
        check=True,
    )


def _assemble_video_imageio(
    frames_dir: str,
    output_path: str,
    fps: int,
) -> None:
    """Assemble frames into a video using imageio (fallback)."""
    import imageio.v3 as iio
    import numpy as np
    from PIL import Image as PILImage

    frame_files = sorted(
        [f for f in os.listdir(frames_dir) if f.endswith(".png")]
    )

    frames = []
    for fname in frame_files:
        img = PILImage.open(os.path.join(frames_dir, fname)).convert("RGB")
        frames.append(np.array(img))

    iio.imwrite(
        output_path,
        np.stack(frames),
        fps=fps,
        codec="libx264",
        plugin="pyav",
    )


class EnhanceManager:
    """Manages RIFE + Real-ESRGAN model lifecycle with GPU sharing."""

    def __init__(
        self,
        device: str = "cuda:1",
        cache_dir: str | None = None,
        stub_mode: bool = False,
    ) -> None:
        self._device = device
        # Resolve relative cache_dir against service root
        if cache_dir:
            resolved = Path(cache_dir)
            if not resolved.is_absolute():
                resolved = Path(__file__).resolve().parent.parent.parent / cache_dir
            self._cache_dir = str(resolved)
        else:
            self._cache_dir = None
        self._stub_mode = stub_mode
        self._rife = RIFEModel(device=device, cache_dir=self._cache_dir)
        self._esrgan = ESRGANModel(device=device, cache_dir=self._cache_dir)
        self._output_dir = str(
            Path(__file__).resolve().parent.parent.parent / "output" / "enhanced"
        )
        os.makedirs(self._output_dir, exist_ok=True)

    @property
    def rife_loaded(self) -> bool:
        return self._rife.is_loaded

    @property
    def esrgan_loaded(self) -> bool:
        return self._esrgan.is_loaded

    async def ensure_rife_loaded(self) -> None:
        """Load RIFE model if not already loaded."""
        if self._rife.is_loaded:
            return
        if self._stub_mode:
            self._rife._loaded = True
            logger.info("RIFE loaded in STUB mode")
        else:
            self._rife.load(self._device)

    async def ensure_esrgan_loaded(self) -> None:
        """Load Real-ESRGAN model if not already loaded."""
        if self._esrgan.is_loaded:
            return
        if self._stub_mode:
            self._esrgan._loaded = True
            logger.info("Real-ESRGAN loaded in STUB mode")
        else:
            self._esrgan.load(self._device)

    async def unload_all(self) -> None:
        """Free all GPU memory by unloading both models."""
        if self._rife.is_loaded:
            self._rife.unload()
            logger.info("RIFE model unloaded")
        if self._esrgan.is_loaded:
            self._esrgan.unload()
            logger.info("Real-ESRGAN model unloaded")

    def _interpolate_video_sync(
        self,
        input_path: str,
        target_fps: int,
        output_path: str | None,
    ) -> dict[str, Any]:
        """Synchronous body of interpolate_video — runs in a thread pool.

        Kept separate so the async caller can dispatch via asyncio.to_thread
        without blocking the event loop during frame extraction, RIFE inference,
        and frame assembly (which can take several minutes for large videos).
        """
        from PIL import Image as PILImage

        start = time.time()
        use_ffmpeg = _ffmpeg_available()

        with tempfile.TemporaryDirectory(prefix="rife_in_") as in_dir, \
             tempfile.TemporaryDirectory(prefix="rife_out_") as out_dir:

            # Extract frames
            if use_ffmpeg:
                original_frames, original_fps = _extract_frames_ffmpeg(input_path, in_dir)
            else:
                original_frames, original_fps = _extract_frames_pil(input_path, in_dir)

            if original_frames < 2:
                raise ValueError(
                    f"Video has fewer than 2 frames ({original_frames}), "
                    "cannot interpolate"
                )

            # Calculate multiplier
            fps_multiplier = max(1, round(target_fps / original_fps))
            num_mid = fps_multiplier - 1  # intermediate frames per pair

            # Read extracted frames
            frame_files = sorted(
                [f for f in os.listdir(in_dir) if f.endswith(".png")]
            )
            frames = [
                PILImage.open(os.path.join(in_dir, f)).convert("RGB")
                for f in frame_files
            ]

            # Generate interpolated sequence
            out_idx = 1
            for i in range(len(frames) - 1):
                # Write original frame
                frames[i].save(os.path.join(out_dir, f"{out_idx:06d}.png"))
                out_idx += 1

                if num_mid > 0:
                    # Generate intermediate frames
                    mid_frames = self._rife.interpolate_frames(
                        frames[i], frames[i + 1], num_mid=num_mid,
                    )
                    for mf in mid_frames:
                        mf.save(os.path.join(out_dir, f"{out_idx:06d}.png"))
                        out_idx += 1

            # Write last frame
            frames[-1].save(os.path.join(out_dir, f"{out_idx:06d}.png"))

            output_frames = out_idx

            # Determine output path
            if output_path is None:
                stem = Path(input_path).stem
                output_path = os.path.join(
                    self._output_dir,
                    f"{stem}_interpolated_{target_fps}fps.mp4",
                )

            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Assemble output video
            if use_ffmpeg:
                _assemble_video_ffmpeg(out_dir, output_path, target_fps)
            else:
                _assemble_video_imageio(out_dir, output_path, target_fps)

        processing_time = round(time.time() - start, 2)

        return {
            "output_path": output_path,
            "original_fps": round(original_fps, 2),
            "target_fps": target_fps,
            "original_frames": original_frames,
            "output_frames": output_frames,
            "processing_time": processing_time,
        }

    async def interpolate_video(
        self,
        input_path: str,
        target_fps: int = 30,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """Interpolate a video to a higher frame rate using RIFE.

        Extracts frames, generates intermediate frames between each
        consecutive pair, and reassembles into a video at target_fps.

        The synchronous work (ffmpeg subprocess, PIL frame I/O, RIFE
        inference) runs in a thread pool via asyncio.to_thread so the
        event loop remains responsive to health checks and other requests
        during what can be a multi-minute operation.

        Args:
            input_path: Path to input video file.
            target_fps: Desired output frame rate.
            output_path: Output video path. Auto-generated if None.

        Returns:
            Dict with output_path, fps info, frame counts, processing_time.
        """
        import asyncio

        await self.ensure_rife_loaded()
        return await asyncio.to_thread(
            self._interpolate_video_sync, input_path, target_fps, output_path
        )

    def _upscale_video_sync(
        self,
        input_path: str,
        scale_factor: int,
        output_path: str | None,
    ) -> dict[str, Any]:
        """Synchronous body of upscale_video — runs in a thread pool.

        Kept separate so the async caller can dispatch via asyncio.to_thread
        without blocking the event loop during frame extraction, ESRGAN
        inference, and frame assembly.
        """
        from PIL import Image as PILImage

        start = time.time()
        use_ffmpeg = _ffmpeg_available()

        with tempfile.TemporaryDirectory(prefix="esrgan_in_") as in_dir, \
             tempfile.TemporaryDirectory(prefix="esrgan_out_") as out_dir:

            # Extract frames
            if use_ffmpeg:
                frame_count, fps = _extract_frames_ffmpeg(input_path, in_dir)
            else:
                frame_count, fps = _extract_frames_pil(input_path, in_dir)

            if frame_count == 0:
                raise ValueError("Video has no frames")

            # Get original resolution from first frame
            frame_files = sorted(
                [f for f in os.listdir(in_dir) if f.endswith(".png")]
            )
            first_frame = PILImage.open(os.path.join(in_dir, frame_files[0]))
            orig_w, orig_h = first_frame.size
            first_frame.close()

            # Upscale each frame
            for fname in frame_files:
                frame = PILImage.open(os.path.join(in_dir, fname)).convert("RGB")
                upscaled = self._esrgan.upscale_image(frame, scale=scale_factor)
                upscaled.save(os.path.join(out_dir, fname))

            # Get output resolution
            out_first = PILImage.open(os.path.join(out_dir, frame_files[0]))
            out_w, out_h = out_first.size
            out_first.close()

            # Determine output path
            if output_path is None:
                stem = Path(input_path).stem
                output_path = os.path.join(
                    self._output_dir,
                    f"{stem}_upscaled_{scale_factor}x.mp4",
                )

            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # Assemble output video
            if use_ffmpeg:
                _assemble_video_ffmpeg(out_dir, output_path, int(fps))
            else:
                _assemble_video_imageio(out_dir, output_path, int(fps))

        processing_time = round(time.time() - start, 2)

        return {
            "output_path": output_path,
            "scale_factor": scale_factor,
            "original_resolution": f"{orig_w}x{orig_h}",
            "output_resolution": f"{out_w}x{out_h}",
            "processing_time": processing_time,
        }

    async def upscale_video(
        self,
        input_path: str,
        scale_factor: int = 2,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """Upscale a video using Real-ESRGAN.

        Extracts frames, upscales each frame, and reassembles into
        a video preserving the original frame rate.

        The synchronous work (ffmpeg subprocess, PIL frame I/O, ESRGAN
        inference) runs in a thread pool via asyncio.to_thread so the
        event loop remains responsive during what can be a multi-minute
        operation.

        Args:
            input_path: Path to input video file.
            scale_factor: Upscaling factor (2 or 4).
            output_path: Output video path. Auto-generated if None.

        Returns:
            Dict with output_path, scale info, resolutions, processing_time.
        """
        import asyncio

        await self.ensure_esrgan_loaded()
        return await asyncio.to_thread(
            self._upscale_video_sync, input_path, scale_factor, output_path
        )

    async def upscale_image(
        self,
        image: PILImage.Image,
        scale_factor: int = 2,
    ) -> dict[str, Any]:
        """Upscale a single standalone image using Real-ESRGAN.

        Shares the exact same lazily-loaded ``ESRGANModel`` instance
        (``self._esrgan``) as ``upscale_video`` — whichever path (image or
        video) requests the model first loads it; the other reuses it. No
        second model instance, no double VRAM cost.

        Args:
            image: Input PIL Image (RGB).
            scale_factor: Upscaling factor (2 or 4).

        Returns:
            Dict with the upscaled PIL Image plus original/output
            resolutions and processing_time (resolutions let the caller bill
            by output megapixels without re-decoding the image).
        """
        import asyncio

        await self.ensure_esrgan_loaded()
        start = time.time()
        orig_w, orig_h = image.size
        upscaled = await asyncio.to_thread(
            self._esrgan.upscale_image, image, scale_factor
        )
        out_w, out_h = upscaled.size
        # Honest model label: after ensure_esrgan_loaded() above, self._esrgan
        # either holds a real RealESRGANer (_model is not None) or fell back
        # to a PIL LANCZOS resize (_model stays None — see
        # ESRGANModel.load()'s except ImportError branch, or explicit
        # stub_mode). Callers (the /enhance/image endpoint, and the
        # enhance_runtime adapter's billing metadata) must not report
        # "realesrgan" for a resize that never touched the real model.
        model_label = "realesrgan" if self._esrgan._model is not None else "lanczos-stub"
        return {
            "image": upscaled,
            "original_width": orig_w,
            "original_height": orig_h,
            "width": out_w,
            "height": out_h,
            "scale_factor": scale_factor,
            "processing_time": round(time.time() - start, 2),
            "model": model_label,
        }

    def list_capabilities(self) -> list[dict[str, Any]]:
        """List available enhancement capabilities and their status."""
        return [
            {
                "name": "rife",
                "description": "RIFE frame interpolation — increase video FPS",
                "loaded": self._rife.is_loaded,
                "stub_mode": self._stub_mode,
                "device": self._device,
            },
            {
                "name": "realesrgan",
                "description": "Real-ESRGAN upscaling — increase video resolution",
                "loaded": self._esrgan.is_loaded,
                "stub_mode": self._stub_mode,
                "device": self._device,
                # True iff realesrgan+basicsr are importable — i.e. whether
                # a real upscale is even possible, independent of whether
                # the model has been loaded yet. Distinct from stub_mode
                # (constructor flag): a deploy can have stub_mode=False and
                # STILL silently resize via LANCZOS if these packages are
                # simply not installed (see esrgan_model.packages_installed
                # docstring). Callers billing by output megapixels — see
                # runtimes/enhance_runtime.py — must gate on this too, not
                # just stub_mode.
                "real_model_available": _esrgan_packages_installed(),
            },
        ]
