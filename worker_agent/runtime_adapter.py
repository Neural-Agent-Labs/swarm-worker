"""RuntimeAdapter protocol — any inference runtime implements this interface."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass
class JobStatus:
    state: str  # "pending", "running", "completed", "failed"
    progress: float = 0.0
    step: int | None = None
    total_steps: int | None = None
    error: str | None = None

    @property
    def is_done(self) -> bool:
        return self.state in ("completed", "failed")


@dataclass
class GPUInfo:
    # nvidia-smi's own index. Carried because ranking by VRAM reorders the
    # list, so a position in it identifies nothing. `selected_gpus` accepts it
    # as a selector; it is NEVER handed to CUDA, whose indices are a different
    # namespace -- see the note at the top of `worker_agent/gpu.py`.
    index: int = 0
    model: str = "Unknown"
    vram_mb: int = 0
    driver_version: str = ""
    cuda_version: str = ""
    compute_cap: str = ""
    # `GPU-<uuid>`, the one name for a card that does not depend on enumeration
    # order. `CUDA_VISIBLE_DEVICES` accepts it, and so does `nvidia-smi -i`, so
    # it is what selection and pinning are keyed on -- see `selected_gpus`.
    uuid: str = ""


@runtime_checkable
class RuntimeAdapter(Protocol):
    async def submit(self, job_type: str, params: dict) -> str: ...
    async def status(self, job_id: str) -> JobStatus: ...
    async def cancel(self, job_id: str) -> None: ...
    async def result_path(self, job_id: str) -> Path: ...
    def capabilities(self) -> list[str]: ...
    def gpu_info(self) -> GPUInfo: ...


# Optional extension for text-based results (LLM)
class TextRuntimeAdapter(RuntimeAdapter, Protocol):
    async def result_text(self, job_id: str) -> str: ...


# Optional extension for runtimes producing structured metadata
# alongside the binary result (e.g. ACE-Step BPM + splice points).
class MetadataRuntimeAdapter(RuntimeAdapter, Protocol):
    async def result_metadata(self, job_id: str) -> dict: ...
