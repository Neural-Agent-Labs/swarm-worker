"""Base class for video analysis models.

ALL torch imports are lazy (inside methods), so the service starts without GPU.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseVideoModel(ABC):
    """Abstract base for video analysis models.

    Subclasses must define a ``MODEL_ID`` class attribute (e.g. ``"molmo2-4b"``).
    """

    MODEL_ID: str = "unknown"

    def __init__(self, model_name: str, device: str = "cuda", **kwargs: Any):
        self.model_name = model_name
        self.device = device
        self.cache_dir: str | None = kwargs.get("cache_dir")
        self._loaded = False
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    async def load(self) -> None:
        """Load model weights. Must set self._loaded = True on success."""
        ...

    async def unload(self) -> None:
        """Unload model to free VRAM. Override for custom cleanup."""
        if self._model is not None:
            try:
                import torch
                del self._model
                self._model = None
                torch.cuda.empty_cache()
            except ImportError:
                self._model = None
        self._loaded = False

    @abstractmethod
    async def inference(self, video_path: str, query: str, **kwargs: Any) -> dict[str, Any]:
        """Run inference on a video."""
        ...

    def _build_stub_response(
        self, query: str, video_path: str, **extra_fields: Any
    ) -> dict[str, Any]:
        """Build a standard stub response when the model is not loaded.

        Subclasses can pass additional fields via ``extra_fields`` to include
        model-specific keys (e.g. ``artifacts=[]``, ``consistency_score=0.0``).
        """
        result: dict[str, Any] = {
            "text": f"Stub mode -- {self.MODEL_ID} model not loaded (missing torch/transformers)",
            "description": "Stub mode -- install GPU dependencies to enable real inference",
        }
        result.update(extra_fields)
        return {
            "model": self.MODEL_ID,
            "mode": "stub",
            "query": query,
            "video_path": video_path,
            "result": result,
        }

    async def inference_image(
        self,
        image: Any,
        taxonomy_tags: list[str] | None = None,
        taxonomy_materials: list[str] | None = None,
        taxonomy_functions: list[str] | None = None,
        query: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Classify a single PIL Image using taxonomy constraints.

        Subclasses should override this for model-specific prompting.
        Default implementation returns a stub response.
        """
        return {
            "model_id": self.MODEL_ID,
            "matched_categories": [],
            "matched_materials": [],
            "matched_functions": [],
            "confidence": 0.0,
            "caption": f"Stub — {self.MODEL_ID} does not implement image classification",
            "raw_output": "",
            "detections": [],
        }

    async def batch_inference(self, tasks: list[dict]) -> list[dict]:
        """Run batch inference. Default: sequential."""
        results = []
        for task in tasks:
            result = await self.inference(
                video_path=task["video_url"],
                query=task["query"],
                **task.get("params", {}),
            )
            results.append(result)
        return results
