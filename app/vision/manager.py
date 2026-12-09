"""Vision model manager — load, unload, and run inference.

Shares GPU with Wan2GP generation via engine_lock.
Models are loaded lazily on first request, unloaded before generation.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from app.vision.models import MODEL_REGISTRY, BaseVideoModel

logger = logging.getLogger(__name__)


class VisionModelManager:
    """Manages VideoVision model lifecycle with GPU sharing."""

    def __init__(
        self,
        device: str = "cuda:1",
        models_to_load: str = "molmo2-4b",
        cache_dir: str | None = None,
        stub_mode: bool = False,
    ) -> None:
        self._device = device
        self._model_ids = [m.strip() for m in models_to_load.split(",") if m.strip()]
        # Resolve relative cache_dir against service root
        if cache_dir:
            resolved = Path(cache_dir)
            if not resolved.is_absolute():
                resolved = Path(__file__).resolve().parent.parent.parent / cache_dir
            self._cache_dir = str(resolved)
        else:
            self._cache_dir = None
        self._stub_mode = stub_mode
        self._models: dict[str, BaseVideoModel] = {}
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    async def ensure_loaded(self) -> None:
        """Load all configured models if not already loaded."""
        if self._loaded:
            return
        await self.load_models()

    async def load_models(self) -> None:
        """Load all configured vision models."""
        for model_id in self._model_ids:
            model_class = MODEL_REGISTRY.get(model_id)
            if model_class is None:
                logger.warning("Vision model %s not in registry, skipping", model_id)
                continue

            try:
                instance = model_class(device=self._device, cache_dir=self._cache_dir)

                if self._stub_mode:
                    instance._loaded = True
                    logger.info("Vision model %s loaded in STUB mode", model_id)
                else:
                    await instance.load()
                    logger.info("Vision model %s loaded (stub=%s)", model_id, instance._model is None)

                self._models[model_id] = instance
            except Exception:
                logger.exception("Failed to load vision model %s", model_id)

        self._loaded = True
        logger.info("VisionModelManager ready: %d models", len(self._models))

    async def unload_all(self) -> None:
        """Unload all vision models to free GPU memory for generation."""
        for model_id, model in self._models.items():
            if model.is_loaded and model._model is not None:
                try:
                    await model.unload()
                    logger.info("Vision model %s unloaded", model_id)
                except Exception as e:
                    logger.warning("Failed to unload %s: %s", model_id, e)
        self._loaded = False

    def get_model(self, model_id: str) -> BaseVideoModel | None:
        return self._models.get(model_id)

    def list_models(self) -> list[dict[str, Any]]:
        result = []
        for model_id in self._model_ids:
            instance = self._models.get(model_id)
            result.append({
                "model_id": model_id,
                "loaded": instance is not None and instance.is_loaded,
                "has_weights": instance is not None and instance._model is not None,
                "device": instance.device if instance else self._device,
            })
        return result

    async def inference(
        self, model_id: str, video_path: str, query: str, **kwargs: Any
    ) -> dict[str, Any]:
        """Run inference on a video.  Loads model if needed."""
        if not self._loaded:
            await self.ensure_loaded()

        model = self._models.get(model_id)
        if model is None:
            return {"error": f"Model '{model_id}' not available"}

        start = time.time()
        result = await model.inference(video_path, query, **kwargs)
        result["processing_time"] = round(time.time() - start, 2)
        return result

    async def classify_image(
        self,
        model_id: str,
        image: Any,
        taxonomy_tags: list[str] | None = None,
        taxonomy_materials: list[str] | None = None,
        taxonomy_functions: list[str] | None = None,
        query: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Classify a PIL Image using a specific model with taxonomy constraints."""
        if not self._loaded:
            await self.ensure_loaded()

        model = self._models.get(model_id)
        if model is None:
            return {"error": f"Model '{model_id}' not available", "model_id": model_id}

        start = time.time()
        result = await model.inference_image(
            image=image,
            taxonomy_tags=taxonomy_tags,
            taxonomy_materials=taxonomy_materials,
            taxonomy_functions=taxonomy_functions,
            query=query,
            **kwargs,
        )
        result["processing_time"] = round(time.time() - start, 2)
        return result

    async def benchmark_image(
        self,
        image: Any,
        taxonomy_tags: list[str] | None = None,
        taxonomy_materials: list[str] | None = None,
        taxonomy_functions: list[str] | None = None,
        query: str = "",
        model_ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Run all (or specified) models on the same image for comparison."""
        if not self._loaded:
            await self.ensure_loaded()

        target_ids = model_ids if model_ids else list(self._models.keys())
        results = []

        for mid in target_ids:
            model = self._models.get(mid)
            if model is None:
                results.append({
                    "model_id": mid,
                    "error": f"Model '{mid}' not available",
                    "processing_time": 0.0,
                })
                continue

            start = time.time()
            result = await model.inference_image(
                image=image,
                taxonomy_tags=taxonomy_tags,
                taxonomy_materials=taxonomy_materials,
                taxonomy_functions=taxonomy_functions,
                query=query,
                **kwargs,
            )
            result["processing_time"] = round(time.time() - start, 2)
            results.append(result)

        return results
