"""Inpaint pipeline manager — load, unload, and run SD-XL inpainting.

Shares GPU with Wan2GP generation and vision via engine_lock.
Model is loaded lazily on first request, can be unloaded to free VRAM.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


class InpaintPipelineManager:
    """Manages SD-XL Inpaint model lifecycle with GPU sharing."""

    DEFAULT_MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

    def __init__(
        self,
        device: str,
        model_id: str | None = None,
        cache_dir: str | None = None,
        stub_mode: bool = False,
    ) -> None:
        self._device = device
        self._model_id = model_id or self.DEFAULT_MODEL
        # Resolve relative cache_dir against service root
        if cache_dir:
            resolved = Path(cache_dir)
            if not resolved.is_absolute():
                resolved = Path(__file__).resolve().parent.parent.parent / cache_dir
            self._cache_dir = str(resolved)
        else:
            self._cache_dir = None
        self._stub_mode = stub_mode
        self._pipeline = None
        self._loaded = False

    @property
    def is_available(self) -> bool:
        """Whether the pipeline is ready for inference."""
        return self._loaded

    @property
    def model_id(self) -> str:
        """The model identifier in use."""
        return self._model_id

    def ensure_loaded(self) -> bool:
        """Load the pipeline if not already loaded.

        Returns True if ready, False if model unavailable.
        """
        if self._loaded:
            return True
        if self._stub_mode:
            self._loaded = True
            logger.info("Inpaint pipeline loaded in STUB mode")
            return True
        try:
            import torch
            from diffusers import AutoPipelineForInpainting

            logger.info(
                "Loading inpaint model %s on %s ...", self._model_id, self._device
            )
            self._pipeline = AutoPipelineForInpainting.from_pretrained(
                self._model_id,
                torch_dtype=torch.float16,
                cache_dir=self._cache_dir,
            ).to(self._device)
            self._loaded = True
            logger.info("Inpaint pipeline ready on %s", self._device)
            return True
        except Exception:
            logger.exception("Inpaint model not available")
            return False

    def inpaint(
        self,
        image: Image.Image,
        mask: Image.Image,
        prompt: str = "",
        negative_prompt: str = "",
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        width: int | None = None,
        height: int | None = None,
        seed: int | None = None,
    ) -> tuple[Image.Image, int]:
        """Run inpainting on an image with a mask.

        Args:
            image: Source RGB image.
            mask: Grayscale mask (white = inpaint region).
            prompt: Text prompt for inpainted content.
            negative_prompt: Negative prompt.
            num_inference_steps: Denoising steps (1-100).
            guidance_scale: Classifier-free guidance scale (1.0-20.0).
            width: Output width (resizes input if provided).
            height: Output height (resizes input if provided).
            seed: RNG seed for reproducibility. Random if None.

        Returns:
            Tuple of (result_image, seed_used).

        Raises:
            RuntimeError: If pipeline is not loaded.
        """
        if self._stub_mode:
            w = width or image.width
            h = height or image.height
            return Image.new("RGB", (w, h), (128, 128, 128)), seed or 42

        if not self._pipeline:
            raise RuntimeError("Pipeline not loaded — call ensure_loaded() first")

        import torch

        generator = torch.Generator(device=self._device)
        if seed is not None:
            generator.manual_seed(seed)
        else:
            seed = generator.seed()

        # Resize inputs if explicit dimensions requested
        if width and height:
            image = image.resize((width, height), Image.LANCZOS)
            mask = mask.resize((width, height), Image.NEAREST)

        result = self._pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            mask_image=mask,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]

        return result, seed


    def inpaint_batch(
        self,
        items: list[dict],
        num_inference_steps: int = 25,
        guidance_scale: float = 7.5,
        width: int | None = None,
        height: int | None = None,
        seed: int = -1,
    ) -> list[tuple[Image.Image, int]]:
        """Process multiple inpaint requests sequentially under one model load.

        Each item dict has keys:
            image (PIL Image), mask (PIL Image), prompt (str), negative_prompt (str).

        Seeds are assigned sequentially: base_seed, base_seed+1, ...
        If seed is -1 (default), a random base seed is chosen.

        Returns:
            List of (result_image, seed_used) tuples.

        Raises:
            RuntimeError: If pipeline cannot be loaded.
        """
        if not items:
            return []

        if not self.ensure_loaded():
            raise RuntimeError("Pipeline not available — ensure_loaded() failed")

        # Determine base seed
        if seed == -1:
            if self._stub_mode:
                base_seed = 42
            else:
                import torch
                base_seed = torch.Generator(device=self._device).seed()
        else:
            base_seed = seed

        results: list[tuple[Image.Image, int]] = []
        for i, item in enumerate(items):
            current_seed = base_seed + i
            result_img, used_seed = self.inpaint(
                image=item["image"],
                mask=item["mask"],
                prompt=item.get("prompt", ""),
                negative_prompt=item.get("negative_prompt", ""),
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                seed=current_seed,
            )
            results.append((result_img, used_seed))

        logger.info("Batch inpaint completed: %d items", len(results))
        return results

    def unload(self) -> None:
        """Free GPU memory by unloading the pipeline."""
        if self._pipeline is not None:
            del self._pipeline
            self._pipeline = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info("Inpaint pipeline unloaded")
        self._loaded = False
