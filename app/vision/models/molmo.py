"""Molmo 2 (4B) — video artifact detection and spatial quality analysis.

Model: allenai/Molmo2-4B (SigLIP 2 vision backbone)
Supports: video, multi-image, single image understanding + grounding.
ALL torch/transformers imports are LAZY (inside methods only).
"""
from __future__ import annotations

import logging
from typing import Any

from .base import BaseVideoModel

logger = logging.getLogger(__name__)


class MolmoModel(BaseVideoModel):
    """Molmo 2 (4B) for video artifact detection and quality analysis.

    Loading strategy (tries in order):
      1. float16 (~9GB VRAM)
      2. 8-bit quantization via bitsandbytes (~5GB VRAM) — fallback for OOM/pagefile errors
      3. CPU offload with float16 — last resort
    Falls back to stub mode if torch/transformers not installed.
    """

    MODEL_ID = "molmo2-4b"

    def __init__(
        self,
        model_name: str = "allenai/Molmo2-4B",
        device: str = "cuda:1",
        **kwargs: Any,
    ):
        super().__init__(model_name=model_name, device=device, **kwargs)
        self._processor = None

    async def load(self) -> None:
        """Load Molmo2-4B model in float16 (~9GB VRAM)."""
        try:
            import torch

            # Molmo2's custom code expects make_batched_metadata which was
            # renamed/removed in transformers 4.50+.  Provide a shim.
            try:
                from transformers.video_utils import make_batched_metadata  # noqa: F401
            except ImportError:
                import transformers.video_utils as _vu
                if not hasattr(_vu, "make_batched_metadata"):
                    def _stub_make_batched_metadata(*a, **kw):
                        return []
                    _vu.make_batched_metadata = _stub_make_batched_metadata
                    logger.info("Patched transformers.video_utils.make_batched_metadata shim")

            # The model class is imported here only to fail early if this
            # transformers build lacks it; the loaders below re-import it.
            from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: F401

            # DynamicCache in transformers 4.54 dropped the `is_initialized` property
            # that Molmo2's custom model code still relies on. Add it back.
            from transformers.cache_utils import DynamicCache
            if not hasattr(DynamicCache, "is_initialized"):
                @property
                def _is_initialized(self):
                    return len(self) > 0
                DynamicCache.is_initialized = _is_initialized
                logger.info("Patched DynamicCache.is_initialized for Molmo2 compatibility")

            # Suppress transformers config logging that chokes on torch.dtype
            # values in Molmo2 config (not JSON-serializable in transformers 4.50+)
            import transformers.configuration_utils as _cu
            _orig_repr = _cu.PretrainedConfig.__repr__
            def _safe_repr(self):
                try:
                    return _orig_repr(self)
                except TypeError:
                    return f"{self.__class__.__name__}(...)"
            _cu.PretrainedConfig.__repr__ = _safe_repr

            logger.info("Loading Molmo2: %s on %s", self.model_name, self.device)

            self._processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                cache_dir=self.cache_dir,
            )

            # Patch fetch_images to handle PIL/numpy images (not just URLs).
            # Molmo2's custom image_processing_molmo2.py calls fetch_images()
            # unconditionally, but transformers 4.54's base implementation only
            # handles str (URLs) and list — PIL images cause TypeError.
            self._patch_fetch_images()

            model = self._try_load_fp16(torch)
            if model is not None:
                self._model = model
                self._loaded = True
                vram = self._get_vram_usage()
                logger.info("Molmo2 loaded (float16), VRAM: %s", vram)
            else:
                logger.warning("fp16 loading failed, trying 8-bit quantization...")
                model = self._try_load_8bit(torch)
                if model is not None:
                    self._model = model
                    self._loaded = True
                    vram = self._get_vram_usage()
                    logger.info("Molmo2 loaded (8-bit), VRAM: %s", vram)
                else:
                    raise RuntimeError("Could not load Molmo2 model (fp16 and 8-bit both failed)")

        except ImportError as e:
            logger.warning("Missing dependency for Molmo2: %s. Running in stub mode.", e)
            self._loaded = True
        except Exception:
            logger.exception("Failed to load Molmo2")
            raise

    def _patch_fetch_images(self) -> None:
        """Patch image processor's fetch_images to accept PIL/numpy (not just URLs)."""
        import numpy as np
        from PIL import Image as PILImage

        img_proc = self._processor.image_processor
        original_fetch = img_proc.fetch_images

        def _patched_fetch(image_url_or_urls):
            if isinstance(image_url_or_urls, list):
                return [_patched_fetch(x) for x in image_url_or_urls]
            elif isinstance(image_url_or_urls, (PILImage.Image, np.ndarray)):
                return image_url_or_urls
            else:
                return original_fetch(image_url_or_urls)

        img_proc.fetch_images = _patched_fetch
        logger.info("Patched Molmo2 image_processor.fetch_images for PIL/numpy support")

    def _try_load_fp16(self, torch_module: Any) -> Any:
        """Load model in float16 (~9GB VRAM)."""
        try:
            from transformers import AutoModelForImageTextToText

            logger.info("Loading Molmo2 in float16 on %s...", self.device)
            model = AutoModelForImageTextToText.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch_module.float16,
                device_map={"": self.device},
                cache_dir=self.cache_dir,
            )
            return model
        except (RuntimeError, OSError) as e:
            err_msg = str(e).lower()
            if "out of memory" in err_msg or "cuda" in err_msg or "paging file" in err_msg:
                logger.warning("fp16 load failed (%s), will try fallback", type(e).__name__)
                return None
            logger.exception("float16 loading failed with unexpected error")
            return None

    def _try_load_8bit(self, torch_module: Any) -> Any:
        """Load model in 8-bit quantization (~5GB VRAM). Requires bitsandbytes."""
        try:
            from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
            )

            logger.info("Loading Molmo2 in 8-bit on %s...", self.device)
            model = AutoModelForImageTextToText.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                quantization_config=quantization_config,
                device_map="auto",
                cache_dir=self.cache_dir,
            )
            return model
        except ImportError:
            logger.warning("bitsandbytes not available, cannot load in 8-bit")
            return None
        except (RuntimeError, OSError) as e:
            logger.exception("8-bit loading failed: %s", e)
            return None

    def _get_vram_usage(self) -> str:
        try:
            import torch
            device_idx = int(self.device.split(":")[-1]) if ":" in self.device else 0
            allocated = torch.cuda.memory_allocated(device_idx) / 1024**3
            reserved = torch.cuda.memory_reserved(device_idx) / 1024**3
            return f"{allocated:.1f}GB allocated, {reserved:.1f}GB reserved"
        except Exception:
            return "unknown"

    async def unload(self) -> None:
        """Unload model and processor to free VRAM."""
        if self._model is not None:
            import torch
            del self._model
            self._model = None
            if self._processor is not None:
                del self._processor
                self._processor = None
            torch.cuda.empty_cache()
            self._loaded = False
            logger.info("Molmo2 unloaded, VRAM freed")

    async def inference(self, video_path: str, query: str, **kwargs: Any) -> dict[str, Any]:
        """Run Molmo2 inference on a video file."""
        if self._model is None:
            return self._build_stub_response(
                query, video_path, artifacts=[], quality_score=0.0,
            )

        import torch

        max_tokens = kwargs.get("max_tokens", 2048)
        analysis_type = kwargs.get("analysis_type", "qa")
        max_frames = kwargs.get("max_frames", 16)

        full_query = self._build_query(query, analysis_type)
        messages = await self._build_frames_messages(video_path, full_query, max_frames)

        text = self._generate(messages, max_tokens, torch)
        if text is not None:
            return {
                "model": self.MODEL_ID,
                "analysis_type": analysis_type,
                "query": query,
                "video_path": video_path,
                "result": {"text": text, "description": text},
            }

        logger.error("Molmo2 inference failed for %s", video_path)
        return {
            "model": self.MODEL_ID,
            "error": "All inference strategies failed",
            "query": query,
            "video_path": video_path,
            "result": {"text": "Inference error: could not process video", "description": ""},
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
        """Classify a single PIL Image using Molmo2 with taxonomy-constrained prompting.

        Molmo2 excels at free-form visual reasoning. We provide the taxonomy
        as a constrained vocabulary in the prompt and ask for structured output.
        """
        if self._model is None:
            return {
                "model_id": self.MODEL_ID,
                "matched_categories": [],
                "matched_materials": [],
                "matched_functions": [],
                "confidence": 0.0,
                "caption": "Stub — Molmo2 not loaded",
                "raw_output": "",
                "detections": [],
            }

        import torch

        max_tokens = kwargs.get("max_tokens", 1024)

        # Build taxonomy-aware prompt
        prompt_parts = [
            "You are a 3D mesh classifier for a game engine.",
            "Analyze this image of a 3D mesh/object and classify it.",
        ]

        if taxonomy_tags:
            cats_str = ", ".join(taxonomy_tags)
            prompt_parts.append(
                f"\nCATEGORIES (pick the best match): {cats_str}"
            )

        if taxonomy_materials:
            mats_str = ", ".join(taxonomy_materials)
            prompt_parts.append(
                f"\nMATERIALS (identify visible materials): {mats_str}"
            )

        if taxonomy_functions:
            funcs_str = ", ".join(taxonomy_functions)
            prompt_parts.append(
                f"\nFUNCTIONS (identify applicable functions): {funcs_str}"
            )

        prompt_parts.append(
            "\nRespond in this exact format:"
            "\nCATEGORY: <best matching category from the list>"
            "\nMATERIAL: <comma-separated materials>"
            "\nFUNCTION: <comma-separated functions>"
            "\nCONFIDENCE: <0.0 to 1.0>"
            "\nDESCRIPTION: <brief description of what you see>"
        )

        if query:
            prompt_parts.append(f"\nAdditional context: {query}")

        # Molmo2 processor requires <|image|> placeholder to align image grids with tokens
        full_prompt = "<|image|>\n" + "\n".join(prompt_parts)

        raw_text = self._generate_image(image, full_prompt, max_tokens, torch)

        results: dict[str, Any] = {
            "model_id": self.MODEL_ID,
            "matched_categories": [],
            "matched_materials": [],
            "matched_functions": [],
            "confidence": 0.0,
            "caption": "",
            "raw_output": raw_text or "",
            "detections": [],
        }

        if not raw_text:
            return results

        # Parse structured output
        import re

        for line in raw_text.split("\n"):
            line = line.strip()
            if line.upper().startswith("CATEGORY:"):
                val = line.split(":", 1)[1].strip()
                cats = [c.strip() for c in val.split(",") if c.strip()]
                # Match against provided taxonomy
                if taxonomy_tags:
                    for cat in cats:
                        for tag in taxonomy_tags:
                            if cat.lower() in tag.lower() or tag.lower() in cat.lower():
                                results["matched_categories"].append(tag)
                                break
                else:
                    results["matched_categories"] = cats

            elif line.upper().startswith("MATERIAL:"):
                val = line.split(":", 1)[1].strip()
                mats = [m.strip() for m in val.split(",") if m.strip()]
                if taxonomy_materials:
                    for mat_found in mats:
                        for mat_tag in taxonomy_materials:
                            if mat_found.lower() in mat_tag.lower() or mat_tag.lower() in mat_found.lower():
                                results["matched_materials"].append(mat_tag)
                                break
                else:
                    results["matched_materials"] = mats

            elif line.upper().startswith("FUNCTION:"):
                val = line.split(":", 1)[1].strip()
                funcs = [f.strip() for f in val.split(",") if f.strip()]
                if taxonomy_functions:
                    for func_found in funcs:
                        for func_tag in taxonomy_functions:
                            if func_found.lower() in func_tag.lower() or func_tag.lower() in func_found.lower():
                                results["matched_functions"].append(func_tag)
                                break
                else:
                    results["matched_functions"] = funcs

            elif line.upper().startswith("CONFIDENCE:"):
                try:
                    val = line.split(":", 1)[1].strip()
                    # Extract first float-like value
                    conf_match = re.search(r"(\d+\.?\d*)", val)
                    if conf_match:
                        results["confidence"] = min(float(conf_match.group(1)), 1.0)
                except (ValueError, IndexError):
                    pass

            elif line.upper().startswith("DESCRIPTION:"):
                results["caption"] = line.split(":", 1)[1].strip()

        # Deduplicate
        results["matched_categories"] = list(dict.fromkeys(results["matched_categories"]))
        results["matched_materials"] = list(dict.fromkeys(results["matched_materials"]))
        results["matched_functions"] = list(dict.fromkeys(results["matched_functions"]))

        # If no structured confidence was parsed, estimate from matches
        if results["confidence"] == 0.0 and results["matched_categories"]:
            results["confidence"] = 0.6

        return results

    def _generate_image(
        self, image: Any, prompt: str, max_tokens: int, torch_mod: Any
    ) -> str | None:
        """Run generation on a single PIL Image + text prompt.

        Uses the processor directly (not apply_chat_template) to avoid
        the fetch_images TypeError with PIL images in transformers 4.54+.
        """
        try:
            inputs = self._processor(
                text=prompt,
                images=[image],
                return_tensors="pt",
            )
            # For 8-bit/quantized models with device_map="auto", get device from
            # first model parameter rather than model.device (which may be 'meta')
            target_device = next(self._model.parameters()).device
            inputs = {
                k: v.to(target_device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

            with torch_mod.inference_mode():
                generated_ids = self._model.generate(**inputs, max_new_tokens=max_tokens)

            generated_tokens = generated_ids[0, inputs["input_ids"].size(1):]
            return self._processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        except Exception:
            logger.exception("Image generation failed")
            return None

    def _generate(self, messages: list[dict], max_tokens: int, torch_mod: Any) -> str | None:
        """Run generation on prepared chat messages (video/multi-frame).  Returns text or None."""
        try:
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

            with torch_mod.inference_mode():
                generated_ids = self._model.generate(**inputs, max_new_tokens=max_tokens)

            generated_tokens = generated_ids[0, inputs["input_ids"].size(1):]
            return self._processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        except Exception:
            logger.exception("Generation failed")
            return None

    async def _build_frames_messages(
        self, video_path: str, query: str, max_frames: int = 16
    ) -> list[dict]:
        """Extract frames via video_processor and build multi-image chat messages."""
        from app.vision.video_processor import extract_frames

        frames = await extract_frames(video_path, max_frames=max_frames)
        content: list[dict] = [{"type": "text", "text": query}]
        if frames:
            for frame in frames:
                content.append({"type": "image", "image": frame})
        return [{"role": "user", "content": content}]

    def _build_query(self, query: str, analysis_type: str) -> str:
        prompts = {
            "artifacts": (
                "Analyze this video for visual artifacts. Look for: "
                "flickering, warping, blurriness, temporal inconsistencies, "
                "morphing issues, unnatural motion, color banding, "
                "compression artifacts, or any other visual defects. "
                "For each artifact found, describe its type, location (timestamp and region), "
                "and severity (low/medium/high). "
                f"Additional context: {query}"
            ),
            "quality": (
                "Assess the overall visual quality of this video. Rate on a scale of 0-10 and "
                "explain your reasoning. Consider: sharpness, color accuracy, lighting, "
                "composition, motion smoothness, and temporal coherence. "
                f"Additional context: {query}"
            ),
            "tracking": (
                "Track and describe all moving objects/subjects in this video. "
                "For each object, describe: what it is, where it appears, "
                "how it moves through the frames, and any tracking issues. "
                f"Additional context: {query}"
            ),
            "qa": query,
        }
        return prompts.get(analysis_type, query)
