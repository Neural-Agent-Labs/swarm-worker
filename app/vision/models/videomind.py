"""VideoMind (2B) — temporal consistency and script compliance analysis.

Model: yeliudev/VideoMind-2B (Qwen2-VL-2B + Chain-of-LoRA)
Roles: planner, grounder, verifier, answerer (base model without adapter)
ALL torch/transformers imports are LAZY (inside methods only).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from .base import BaseVideoModel

logger = logging.getLogger(__name__)

_CACHE_DIR = Path.home() / ".cache" / "nal_videovision"
_MODEL_DIR = _CACHE_DIR / "VideoMind-2B"


class VideoMindModel(BaseVideoModel):
    """VideoMind (2B) for temporal consistency and script compliance.

    Uses Chain-of-LoRA architecture with 4 roles:
    - planner: Decomposes complex queries into sub-tasks
    - grounder: Localizes temporal moments in video
    - verifier: Validates grounded moments
    - answerer: Generates final text answer (base model, no adapter)
    """

    MODEL_ID = "videomind-2b"

    def __init__(
        self,
        model_name: str = "yeliudev/VideoMind-2B",
        device: str = "cuda:1",
        **kwargs: Any,
    ):
        super().__init__(model_name=model_name, device=device, **kwargs)
        self._processor = None
        self._adapters_loaded: set[str] = set()
        self._use_native = False

    async def load(self) -> None:
        """Load VideoMind model — try native package, fall back to manual loading."""
        try:
            import torch  # noqa: F401

            if self._try_native_load():
                return
            self._manual_load()
        except ImportError as e:
            logger.warning("Missing dependency for VideoMind: %s. Running in stub mode.", e)
            self._loaded = True
        except Exception:
            logger.exception("Failed to load VideoMind")
            raise

    def _try_native_load(self) -> bool:
        try:
            import nncore
            from videomind.model.builder import build_model

            logger.info("Loading VideoMind via native package: %s", self.model_name)
            model_path = str(_MODEL_DIR)
            if not os.path.isdir(model_path):
                from huggingface_hub import snapshot_download
                logger.info("Downloading VideoMind-2B weights...")
                snapshot_download(self.model_name, local_dir=model_path)

            import torch
            self._model, self._processor = build_model(model_path)

            for adapter in ("planner", "verifier"):
                adapter_path = nncore.join(model_path, adapter)
                if os.path.isdir(adapter_path):
                    self._model.load_adapter(adapter_path, adapter_name=adapter)
                    self._adapters_loaded.add(adapter)

            self._model = self._model.to(torch.device(self.device))
            self._use_native = True
            self._loaded = True
            self._adapters_loaded.add("grounder")
            logger.info("VideoMind loaded (native) with adapters: %s", sorted(self._adapters_loaded))
            return True
        except ImportError:
            logger.info("videomind package not available, using manual loading")
            return False
        except Exception as e:
            logger.warning("Native VideoMind loading failed: %s. Trying manual...", e)
            return False

    def _manual_load(self) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        logger.info("Loading VideoMind manually: Qwen2-VL-2B + LoRA adapters")

        base_model_id = "Qwen/Qwen2-VL-2B-Instruct"
        self._processor = AutoProcessor.from_pretrained(base_model_id)

        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            base_model_id,
            dtype=torch.float16,
            device_map={"": self.device},
        )

        try:
            from peft import PeftModel

            model_path = str(_MODEL_DIR)
            if not os.path.isdir(model_path):
                from huggingface_hub import snapshot_download
                logger.info("Downloading VideoMind-2B weights...")
                snapshot_download(self.model_name, local_dir=model_path)

            grounder_path = model_path
            if os.path.exists(os.path.join(grounder_path, "adapter_config.json")):
                self._model = PeftModel.from_pretrained(base_model, grounder_path)
                self._adapters_loaded.add("grounder")

                for adapter in ("planner", "verifier"):
                    adapter_path = os.path.join(model_path, adapter)
                    if os.path.isdir(adapter_path) and os.path.exists(
                        os.path.join(adapter_path, "adapter_config.json")
                    ):
                        self._model.load_adapter(adapter_path, adapter_name=adapter)
                        self._adapters_loaded.add(adapter)
            else:
                self._model = base_model
        except ImportError:
            logger.warning("peft not installed, using base Qwen2-VL without LoRA adapters")
            self._model = base_model
        except Exception as e:
            logger.warning("LoRA adapter loading failed: %s. Using base model.", e)
            self._model = base_model

        self._loaded = True
        logger.info("VideoMind loaded (manual) with adapters: %s on %s",
                     sorted(self._adapters_loaded), self.device)

    async def unload(self) -> None:
        if self._model is not None:
            import torch
            del self._model
            self._model = None
            if self._processor is not None:
                del self._processor
                self._processor = None
            torch.cuda.empty_cache()
            self._loaded = False
            self._adapters_loaded.clear()
            self._use_native = False
            logger.info("VideoMind unloaded, VRAM freed")

    async def inference(self, video_path: str, query: str, **kwargs: Any) -> dict[str, Any]:
        if self._model is None:
            return self._build_stub_response(
                query, video_path, consistency_score=0.0, deviations=[],
            )

        analysis_type = kwargs.get("analysis_type", "qa")
        role = kwargs.get("role", "answerer")
        max_tokens = kwargs.get("max_tokens", 1024)

        full_query = self._build_query(query, analysis_type)

        try:
            if self._use_native:
                return await self._native_inference(video_path, full_query, role, max_tokens)
            else:
                return await self._manual_inference(video_path, full_query, role, max_tokens)
        except Exception:
            logger.exception("VideoMind inference failed")
            return {
                "model": self.MODEL_ID,
                "error": "Inference failed (see server logs)",
                "query": query,
                "video_path": video_path,
                "result": {"text": "Inference error: could not process video"},
            }

    async def _native_inference(
        self, video_path: str, query: str, role: str, max_tokens: int
    ) -> dict[str, Any]:
        import torch
        from videomind.dataset.utils import process_vision_info

        messages = [{"role": "user", "content": [
            {"type": "video", "video": video_path,
             "num_threads": 1, "min_pixels": 36 * 28 * 28,
             "max_pixels": 64 * 28 * 28, "max_frames": 100, "fps": 1.0},
            {"type": "text", "text": query},
        ]}]

        text = self._processor.apply_chat_template(messages, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        data = self._processor(text=[text], images=images, videos=videos, return_tensors="pt")
        data = data.to(self._model.device)

        if role in self._adapters_loaded and role != "answerer":
            self._model.base_model.disable_adapter_layers()
            self._model.base_model.enable_adapter_layers()
            self._model.set_adapter(role)

        with torch.inference_mode():
            output_ids = self._model.generate(**data, do_sample=False, max_new_tokens=max_tokens)

        output_ids = output_ids[0, data.input_ids.size(1):]
        if len(output_ids) > 0 and output_ids[-1] == self._processor.tokenizer.eos_token_id:
            output_ids = output_ids[:-1]
        response = self._processor.decode(output_ids, clean_up_tokenization_spaces=False)

        return {"model": self.MODEL_ID, "role": role, "query": query,
                "video_path": video_path, "result": {"text": response, "description": response}}

    async def _manual_inference(
        self, video_path: str, query: str, role: str, max_tokens: int
    ) -> dict[str, Any]:
        import torch

        messages = [{"role": "user", "content": [
            {"type": "video", "video": video_path},
            {"type": "text", "text": query},
        ]}]

        text = self._processor.apply_chat_template(messages, add_generation_prompt=True)

        try:
            from qwen_vl_utils import process_vision_info
            images, videos = process_vision_info(messages)
        except ImportError:
            from app.vision.video_processor import extract_frames
            frames = await extract_frames(video_path, max_frames=32)
            images, videos = (frames if frames else None), None

        data = self._processor(text=[text], images=images, videos=videos, return_tensors="pt")
        data = data.to(self._model.device)

        if role in self._adapters_loaded and role != "answerer":
            try:
                self._model.set_adapter(role)
            except Exception as e:
                logger.warning("Failed to set adapter %s: %s", role, e)

        generate_kwargs = dict(**data, do_sample=False, max_new_tokens=max_tokens)

        if role == "answerer" and self._adapters_loaded:
            try:
                with self._model.disable_adapter():
                    with torch.inference_mode():
                        output_ids = self._model.generate(**generate_kwargs)
            except Exception:
                with torch.inference_mode():
                    output_ids = self._model.generate(**generate_kwargs)
        else:
            with torch.inference_mode():
                output_ids = self._model.generate(**generate_kwargs)

        output_ids = output_ids[0, data["input_ids"].size(1):]
        response = self._processor.decode(output_ids, skip_special_tokens=True)

        return {"model": self.MODEL_ID, "role": role, "query": query,
                "video_path": video_path, "result": {"text": response, "description": response}}

    def _build_query(self, query: str, analysis_type: str) -> str:
        prompts = {
            "consistency": (
                "Analyze the temporal consistency of this video. Check for: "
                "sudden scene changes, flickering objects, disappearing/appearing elements, "
                "inconsistent lighting or colors between frames, motion discontinuities. "
                "Rate overall consistency 0-10 and list specific issues with timestamps. "
                f"Additional context: {query}"
            ),
            "compliance": (
                "Compare this video against the following script/prompt and assess compliance. "
                "Check if the video accurately depicts: described actions, characters, settings, "
                "mood, and timing. List any deviations. "
                f"Script/prompt to check against: {query}"
            ),
            "temporal": (
                "Identify and describe the key temporal moments in this video. "
                "For each significant event, provide: timestamp range, description, "
                "and its relevance. "
                f"Additional context: {query}"
            ),
            "qa": query,
        }
        return prompts.get(analysis_type, query)
