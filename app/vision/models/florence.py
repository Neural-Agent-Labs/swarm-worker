"""Florence-2 (base) — multi-task vision foundation model.

Model: microsoft/Florence-2-base (~0.23B params, ~2GB VRAM float16)
Supports: captioning, object detection, grounding, OCR, dense region captioning.
Uses task-conditioned tokens to switch between modes.
ALL torch/transformers imports are LAZY (inside methods only).
"""
from __future__ import annotations

import logging
from typing import Any

from .base import BaseVideoModel

logger = logging.getLogger(__name__)

# Florence-2 task tokens
TASK_CAPTION = "<CAPTION>"
TASK_DETAILED_CAPTION = "<DETAILED_CAPTION>"
TASK_OD = "<OD>"
TASK_DENSE_REGION_CAPTION = "<DENSE_REGION_CAPTION>"
TASK_OPEN_VOCAB_DETECTION = "<OPEN_VOCABULARY_DETECTION>"
TASK_OCR = "<OCR>"
TASK_OCR_WITH_REGION = "<OCR_WITH_REGION>"
TASK_GROUNDING = "<CAPTION_TO_PHRASE_GROUNDING>"


class FlorenceModel(BaseVideoModel):
    """Florence-2-base for multi-task visual understanding.

    Loads in float16 (~2GB VRAM). Processes video by extracting frames
    and running per-frame analysis, then aggregating results.

    Supports analysis_type:
      - qa: general captioning (detailed caption per frame)
      - detection: object detection across frames
      - grounding: phrase grounding (find objects matching query)
      - ocr: text extraction from frames
      - quality: dense region captioning for quality assessment
    """

    MODEL_ID = "florence2"

    def __init__(
        self,
        model_name: str = "microsoft/Florence-2-base",
        device: str = "cuda:1",
        **kwargs: Any,
    ):
        super().__init__(model_name=model_name, device=device, **kwargs)
        self._processor = None

    # Known local path for pre-downloaded model weights
    LOCAL_MODEL_PATH = "D:/ML_Models/nalworlds-gen/vision/florence2"

    async def load(self) -> None:
        """Load Florence-2-base in float16 (~2GB VRAM)."""
        try:
            import os

            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor

            # Use local path if available, otherwise fall back to HF download
            model_source = self.model_name
            if os.path.isdir(self.LOCAL_MODEL_PATH) and any(
                f.endswith((".safetensors", ".bin"))
                for f in os.listdir(self.LOCAL_MODEL_PATH)
            ):
                model_source = self.LOCAL_MODEL_PATH
                logger.info("Using pre-downloaded Florence-2 from %s", model_source)

            logger.info("Loading Florence-2: %s on %s", model_source, self.device)

            load_kwargs = (
                {}
                if model_source == self.LOCAL_MODEL_PATH
                else {"cache_dir": self.cache_dir}
            )

            self._processor = AutoProcessor.from_pretrained(
                model_source,
                trust_remote_code=True,
                **load_kwargs,
            )

            self._model = AutoModelForCausalLM.from_pretrained(
                model_source,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                attn_implementation="eager",  # Florence-2 doesn't support SDPA in newer transformers
                **load_kwargs,
            ).to(self.device)

            self._loaded = True
            vram = self._get_vram_usage()
            logger.info("Florence-2 loaded (float16), VRAM: %s", vram)

        except ImportError as e:
            logger.warning("Missing dependency for Florence-2: %s. Running in stub mode.", e)
            self._loaded = True
        except Exception:
            logger.exception("Failed to load Florence-2")
            raise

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
            logger.info("Florence-2 unloaded, VRAM freed")

    async def inference(self, video_path: str, query: str, **kwargs: Any) -> dict[str, Any]:
        """Run Florence-2 inference on a video file.

        Extracts frames and runs per-frame task-conditioned inference.
        """
        if self._model is None:
            return self._build_stub_response(
                query, video_path, detections=[], captions=[],
            )

        import torch

        analysis_type = kwargs.get("analysis_type", "qa")
        max_frames = kwargs.get("max_frames", 8)

        from app.vision.video_processor import extract_frames
        frames = await extract_frames(video_path, max_frames=max_frames)

        if not frames:
            return {
                "model": self.MODEL_ID,
                "error": "No frames extracted from video",
                "query": query,
                "video_path": video_path,
                "result": {"text": "Could not extract frames", "description": ""},
            }

        task_token, post_text = self._build_task(query, analysis_type)
        frame_results = []

        for i, frame in enumerate(frames):
            result = self._run_frame(frame, task_token, post_text, torch)
            if result is not None:
                frame_results.append({"frame": i, **result})

        aggregated = self._aggregate_results(frame_results, analysis_type, query)

        return {
            "model": self.MODEL_ID,
            "analysis_type": analysis_type,
            "query": query,
            "video_path": video_path,
            "num_frames": len(frames),
            "result": aggregated,
        }

    def _run_frame(
        self, image: Any, task_token: str, post_text: str, torch_mod: Any
    ) -> dict[str, Any] | None:
        """Run Florence-2 inference on a single frame."""
        try:
            prompt = task_token + post_text if post_text else task_token

            inputs = self._processor(
                text=prompt,
                images=image,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Florence-2 uses float16
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch_mod.float16)

            with torch_mod.inference_mode():
                # Florence-2's custom prepare_inputs_for_generation assumes old-style
                # KV cache (tuple-of-tuples), incompatible with transformers 4.50+
                # DynamicCache. Disabling cache avoids this entirely.
                generated_ids = self._model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=1024,
                    num_beams=1,
                    do_sample=False,
                    use_cache=False,
                )

            generated_text = self._processor.batch_decode(
                generated_ids, skip_special_tokens=False
            )[0]

            parsed = self._processor.post_process_generation(
                generated_text,
                task=task_token,
                image_size=(image.width, image.height) if hasattr(image, "width") else (512, 512),
            )

            return {"raw": parsed, "task": task_token}

        except Exception:
            logger.exception("Florence-2 frame inference failed")
            return None

    async def inference_image(
        self,
        image: Any,
        taxonomy_tags: list[str] | None = None,
        taxonomy_materials: list[str] | None = None,
        taxonomy_functions: list[str] | None = None,
        query: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Classify a single PIL Image using Florence-2 with taxonomy constraints.

        Strategy:
        1. DETAILED_CAPTION — get a rich description
        2. OPEN_VOCABULARY_DETECTION — detect taxonomy objects if tags provided
        3. Parse results and match against constrained vocabulary
        """
        if self._model is None:
            return {
                "model_id": self.MODEL_ID,
                "matched_categories": [],
                "matched_materials": [],
                "matched_functions": [],
                "confidence": 0.0,
                "caption": "Stub — Florence-2 not loaded",
                "raw_output": "",
                "detections": [],
            }

        import torch

        results: dict[str, Any] = {
            "model_id": self.MODEL_ID,
            "matched_categories": [],
            "matched_materials": [],
            "matched_functions": [],
            "confidence": 0.0,
            "caption": "",
            "raw_output": "",
            "detections": [],
        }

        # 1. Get detailed caption
        caption_result = self._run_frame(image, TASK_DETAILED_CAPTION, "", torch)
        if caption_result:
            raw = caption_result.get("raw", {})
            caption_text = raw.get(TASK_DETAILED_CAPTION, str(raw))
            if isinstance(caption_text, dict):
                caption_text = str(caption_text)
            results["caption"] = caption_text
            results["raw_output"] = caption_text

        # 2. Run open vocabulary detection with taxonomy tags
        all_detections = []
        if taxonomy_tags:
            # Florence-2 OPEN_VOCABULARY_DETECTION: pass tag names as query
            search_terms = ", ".join(taxonomy_tags)
            det_result = self._run_frame(
                image, TASK_OPEN_VOCAB_DETECTION, search_terms, torch
            )
            if det_result:
                raw = det_result.get("raw", {})
                det_data = raw.get(TASK_OPEN_VOCAB_DETECTION, raw)
                if isinstance(det_data, dict):
                    labels = det_data.get("labels", [])
                    bboxes = det_data.get("bboxes", [])
                    for label, bbox in zip(labels, bboxes, strict=False):
                        all_detections.append({"label": label, "bbox": bbox})

        # 3. Also run standard object detection for unconstrained results
        od_result = self._run_frame(image, TASK_OD, "", torch)
        if od_result:
            raw = od_result.get("raw", {})
            od_data = raw.get(TASK_OD, raw)
            if isinstance(od_data, dict):
                labels = od_data.get("labels", [])
                bboxes = od_data.get("bboxes", [])
                for label, bbox in zip(labels, bboxes, strict=False):
                    all_detections.append({"label": label, "bbox": bbox})

        results["detections"] = all_detections

        # 4. Match detected labels + caption against taxonomy
        caption_lower = results["caption"].lower() if results["caption"] else ""
        det_labels_lower = [d["label"].lower() for d in all_detections]

        matched_cats = []
        if taxonomy_tags:
            for tag in taxonomy_tags:
                tag_lower = tag.lower()
                # Check in caption
                if tag_lower in caption_lower:
                    matched_cats.append(tag)
                    continue
                # Check in detection labels
                for dl in det_labels_lower:
                    if tag_lower in dl or dl in tag_lower:
                        matched_cats.append(tag)
                        break
        results["matched_categories"] = list(dict.fromkeys(matched_cats))  # dedupe

        matched_mats = []
        if taxonomy_materials:
            for mat in taxonomy_materials:
                if mat.lower() in caption_lower:
                    matched_mats.append(mat)
        results["matched_materials"] = list(dict.fromkeys(matched_mats))

        matched_funcs = []
        if taxonomy_functions:
            for func in taxonomy_functions:
                if func.lower() in caption_lower:
                    matched_funcs.append(func)
        results["matched_functions"] = list(dict.fromkeys(matched_funcs))

        # 5. Confidence: based on how many taxonomy axes matched
        n_matched = len(results["matched_categories"])
        n_total = max(len(taxonomy_tags), 1) if taxonomy_tags else 1
        # Higher confidence if we found specific matches vs nothing
        if n_matched > 0:
            results["confidence"] = min(0.5 + 0.5 * (n_matched / min(n_total, 5)), 1.0)
        elif results["caption"]:
            results["confidence"] = 0.3  # got caption but no taxonomy match
        else:
            results["confidence"] = 0.0

        return results

    def _build_task(self, query: str, analysis_type: str) -> tuple[str, str]:
        """Map analysis type to Florence-2 task token and optional post-text.

        Returns (task_token, post_text).
        """
        mapping = {
            "qa": (TASK_DETAILED_CAPTION, ""),
            "detection": (TASK_OD, ""),
            "grounding": (TASK_OPEN_VOCAB_DETECTION, query),
            "ocr": (TASK_OCR_WITH_REGION, ""),
            "quality": (TASK_DENSE_REGION_CAPTION, ""),
            "caption": (TASK_CAPTION, ""),
        }
        return mapping.get(analysis_type, (TASK_DETAILED_CAPTION, ""))

    def _aggregate_results(
        self, frame_results: list[dict], analysis_type: str, query: str
    ) -> dict[str, Any]:
        """Aggregate per-frame results into a single response."""
        if not frame_results:
            return {"text": "No results from any frame", "description": ""}

        if analysis_type in ("qa", "caption", "quality"):
            captions = []
            for fr in frame_results:
                raw = fr.get("raw", {})
                task = fr.get("task", "")
                # Florence returns dict with task token as key
                text = raw.get(task, str(raw))
                if isinstance(text, str):
                    captions.append(text)
                elif isinstance(text, dict):
                    captions.append(str(text))

            combined = " | ".join(f"[Frame {fr['frame']}] {c}" for fr, c in zip(frame_results, captions, strict=False))
            return {
                "text": combined,
                "description": combined,
                "captions": captions,
                "num_frames_analyzed": len(frame_results),
            }

        elif analysis_type == "detection":
            all_detections = []
            for fr in frame_results:
                raw = fr.get("raw", {})
                det = raw.get(TASK_OD, raw)
                if isinstance(det, dict):
                    labels = det.get("labels", [])
                    bboxes = det.get("bboxes", [])
                    for label, bbox in zip(labels, bboxes, strict=False):
                        all_detections.append({
                            "frame": fr["frame"],
                            "label": label,
                            "bbox": bbox,
                        })
            return {
                "text": f"Detected {len(all_detections)} objects across {len(frame_results)} frames",
                "description": f"Object detection results for query: {query}",
                "detections": all_detections,
                "num_frames_analyzed": len(frame_results),
            }

        elif analysis_type == "grounding":
            all_groundings = []
            for fr in frame_results:
                raw = fr.get("raw", {})
                grnd = raw.get(TASK_OPEN_VOCAB_DETECTION, raw)
                if isinstance(grnd, dict):
                    labels = grnd.get("labels", [])
                    bboxes = grnd.get("bboxes", [])
                    for label, bbox in zip(labels, bboxes, strict=False):
                        all_groundings.append({
                            "frame": fr["frame"],
                            "label": label,
                            "bbox": bbox,
                        })
            return {
                "text": f"Found {len(all_groundings)} matches for '{query}' across {len(frame_results)} frames",
                "description": f"Grounding results for: {query}",
                "groundings": all_groundings,
                "num_frames_analyzed": len(frame_results),
            }

        elif analysis_type == "ocr":
            all_text = []
            for fr in frame_results:
                raw = fr.get("raw", {})
                ocr = raw.get(TASK_OCR_WITH_REGION, raw)
                if isinstance(ocr, dict):
                    labels = ocr.get("labels", [])
                    for label in labels:
                        all_text.append({"frame": fr["frame"], "text": label})
                elif isinstance(ocr, str):
                    all_text.append({"frame": fr["frame"], "text": ocr})
            return {
                "text": " ".join(t["text"] for t in all_text),
                "description": f"OCR results from {len(frame_results)} frames",
                "ocr_results": all_text,
                "num_frames_analyzed": len(frame_results),
            }

        # Fallback
        return {
            "text": str(frame_results),
            "description": f"{analysis_type} analysis",
            "frame_results": frame_results,
        }
