"""T2I pipeline manager — routes friendly aliases to Wan2GP model_type strings.

Strategy: lean on WanGPSession.run_task for the actual inference. Wan2GP
already has working handlers for z_image, qwen_image_edit_20B, flux_schnell
and hidream_o1. The manager's only jobs are:

- alias -> model_type resolution (so callers don't have to know Wan2GP keys)
- LRU eviction (single-slot — z-image+qwen+flux+hidream together would OOM)
- a stub_mode path that produces a solid-color PNG without touching the GPU,
  matching InpaintPipelineManager.

The manager itself is *not* a SmartQueue submitter — the t2i API router
handles SmartQueue submission and then calls manager.generate() from inside
the queue worker. Same pattern as InpaintPipelineManager.

Character references (Phase 6C-light)
-------------------------------------
The manager also acts as a per-character reference store. We persist each
registered character's reference image alongside a short textual description
under `Wan2GP/state/characters/{character_id}/`. At generation time, callers
pass `character_ids: list[str]`; the manager loads each character's text
description and appends it to the prompt so the same character looks
consistent across panels.

Visual IP-Adapter conditioning is reserved for Phase 6C-full — diffsynth's
qwen-image-edit / z-image pipelines don't expose first-class IP-Adapter
hooks today, so we ship the textual path now (still solves the #1 "character
drift" complaint) and revisit visual embeddings once a runtime supports them.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

# The engine's own letters for an edit, read from `Wan2GP/models/qwen/
# qwen_handler.py` and `models/flux/flux_handler.py` (`image_ref_choices`,
# `inpaint_video_prompt_type`, `model_modes`). See `_build_wangp_settings`.
_EDIT_BY_REFERENCE = "KI"
_EDIT_UNDER_MASK = "VAG"
_MASKED_DENOISING = 0


# Default directory for character reference storage. Resolved against the
# wan2gp service root unless the manager is given an explicit cache_dir.
_DEFAULT_CHAR_DIR_NAME = "state/characters"

# Whitelist for character_id — basic shape only, prevents path traversal.
_CHAR_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


@dataclass(frozen=True)
class T2IModelSpec:
    """Static metadata for a T2I alias."""

    alias: str
    model_type: str  # Wan2GP model_type (matches defaults/<name>.json stem)
    default_steps: int
    default_guidance: float
    vram_gb: int  # measured file set + working space; see the rule above _SPECS
    supports_inpaint: bool
    description: str
    # Phase 6D — ControlNet support. When True, the alias accepts a
    # `controlnet_input` payload in generate() and dispatches through the
    # Z-Image Turbo ControlNet Union variant (model_type ends in
    # `_control2_1`). The model_type listed above is the "no control"
    # default; controlnet_model_type is what we actually pass to wgp.py
    # when a control input is supplied.
    supports_controlnet: bool = False
    controlnet_model_type: str | None = None


# How `vram_gb` is arrived at, and why every number in this table moved on
# 09.09.2026
# ---------------------------------------------------------------------------
# `vram_gb` decides whether an alias is advertised at all:
# `t2i_runtime._fitting_model_aliases` computes `have_gb = gpu_vram_mb / 1024`
# from `detect_gpu().vram_mb` — the largest SINGLE card — and drops the alias
# when `vram_gb > have_gb`. So it has to be a number about a card, and the
# comparison is in GiB.
#
# The rule, applied uniformly to every row:
#
#     vram_gb = ceil(sum of every file `engine-model-files.json` names for
#                    this model_type, measured by HTTP HEAD, in GiB) + 2
#
# Run `scripts/measure_model_vram.py` to reproduce all of it.
#
# Two mistakes were baked into the previous numbers, and both are the same
# mistake pointed at different rows:
#
# 1. They priced the TRANSFORMER and nothing else. The engine loads more than
#    that: the qwen edit family carries an 8.79 GiB Qwen2.5-VL text encoder, and
#    the flux family a 4.56 GiB T5 plus a 1.59 GiB CLIP. That is not a detail —
#    the one real OOM anyone measured on this fleet (08.09.2026, INT4 at
#    1024x1024) died INSIDE the text encoder before the DiT took a step, which
#    is exactly the part the number left out. `qwen-image-edit-2509-int4` said
#    16 and needs 24; `flux-schnell` said 12 and needs 20.
# 2. They were written in decimal GB (40.86, 20.49, 12.65) and compared against
#    a GiB `have_gb`. That errs high, so it cost nothing, but two units in one
#    comparison is not a thing to leave in place.
#
# The `+ 2` is an allowance, not a measurement, and is labelled as one:
# activations are not a file, so nothing can HEAD them. Everything else here is
# measured. Rounding up is deliberate — too high means "never offered", which
# costs nothing; too low means "offered, then OOM on a job the hub already
# routed here", which costs a user's job.
#
# What this number does NOT model: FREE VRAM. `have_gb` is the card's total, so
# an alias can fit the card and still OOM on a machine whose desktop is holding
# 9 GiB of it — which is the situation on the owner's 5060 Ti, and is why the
# INT4 run died at a figure below even the honest one. That is a separate fact
# and there is nowhere in this table to put it.
#
# Friendly alias -> Wan2GP model_type. Kept in declaration order so /api/t2i/models
# emits z-image-turbo first (the default).
_SPECS: tuple[T2IModelSpec, ...] = (
    T2IModelSpec(
        alias="z-image-turbo",
        model_type="z_image",
        default_steps=8,
        default_guidance=0.0,
        vram_gb=13,  # measured 10.70 GiB
        supports_inpaint=False,
        description="Z-Image Turbo 6B — fast distilled default, 8 steps, ~1.5s on 16GB.",
        # Phase 6D: when callers pass controlnet_input the manager promotes
        # this alias to z_image_control2_1 via controlnet_model_type below.
        supports_controlnet=True,
        controlnet_model_type="z_image_control2_1",
    ),
    T2IModelSpec(
        alias="z-image-control",
        model_type="z_image_control2_1",
        default_steps=9,
        default_guidance=0.0,
        # Same files as `z_image` — the ControlNet variant reuses the whole set.
        vram_gb=13,  # measured 10.70 GiB
        supports_inpaint=False,
        description=(
            "Z-Image Turbo Fun ControlNet Union v2.1 6B — "
            "pose, depth, canny, lineart, scribble guidance."
        ),
        supports_controlnet=True,
        controlnet_model_type="z_image_control2_1",
    ),
    T2IModelSpec(
        alias="z-image-base",
        model_type="z_image_base",
        default_steps=30,
        default_guidance=4.5,
        vram_gb=13,  # measured 10.70 GiB
        supports_inpaint=False,
        description="Z-Image Base 6B — quality switch, 30 steps with negative prompting.",
    ),
    T2IModelSpec(
        alias="qwen-image-edit",
        model_type="qwen_image_edit_20B",
        default_steps=25,
        default_guidance=4.0,
        # 29.13 GiB measured: 19.08 int8 DiT + 8.79 Qwen2.5-VL + VAEs. Said 40
        # before, which was the bf16 DiT alone in decimal GB — a number for a
        # file the engine does not load at this quantisation.
        vram_gb=32,
        supports_inpaint=True,
        description="Qwen Image Edit 20B — i2i + inpainting via reference_image/mask.",
    ),
    # ── Newer Qwen edit generations ────────────────────────────────────────
    #
    # `qwen-image-edit` above has NEVER been drained by a worker: 40 GB is the
    # bf16 checkpoint (measured 40.86 GB), larger than either production card,
    # so every Photo Lab edit went to the paid cloud instead — where the mask
    # is ignored and only the recipe compositor keeps unbrushed pixels honest.
    # These two are the smaller generations of the same family, listed so the
    # hub can price and route them and so the gap is written down instead of
    # being implied by a table with one unreachable row in it.
    #
    # None of the three fits THIS fleet. `_fitting_model_aliases` computes
    # `have_gb = gpu_vram_mb / 1024` from `detect_gpu().vram_mb` — one card —
    # and the 5060 Ti here is the 16 GB variant: 16311 MB, i.e. 15.93 GB
    # (measured 08.09.2026; 24503 is the two cards added together and is the
    # fleet page's number, not a card's). Running the INT4 alias for real on
    # this machine OOMed inside the Qwen2.5-VL text encoder before the DiT
    # took a step, which is the same answer arrived at the expensive way.
    #
    # See the `vram_gb` rule above `_SPECS` for where each number comes from.
    T2IModelSpec(
        alias="qwen-image-edit-2509-int4",
        model_type="qwen_image_edit_plus_20B_nunchaku_r128_int4",
        # Lightning-distilled: the engine's own default for this checkpoint is
        # 4 steps at guidance 1.0, not the 25/4.0 the bf16 model wants.
        default_steps=4,
        default_guidance=1.0,
        # 21.83 GiB measured: 11.79 INT4 DiT + 8.79 Qwen2.5-VL + VAEs. Said 16
        # before, on the claim that "the text encoder is offloaded between
        # stages rather than held alongside it" — which was never measured and
        # is contradicted by the one run anyone made: it OOMed inside that very
        # encoder.
        vram_gb=24,
        supports_inpaint=True,
        description=(
            "Qwen Image Edit Plus (2509) Nunchaku INT4 20B — the smallest edit "
            "checkpoint of the family, 11.79 GiB of DiT. 4 steps; needs sm120+ "
            "(RTX 50xx) for full speed, and the whole path measures 21.8 GiB "
            "with its Qwen2.5-VL text encoder."
        ),
    ),
    T2IModelSpec(
        alias="qwen-image-edit-2511",
        model_type="qwen_image_edit_plus2_20B",
        default_steps=25,
        default_guidance=4.0,
        # 29.13 GiB measured — the same file set as `qwen-image-edit`, with a
        # newer DiT of identical size. Said 24, which was the int8 DiT in
        # decimal GB plus a guess, and left out the text encoder entirely.
        vram_gb=32,
        supports_inpaint=True,
        description=(
            "Qwen Image Edit Plus (2511) 20B — improved identity preservation "
            "across pose and style, native reference + inpaint."
        ),
    ),
    T2IModelSpec(
        alias="flux-schnell",
        model_type="flux_schnell",
        default_steps=4,
        default_guidance=0.0,
        # 17.60 GiB measured: 11.13 int8 DiT + 4.56 T5-XXL + 1.59 CLIP + VAE.
        # Said 12, i.e. the DiT alone and a little low even for that. This is
        # the row where the old convention was actually dangerous rather than
        # merely wrong: 12 fits a 16 GB card and 20 does not, so the alias was
        # offerable on the 5060 Ti at a figure 8 GiB under the truth. It never
        # actually shipped on that promise only because `_weights_on_disk`
        # withheld it — the files are not on this machine.
        vram_gb=20,
        supports_inpaint=False,
        description="FLUX.1 Schnell 12B — fast premium, 4 steps.",
    ),
    T2IModelSpec(
        alias="flux-dev-kontext",
        model_type="flux_dev_kontext",
        # `defaults/flux_dev_kontext.json` names no step count, so the family
        # default stands; Kontext is not distilled and wants real steps.
        default_steps=25,
        default_guidance=2.5,
        # 17.62 GiB measured — the flux_schnell file set with an 11.15 GiB
        # Kontext DiT in place of the 11.13 GiB Schnell one. It shares the T5,
        # the CLIP and the VAE, so on a machine that already has flux-schnell
        # only the DiT is a new download.
        vram_gb=20,
        supports_inpaint=True,
        description=(
            "FLUX.1 Kontext Dev 12B — instruction-driven image editing, the "
            "cheapest edit checkpoint the engine can load (17.6 GiB against "
            "21.8 for the smallest qwen). It is picky about input resolution "
            "and the output dimensions may not match the input, and it edits "
            "from the instruction rather than from a mask — unbrushed pixels "
            "are kept honest by the recipe compositor, exactly as on the "
            "cloud path."
        ),
    ),
    T2IModelSpec(
        alias="hidream",
        model_type="hidream_o1",
        default_steps=50,
        default_guidance=5.0,
        vram_gb=14,  # measured 11.81 GiB
        supports_inpaint=False,
        description="HiDream O1 10B — quality alternative, 50 steps with strong CFG.",
    ),
)


class T2IManager:
    """Manages T2I model lifecycle with single-slot LRU eviction.

    Inference path: WanGPSession.run_task() — same engine used by /api/generate.
    The session itself is a singleton (see app.services.wangp_session), so the
    manager just sets model_type per-call and lets Wan2GP swap weights.
    """

    AVAILABLE: dict[str, dict[str, Any]] = {
        spec.alias: {
            "model_type": spec.model_type,
            "default_steps": spec.default_steps,
            "default_guidance": spec.default_guidance,
            "vram_gb": spec.vram_gb,
            "supports_inpaint": spec.supports_inpaint,
            "description": spec.description,
            "supports_controlnet": spec.supports_controlnet,
        }
        for spec in _SPECS
    }

    DEFAULT_ALIAS = "z-image-turbo"

    def __init__(
        self,
        device: str,
        cache_dir: str | None = None,
        stub_mode: bool = False,
        default_alias: str | None = None,
        character_dir: str | None = None,
    ) -> None:
        self._device = device
        if cache_dir:
            resolved = Path(cache_dir)
            if not resolved.is_absolute():
                resolved = Path(__file__).resolve().parent.parent.parent / cache_dir
            self._cache_dir = str(resolved)
        else:
            self._cache_dir = None
        self._stub_mode = stub_mode
        self._default_alias = default_alias or self.DEFAULT_ALIAS
        self._current_alias: str | None = None
        self._specs_by_alias: dict[str, T2IModelSpec] = {s.alias: s for s in _SPECS}

        # Resolve the character reference directory. Relative paths land under
        # the service root (matches the cache_dir pattern above).
        char_root = Path(character_dir) if character_dir else Path(_DEFAULT_CHAR_DIR_NAME)
        if not char_root.is_absolute():
            char_root = Path(__file__).resolve().parent.parent.parent / char_root
        self._character_dir = char_root
        try:
            self._character_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            logger.warning(
                "Could not create character reference dir %s; "
                "register_character_reference will fail until permissions are fixed.",
                self._character_dir,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        return self._current_alias is not None or self._stub_mode

    @property
    def current_alias(self) -> str | None:
        return self._current_alias

    @property
    def default_alias(self) -> str:
        return self._default_alias

    def resolve(self, alias: str) -> T2IModelSpec:
        """Resolve an alias (or model_type fallback) to a T2IModelSpec."""
        if alias in self._specs_by_alias:
            return self._specs_by_alias[alias]
        # Allow passing the raw model_type as a fallback
        for spec in _SPECS:
            if spec.model_type == alias:
                return spec
        raise ValueError(f"Unknown T2I model alias: {alias!r}")

    def list_models(self) -> list[dict[str, Any]]:
        """Return a list of model dicts suitable for the /models endpoint."""
        return [
            {
                "alias": spec.alias,
                "model_type": spec.model_type,
                "default_steps": spec.default_steps,
                "default_guidance": spec.default_guidance,
                "vram_gb": spec.vram_gb,
                "supports_inpaint": spec.supports_inpaint,
                "description": spec.description,
                "is_default": spec.alias == self._default_alias,
                "supports_controlnet": spec.supports_controlnet,
            }
            for spec in _SPECS
        ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def ensure_loaded(self, alias: str) -> bool:
        """Mark the given alias as the active model.

        Wan2GP itself loads weights on first run_task() call, so we don't need
        to pre-warm. This just records intent and handles LRU bookkeeping.
        """
        spec = self.resolve(alias)
        if self._stub_mode:
            self._current_alias = spec.alias
            return True
        if self._current_alias and self._current_alias != spec.alias:
            logger.info(
                "T2I LRU evict: %s -> %s (single-slot, %d GB budget)",
                self._current_alias,
                spec.alias,
                spec.vram_gb,
            )
            self._release_wangp_model()
        self._current_alias = spec.alias
        return True

    def unload(self) -> None:
        """Free GPU memory by releasing the WanGPSession's current model."""
        if not self._current_alias:
            return
        if not self._stub_mode:
            self._release_wangp_model()
        self._current_alias = None

    def _release_wangp_model(self) -> None:
        """Ask WanGPSession to drop its current weights. Best-effort."""
        try:
            # Re-read the module-level singleton each call so we never grab a
            # stale reference after a session rotate.
            from app.services import wangp_session as ws_mod

            session = getattr(ws_mod, "_session", None)
            if session is None:
                return
            # close() releases the model via release_model() under the
            # generation lock. After release, run_task() will reload on demand.
            try:
                session.close()
            except Exception:
                logger.warning("WanGPSession close() failed during T2I unload", exc_info=True)
        except Exception:
            logger.debug("Could not release Wan2GP model", exc_info=True)
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ------------------------------------------------------------------
    # Character references (Phase 6C-light: textual reference store)
    # ------------------------------------------------------------------

    @property
    def character_dir(self) -> Path:
        return self._character_dir

    def _character_path(self, character_id: str) -> Path:
        """Resolve the on-disk folder for a character. Validates the id."""
        if not _CHAR_ID_RE.match(character_id):
            raise ValueError(
                f"Invalid character_id {character_id!r} — "
                "must match [A-Za-z0-9_-]{1,64}"
            )
        return self._character_dir / character_id

    def register_character_reference(
        self,
        character_id: str,
        image_path: str,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Persist a character reference image + optional description.

        Phase 6C-light: stores the reference image plus a short textual
        description. Returns `{character_id, reference_image_path,
        description, face_score}`. `face_score` is a sentinel 0.0 when
        running without insightface — we attempt FaceAnalysis lazily and
        gracefully degrade so the endpoint still works on hosts without
        the optional dependency.
        """
        char_dir = self._character_path(character_id)
        char_dir.mkdir(parents=True, exist_ok=True)

        src = Path(image_path)
        if not src.exists():
            raise FileNotFoundError(f"Reference image missing: {src}")

        dst = char_dir / "reference.png"
        with Image.open(src) as img:
            img.convert("RGB").save(dst, format="PNG")

        face_score = self._extract_face_score(dst)

        meta = {
            "character_id": character_id,
            "name": name or character_id,
            "description": (description or "").strip(),
            "reference_image_path": str(dst),
            "face_score": face_score,
            "registered_at": time.time(),
        }
        (char_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(
            "Registered character %s (face_score=%.2f, has_desc=%s)",
            character_id, face_score, bool(meta["description"]),
        )
        return meta

    def list_characters(self) -> list[dict[str, Any]]:
        """List every registered character (best-effort, skips bad entries)."""
        out: list[dict[str, Any]] = []
        if not self._character_dir.exists():
            return out
        for entry in sorted(self._character_dir.iterdir()):
            if not entry.is_dir():
                continue
            meta_path = entry / "meta.json"
            if not meta_path.exists():
                continue
            try:
                out.append(json.loads(meta_path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                logger.debug("Skipping malformed character meta %s", meta_path, exc_info=True)
        return out

    def get_character(self, character_id: str) -> dict[str, Any] | None:
        """Return a single character's meta, or None if missing."""
        try:
            meta_path = self._character_path(character_id) / "meta.json"
        except ValueError:
            return None
        if not meta_path.exists():
            return None
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def delete_character(self, character_id: str) -> bool:
        """Remove a character's reference + meta. Returns True if deleted."""
        try:
            char_dir = self._character_path(character_id)
        except ValueError:
            return False
        if not char_dir.exists():
            return False
        for fn in ("reference.png", "meta.json"):
            f = char_dir / fn
            if f.exists():
                try:
                    f.unlink()
                except OSError:
                    logger.debug("Could not unlink %s", f, exc_info=True)
        try:
            char_dir.rmdir()
        except OSError:
            # Directory may have stray files — log and keep going.
            logger.debug("Could not rmdir %s", char_dir, exc_info=True)
        return True

    def _extract_face_score(self, image_path: Path) -> float:
        """Run insightface FaceAnalysis if available, otherwise sentinel 0.0.

        Returns the detected face's `det_score` (insightface convention).
        Used by the frontend to surface "this picture has no visible face,
        try a clearer headshot" UX, but never blocks registration — a
        character reference of a non-face (a logo, a creature) is valid.
        """
        if self._stub_mode:
            # Deterministic stub score so frontend tests don't churn.
            digest = hashlib.sha256(image_path.read_bytes()).digest()
            return round((digest[0] / 255.0) * 0.9 + 0.05, 3)
        try:
            # insightface is an optional dep — it pulls onnxruntime which
            # may or may not be installed in every wan2gp environment.
            import numpy as np
            from insightface.app import FaceAnalysis  # type: ignore[import-not-found]
        except ImportError:
            logger.info(
                "insightface not installed; skipping face_score detection "
                "for %s (Phase 6C-light: textual reference works without it)",
                image_path.name,
            )
            return 0.0
        try:
            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1)
            with Image.open(image_path) as img:
                arr = np.array(img.convert("RGB"))[..., ::-1]  # PIL RGB -> insightface BGR
            faces = app.get(arr)
        except Exception:
            logger.warning("FaceAnalysis failed on %s", image_path, exc_info=True)
            return 0.0
        if not faces:
            return 0.0
        scores = [float(getattr(f, "det_score", 0.0)) for f in faces]
        return round(max(scores), 3)

    def build_character_suffix(self, character_ids: list[str] | None) -> str:
        """Compose a prompt suffix from registered characters.

        Returns "" when there are no character_ids or none resolve. The
        resulting string follows NovelAI V4-style per-character framing:

            ", featuring <name1> (<desc1>); <name2> (<desc2>)"

        Unknown ids are silently skipped — the alternative (404 on the
        whole generate call) would break the UX in the common case where
        a user deletes a character mid-comic.
        """
        if not character_ids:
            return ""
        parts: list[str] = []
        for cid in character_ids:
            meta = self.get_character(cid)
            if meta is None:
                continue
            name = str(meta.get("name") or cid).strip()
            desc = str(meta.get("description") or "").strip()
            if desc:
                parts.append(f"{name} ({desc})")
            elif name:
                parts.append(name)
        if not parts:
            return ""
        return ", featuring " + "; ".join(parts)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    async def generate(
        self,
        alias: str,
        prompt: str,
        *,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        reference_image: Image.Image | None = None,
        mask: Image.Image | None = None,
        character_ids: list[str] | None = None,
        character_embeddings: list[bytes] | None = None,
        controlnet_input: dict | None = None,
    ) -> tuple[Image.Image, int]:
        """Generate a single image. Returns (image, seed_used).

        i2i/inpaint inputs (reference_image, mask) are only honored for
        aliases whose spec has supports_inpaint=True (currently qwen-image-edit).

        `character_ids` (Phase 6C-light) injects each registered character's
        textual description into the prompt. `character_embeddings` is reserved
        for Phase 6C-full visual IP-Adapter conditioning and currently logs a
        warning when supplied — diffsynth's qwen-image-edit / z-image
        pipelines do not expose first-class IP-Adapter hooks yet.

        `controlnet_input` (Phase 6D) — when supplied, the manager promotes
        the alias to its ControlNet sibling (e.g. z-image-turbo ->
        z_image_control2_1). Expected shape::

            {
                "mode": "pose" | "depth" | "canny" | "lineart" | "scribble",
                "image": PIL.Image.Image,        # already-preprocessed hint
                "strength": float = 0.7,         # control_net_weight
            }

        Callers are responsible for preprocessing the raw photo / sketch
        before reaching the manager — see `app.t2i.preprocessors` for the
        helpers. Raises ValueError when controlnet_input is supplied but
        the spec doesn't support ControlNet.
        """
        spec = self.resolve(alias)
        # Phase 6D — promote to ControlNet variant when control input is present.
        cn_spec = spec
        if controlnet_input is not None:
            if not spec.supports_controlnet or spec.controlnet_model_type is None:
                raise ValueError(
                    f"Alias {spec.alias!r} does not support controlnet_input — "
                    f"use 'z-image-turbo' or 'z-image-control' instead."
                )
            # Swap the model_type for inference but keep `spec` for default
            # steps / guidance unless the ControlNet alias has its own spec.
            cn_alias = "z-image-control" if "z-image-control" in self._specs_by_alias else spec.alias
            cn_spec = self._specs_by_alias.get(cn_alias, spec)
        self.ensure_loaded(cn_spec.alias if controlnet_input is not None else spec.alias)

        if character_embeddings:
            logger.warning(
                "character_embeddings supplied but Phase 6C-full (visual "
                "IP-Adapter conditioning) is not wired into %s yet — "
                "falling back to textual reference via character_ids.",
                spec.alias,
            )

        # Textual reference injection. Stays out of the negative prompt so
        # the names don't get penalised; tacked onto the end of the main
        # prompt with NovelAI V4-style "featuring …" framing.
        char_suffix = self.build_character_suffix(character_ids)
        full_prompt = (prompt + char_suffix) if char_suffix else prompt

        # Pick defaults from the (possibly promoted) ControlNet spec when
        # controlnet_input is set — Z-Image Turbo CN v2.1 ships with
        # `num_inference_steps=9`, slightly above the no-control 8.
        defaults_spec = cn_spec if controlnet_input is not None else spec
        if num_inference_steps is None:
            num_inference_steps = defaults_spec.default_steps
        if guidance_scale is None:
            guidance_scale = defaults_spec.default_guidance

        if seed is None:
            import random

            seed = random.randint(0, 2**31 - 1)

        if self._stub_mode:
            # Match InpaintPipelineManager stub: solid color, no GPU work
            stub_alias = cn_spec.alias if controlnet_input is not None else spec.alias
            digest = hashlib.sha256(
                f"{stub_alias}:{full_prompt}:{seed}".encode()
            ).digest()
            color = (digest[0], digest[1], digest[2])
            return Image.new("RGB", (width, height), color), seed

        if (reference_image is not None or mask is not None) and not spec.supports_inpaint:
            raise ValueError(
                f"Alias {spec.alias!r} does not support reference_image/mask — "
                f"use 'qwen-image-edit' for i2i/inpaint workflows."
            )

        settings = self._build_wangp_settings(
            spec=cn_spec if controlnet_input is not None else spec,
            prompt=full_prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            reference_image=reference_image,
            mask=mask,
            controlnet_input=controlnet_input,
        )

        result = await self._run_wangp(settings)
        image = self._extract_first_image(result)
        return image, seed

    # ------------------------------------------------------------------
    # Wan2GP plumbing
    # ------------------------------------------------------------------

    def _build_wangp_settings(
        self,
        *,
        spec: T2IModelSpec,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        reference_image: Image.Image | None,
        mask: Image.Image | None,
        controlnet_input: dict | None = None,
    ) -> dict[str, Any]:
        # When controlnet_input is set we route through the explicit
        # `controlnet_model_type` (e.g. z_image_control2_1). Otherwise we
        # use the spec's plain `model_type`.
        if controlnet_input is not None and spec.controlnet_model_type:
            model_type = spec.controlnet_model_type
        else:
            model_type = spec.model_type

        settings: dict[str, Any] = {
            "model_type": model_type,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "resolution": f"{width}x{height}",
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "batch_size": 1,
        }
        # How an edit hands the engine its picture. This used to be
        # `image_start`, which is a VIDEO start frame: `wgp.py` keeps it only
        # when `image_prompt_type` carries "S", and nulls it otherwise — and it
        # nulls `image_mask` too unless `video_prompt_type` carries "V" and "A".
        # So every local edit ran as plain text-to-image, with nothing failing.
        # The edit families (qwen edit v1/2509/2511, flux kontext) take it as:
        #   - no mask: a conditional image in `image_refs`, `video_prompt_type`
        #     "KI" (the first image is the main subject), `image_mode` 1;
        #   - a mask:  the picture as the control image `image_guide` plus
        #     `image_mask`, `video_prompt_type` "VAG", `image_mode` 2 — what
        #     `wgp.py` switches an inpaint-capable model to for image inpaint.
        if reference_image is not None:
            picture = _image_to_temp_path(reference_image, prefix="t2i_ref_")
            if mask is None:
                settings["image_mode"] = 1
                settings["video_prompt_type"] = _EDIT_BY_REFERENCE
                settings["image_refs"] = [picture]
            else:
                settings["image_mode"] = 2
                settings["video_prompt_type"] = _EDIT_UNDER_MASK
                settings["image_guide"] = picture
                settings["image_mask"] = _image_to_temp_path(
                    mask, prefix="t2i_mask_", grayscale=True
                )
                # Masked Denoising: the brushed area may reuse what was under
                # it, which is what "recolour this" needs. Mode 1 (LoRA
                # inpainting) paints the area "completely unrelated to masked
                # content" and needs a LoRA only qwen v1 preloads.
                settings["model_mode"] = _MASKED_DENOISING
                settings["denoising_strength"] = 1.0
                settings["masking_strength"] = 1.0
        elif mask is not None:
            raise ValueError("a mask without a picture has nothing to edit")

        # Phase 6D — ControlNet hint plumbing.
        # wgp.py expects:
        #   - image_mode > 0 (image output, not video)
        #   - video_prompt_type letters: control type ("P"/"D"/"E"/"S") + "V"
        #   - image_guide = path to the preprocessed hint
        #   - control_net_weight in [0, 1.5]
        if controlnet_input is not None:
            from app.t2i.preprocessors import video_prompt_type_for_mode

            mode = str(controlnet_input.get("mode", "")).lower()
            hint_image = controlnet_input.get("image")
            strength = float(controlnet_input.get("strength", 0.75))
            if hint_image is None:
                raise ValueError("controlnet_input.image is required")
            if not isinstance(hint_image, Image.Image):
                raise TypeError(
                    "controlnet_input.image must be a PIL.Image.Image — "
                    "callers must preprocess via app.t2i.preprocessors first."
                )

            settings["image_mode"] = 1
            settings["video_prompt_type"] = video_prompt_type_for_mode(mode)
            settings["image_guide"] = _image_to_temp_path(
                hint_image, prefix=f"t2i_cn_{mode}_"
            )
            settings["control_net_weight"] = max(0.0, min(strength, 1.5))
        return settings

    async def _run_wangp(self, settings: dict[str, Any]) -> Any:
        """Call WanGPSession.run_task() inside an executor (it's blocking)."""
        from app.services.wangp_session import init_wangp_session

        session = await init_wangp_session()
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, session.run_task, settings)
        if not getattr(result, "success", False):
            errors = getattr(result, "errors", None) or []
            msg = "; ".join(str(e) for e in errors) or "T2I generation failed"
            raise RuntimeError(msg)
        return result

    @staticmethod
    def _extract_first_image(result: Any) -> Image.Image:
        files = list(getattr(result, "generated_files", None) or [])
        if not files:
            raise RuntimeError("T2I generation produced no output files")
        path = Path(files[0])
        if not path.exists():
            raise RuntimeError(f"T2I output missing: {path}")
        # wgp.py wraps single-image generations into a 1-frame mp4 container
        # by default — for the t2i flow we need the raw frame, not a video.
        # imageio's video reader handles ffmpeg-decoded frames natively.
        if path.suffix.lower() in (".mp4", ".webm", ".mov", ".avi"):
            try:
                import imageio
            except ImportError as e:
                raise RuntimeError(
                    f"T2I output is a video file ({path.suffix}) but imageio "
                    f"is not installed to extract the frame: {e}"
                ) from e
            with imageio.get_reader(str(path)) as reader:
                frame = reader.get_data(0)
            return Image.fromarray(frame).convert("RGB")
        with Image.open(path) as img:
            return img.convert("RGB").copy()


def _image_to_temp_path(image: Image.Image, *, prefix: str, grayscale: bool = False) -> str:
    """Save a PIL image to a temp PNG and return the absolute path.

    Wan2GP's ATTACHMENT_KEYS resolves file paths natively, so writing to a temp
    file is the simplest way to bridge PIL -> Wan2GP without re-encoding twice.
    """
    import tempfile

    mode = "L" if grayscale else "RGB"
    buf = io.BytesIO()
    image.convert(mode).save(buf, format="PNG")
    tmp = tempfile.NamedTemporaryFile(suffix=".png", prefix=prefix, delete=False)
    tmp.write(buf.getvalue())
    tmp.close()
    return tmp.name
