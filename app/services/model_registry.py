"""Model registry — scans Wan2GP defaults/*.json and builds a catalog.

On startup the registry reads every JSON config from the Wan2GP defaults
directory, extracts model metadata and generation constraints, and caches
the results in memory for fast API access.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from app.models.schemas import ModelConstraints, ModelInfo

logger = logging.getLogger(__name__)

# Architectures that accept an image input (I2V / animate / edit).
#
# The authoritative upstream signal is ``image_prompt_types_allowed`` containing
# "S" (start image), but a handler only computes it inside a *loaded* engine, so
# it cannot be read from ``defaults/*.json``. Entries here are transcribed from
# the branch of the owning handler that a given architecture takes. Re-derive on
# a re-vendor with:
#     grep -n image_prompt_types_allowed Wan2GP/models/*/*handler*.py
_I2V_ARCHITECTURES: set[str] = {
    "i2v", "i2v_2_2", "animate", "phantom_14B", "phantom_1.3B",
    "fantasy", "fun_inp", "fun_inp_1.3B",
    "hunyuan_i2v", "hunyuan_1_5_i2v", "hunyuan_1_5_480_i2v",
    "hunyuan_1_5_480_i2v_step_distilled",
    "hunyuan_avatar", "hunyuan_custom_edit",
    "lucy_edit", "lucy_edit_1_1", "lucy_edit_fastwan", "lucy_edit_fastwan_1_1",
    "chrono_edit", "chrono_edit_distill",
    "flf2v_720p",
    "k5_lite_i2v", "k5_pro_i2v",
    "longcat_avatar", "longcat_avatar_multi", "longcat_video",
    "multitalk", "multitalk_720p", "infinitetalk", "infinitetalk_multi",
    "i2v_2_2_multitalk",
    "moviigen",
    # --- WanGP 12.53 re-vendor (2026-08-17) -------------------------------
    # models/ltx2/ltx2_handler.py: the non-JoyAI branch -> "TSEVL" (start +
    # end frame). Covers all three LTX-2.5 checkpoints, which share this arch.
    "ltx2_25_22B",
    # Same handler, JoyAI branch -> "TSV".
    "joyai_echo",
    # models/minimax_h3/minimax_h3_handler.py: both branches -> "TSEVL".
    # fl2va is first-and-last-frame-to-video+audio, ref2va is reference-to-
    # video+audio; neither is usable without an image input at all.
    "minimax_h3_fl2va", "minimax_h3_fl2va_pruned",
    "minimax_h3_ref2va", "minimax_h3_ref2va_pruned",
    # models/wan/wan_handler.py: `elif animate2:` -> "TSVL".
    "animate2",
    # models/wan/wan_handler.py: `elif scail2:` -> "TSV".
    "scail2_14B",
}

# Architectures that produce images only (no video).
#
# Membership mirrors the upstream family handlers that set
# ``extra_model_def["image_outputs"] = True`` in ``Wan2GP/models/*/*_handler.py``.
# Most of those handlers set it in code rather than in ``defaults/*.json``, so
# the JSON configs alone cannot tell us (only 11 of 206 carry the flag) — hence
# this table. When re-vendoring, re-derive it with:
#     grep -rn image_outputs Wan2GP/models/*/*handler*.py
_IMAGE_ONLY_ARCHITECTURES: set[str] = {
    "flux", "flux_schnell", "flux_dev_umo", "flux_dev_uso",
    "flux_chroma", "flux_chroma_radiance", "flux_krea",
    "flux_srpo", "flux_srpo_uso", "flux_dev_kontext",
    "flux_dev_kontext_dreamomni2",
    "flux2_dev", "flux2_dev_nvfp4",
    "flux2_klein_4b", "flux2_klein_9b",
    "flux2_klein_base_4b", "flux2_klein_base_9b",
    # models/krea2/krea2_handler.py
    "krea2_raw", "krea2_raw_edit", "krea2_turbo", "krea2_turbo_edit",
    # models/z_image/z_image_handler.py
    "z_image", "z_image_base",
    "z_image_control", "z_image_control2", "z_image_control2_1",
    # models/hidream/hidream_handler.py
    "hidream_o1", "hidream_o1_dev",
    # models/ideogram4/ideogram4_handler.py
    "ideogram4", "ideogram4_turbotime",
    # models/qwen/qwen_handler.py — sets image_outputs unconditionally
    "qwen_image_20B", "qwen_image_layered_20B",
    "qwen_image_edit_20B",
    "qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B",
    # models/wan/wan_handler.py — image_outputs=True in the chrono_edit branch.
    # Both chrono_edit and chrono_edit_distill carry architecture "chrono_edit".
    "chrono_edit",
}

# Architectures for audio/TTS models.
#
# Mirrors the handlers under ``Wan2GP/models/TTS/`` plus the LTX-2 audio handler
# (``models/ltx2/ltx_audio_tts_handler.py``, which owns dramabox/scenema).
# Kept as an explicit table because three of these — chatterbox, heartmula and
# yue — carry no ``duration_seconds`` in their config, so the data-driven audio
# signal in _detect_category() misses them.
_AUDIO_ARCHITECTURES: set[str] = {
    "ace_step_v1", "ace_step_v1_5",
    "ace_step_v1_5_turbo_lm_0_6b", "ace_step_v1_5_turbo_lm_1_7b",
    "ace_step_v1_5_turbo_lm_4b",
    "chatterbox",
    # models/TTS/heartmula_handler.py — "Music HeartMuLa …", no duration_seconds
    "heartmula_oss_3b",
    # models/TTS/*_handler.py
    "index_tts2",
    "kugelaudio_0_open",
    "omnivoice",
    "qwen3_tts_base", "qwen3_tts_customvoice", "qwen3_tts_voicedesign",
    "stable_audio3_small", "stable_audio3_medium",
    # models/ltx2/ltx_audio_tts_handler.py
    "dramabox_audio", "scenema_audio",
    # WanGP 12.53: models/minimax_h3/minimax_h3_handler.py. Its config DOES
    # carry duration_seconds, so the data-driven signal already catches it —
    # listed anyway so the table stays a complete inventory of audio families.
    "minimax_music3",
}

# Family detection from architecture / name / group fields
_FAMILY_PATTERNS: list[tuple[str, str]] = [
    # Specific non-Wan families first (to avoid false positives from
    # generic patterns like "t2v" or "i2v" that also appear in their names)
    ("hunyuan", "hunyuan"),
    ("flux", "flux"),
    ("ltx", "ltx"),
    ("kandinsky", "kandinsky"),
    ("k5_", "kandinsky"),
    ("ace_step", "ace_step"),
    ("chatterbox", "chatterbox"),
    ("longcat", "longcat"),
    ("heartmula", "heartmula"),
    # Families owned by their own upstream handler directory
    # (Wan2GP/models/<family>/). Derived from which handler declares each
    # architecture in query_supported_types(); re-derive on the next re-vendor
    # with: grep -rlF '"<architecture>"' Wan2GP/models/*/*handler*.py
    ("krea2", "krea2"),
    ("z_image", "z_image"),
    ("hidream", "hidream"),
    ("ideogram4", "ideogram4"),
    ("magi_human", "magi_human"),
    ("qwen_image", "qwen"),
    # WanGP 12.53. Two SEPARATE upstream handlers, deliberately mapped to one
    # family because they are one vendor's line to a user:
    #   models/minimax_h3/minimax_h3_handler.py  -> the 4 H3 video archs
    #   models/TTS/minimax_music3/…_handler.py   -> minimax_music3 (audio)
    # Category already separates them, so a shared family is safe.
    ("minimax_h3", "minimax"),
    ("minimax_music", "minimax"),
    # Audio/TTS handlers under Wan2GP/models/TTS/
    ("qwen3_tts", "qwen3_tts"),
    ("stable_audio3", "stable_audio3"),
    ("index_tts2", "index_tts2"),
    ("kugelaudio", "kugelaudio"),
    ("omnivoice", "omnivoice"),
    # LTX-2 owned, despite names that suggest otherwise:
    # joyai_echo -> models/ltx2/ltx2_handler.py
    # dramabox_audio, scenema_audio -> models/ltx2/ltx_audio_tts_handler.py
    ("joyai_echo", "ltx"),
    ("dramabox", "ltx"),
    ("scenema", "ltx"),
    # Wan-family patterns (more specific before generic)
    ("wan2_2", "wan"),
    ("wan2.2", "wan"),
    ("wan2.1", "wan"),
    ("wan", "wan"),
    ("alpha", "wan"),
    ("lucy_edit", "wan"),
    ("chrono_edit", "wan"),
    ("fun_inp", "wan"),
    ("flf2v", "wan"),
    ("phantom", "wan"),
    ("fantasy", "wan"),
    ("animate", "wan"),
    ("mocha", "wan"),
    ("lynx", "wan"),
    ("moviigen", "wan"),
    ("multitalk", "wan"),
    ("infinitetalk", "wan"),
    ("ovi", "wan"),
    # Also Wan (models/wan/wan_handler.py, models/wan/df_handler.py) — the
    # names give no hint, so these were previously falling through to "other".
    ("vace", "wan"),
    ("scail", "wan"),
    ("recam", "wan"),
    ("kiwi_edit", "wan"),
    ("sky_df", "wan"),
    # Generic patterns last (these are very broad)
    ("t2v", "wan"),
    ("i2v", "wan"),
]


def _detect_family(architecture: str, name: str, group: str | None) -> str:
    """Infer a model family from architecture, name, and group."""
    # group field is the most explicit signal
    if group:
        group_lower = group.lower()
        for pattern, family in _FAMILY_PATTERNS:
            if pattern in group_lower:
                return family

    # Then try architecture
    arch_lower = architecture.lower()
    for pattern, family in _FAMILY_PATTERNS:
        if pattern in arch_lower:
            return family

    # Then try name
    name_lower = name.lower()
    for pattern, family in _FAMILY_PATTERNS:
        if pattern in name_lower:
            return family

    return "other"


def _fallback_category(architecture: str) -> str:
    """Category for an architecture this build has never seen.

    Reached only when neither the config's own fields nor the architecture
    tables above can classify a model — in practice, a model family the
    upstream engine gained since our last re-vendor.

    TODO(policy): decide what an unknown model should look like to the
    frontends. Returning "video" (below) is the historical behaviour and keeps
    new models visible and generatable, but a new *image* or *audio* family then
    shows up under a video filter with video-shaped UI (duration, fps). The
    alternative is a distinct value such as "unknown" that clients can group
    separately or hide — safer, but it makes every new upstream family invisible
    until someone updates the tables, and it widens the category enum that
    `ModelInfo.category` and the frontend ModelPicker share.
    """
    return "video"


def _detect_category(architecture: str, model_section: dict, data: dict) -> str:
    """Classify a model into "video", "image" or "audio".

    Signals are tried strongest-first, so that the ones which survive a
    re-vendor untouched win over the hand-maintained tables:

    1. **From the config itself.**
       - ``duration_seconds`` (top level) is present for every audio model and
         for no video or image one — 20/20 exact on WanGP 12.3456.
       - ``model.image_outputs`` is the same flag the engine uses to switch into
         image mode (see ``wgp.py`` ``image_mode``).
    2. **Architecture tables** above, for the upstream handlers that declare
       their output type only in Python and not in ``defaults/*.json``.
    3. **_fallback_category()** for anything still unrecognised.
    """
    if "duration_seconds" in data or architecture in _AUDIO_ARCHITECTURES:
        return "audio"
    if model_section.get("image_outputs") or architecture in _IMAGE_ONLY_ARCHITECTURES:
        return "image"
    return _fallback_category(architecture)


def _parse_resolution_list(raw: list) -> list[str]:
    """Parse the resolutions array from a config.

    Wan2GP stores resolutions as:
        [["1024x1024 (1:1)", "1024x1024"], ...]
    We extract just the resolution string (second element).
    """
    result: list[str] = []
    for item in raw:
        if isinstance(item, list) and len(item) >= 2:
            result.append(str(item[1]))
        elif isinstance(item, str):
            result.append(item)
    return result


def _parse_config(data: dict, filename: str) -> ModelInfo | None:
    """Parse a single Wan2GP defaults JSON dict into a ModelInfo.

    Returns None if the JSON lacks a ``model`` section.
    """
    model_section = data.get("model")
    if not model_section or not isinstance(model_section, dict):
        return None

    name: str = model_section.get("name", "")
    architecture: str = model_section.get("architecture", "")
    description: str = model_section.get("description", "")
    group: str | None = model_section.get("group")

    if not architecture:
        # Use filename stem as fallback
        architecture = Path(filename).stem

    # model_type is the config filename stem (matches GenerateRequest.model_type)
    model_type = Path(filename).stem

    family = _detect_family(architecture, name, group)
    category = _detect_category(architecture, model_section, data)

    # Build constraints
    default_resolution = data.get("resolution")
    available_resolutions = None
    resolutions_raw = model_section.get("resolutions")
    if resolutions_raw and isinstance(resolutions_raw, list):
        available_resolutions = _parse_resolution_list(resolutions_raw)

    default_video_length = data.get("video_length")
    default_num_inference_steps = data.get("num_inference_steps")
    default_guidance_scale = data.get("guidance_scale")
    default_flow_shift = data.get("flow_shift")

    supports_image_input = architecture in _I2V_ARCHITECTURES
    # Derive from the resolved category so the two can never disagree. Before
    # this, a config carrying image_outputs=True whose architecture was not in
    # _IMAGE_ONLY_ARCHITECTURES got constraints.image_only=True while category
    # stayed "video" (6 models on WanGP 12.3456: ideogram4*, qwen_image*).
    is_image_only = category == "image"

    constraints = ModelConstraints(
        default_resolution=str(default_resolution) if default_resolution else None,
        available_resolutions=available_resolutions,
        default_video_length=int(default_video_length) if default_video_length is not None else None,
        default_num_inference_steps=int(default_num_inference_steps) if default_num_inference_steps is not None else None,
        default_guidance_scale=float(default_guidance_scale) if default_guidance_scale is not None else None,
        default_flow_shift=float(default_flow_shift) if default_flow_shift is not None else None,
        supports_image_input=supports_image_input,
        image_only=is_image_only,
    )

    return ModelInfo(
        model_type=model_type,
        name=name or model_type,
        description=description,
        family=family,
        category=category,
        architecture=architecture,
        group=group,
        constraints=constraints,
        visible=True,
        config_filename=filename,
    )


class ModelRegistry:
    """In-memory catalog of all Wan2GP model configurations.

    Call :meth:`load` at startup with the path to the Wan2GP ``defaults``
    directory. The registry then exposes fast lookup methods.
    """

    def __init__(self) -> None:
        self._models: dict[str, ModelInfo] = {}
        self._families: list[str] = []

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self, defaults_dir: str | Path) -> int:
        """Scan *defaults_dir* for ``*.json`` files and parse them.

        Args:
            defaults_dir: Path to the Wan2GP ``defaults/`` folder.

        Returns:
            The number of models successfully loaded.
        """
        defaults_path = Path(defaults_dir)

        if not defaults_path.is_dir():
            logger.warning(
                "Wan2GP defaults directory not found: %s — model registry will be empty",
                defaults_path,
            )
            return 0

        loaded = 0
        for json_file in sorted(defaults_path.glob("*.json")):
            try:
                raw = json_file.read_text(encoding="utf-8")
                data = json.loads(raw)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Skipping malformed config %s: %s", json_file.name, exc)
                continue

            info = _parse_config(data, json_file.name)
            if info is None:
                logger.debug("Skipping %s — no 'model' section", json_file.name)
                continue

            self._models[info.model_type] = info
            loaded += 1

        # Build sorted family list
        families_set: set[str] = set()
        for m in self._models.values():
            if m.family:
                families_set.add(m.family)
        self._families = sorted(families_set)

        # Surface classification drift loudly. A re-vendor that adds an upstream
        # model family we do not know about is otherwise silently mislabelled,
        # and the frontends filter the picker on family + category — so the
        # models either vanish from every filter or show video-shaped controls.
        # This warning names exactly what the tables above are missing.
        unclassified = sorted({
            m.architecture for m in self._models.values() if m.family == "other"
        })
        if unclassified:
            logger.warning(
                "Model registry: %d architecture(s) unclassified (family='other') "
                "— add to _FAMILY_PATTERNS and the category tables: %s",
                len(unclassified),
                ", ".join(unclassified),
            )

        logger.info(
            "Model registry loaded: %d models, %d families from %s",
            loaded,
            len(self._families),
            defaults_path,
        )
        return loaded

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_all_models(self) -> list[ModelInfo]:
        """Return all loaded models, sorted by name."""
        return sorted(self._models.values(), key=lambda m: m.name.lower())

    def get_model(self, model_type: str) -> ModelInfo | None:
        """Return a single model by its ``model_type`` key, or None."""
        return self._models.get(model_type)

    def get_families(self) -> list[str]:
        """Return a sorted list of all model family names."""
        return list(self._families)

    def get_models_by_family(self, family: str) -> list[ModelInfo]:
        """Return all models belonging to a given family."""
        return sorted(
            [m for m in self._models.values() if m.family == family],
            key=lambda m: m.name.lower(),
        )

    def get_models_by_category(self, category: str) -> list[ModelInfo]:
        """Return all models of a given category (video, image, audio)."""
        return sorted(
            [m for m in self._models.values() if m.category == category],
            key=lambda m: m.name.lower(),
        )

    @property
    def total(self) -> int:
        """Total number of registered models."""
        return len(self._models)
