"""Video model catalog — friendly aliases over Wan2GP ``model_type`` strings.

Why this exists
---------------
``defaults/`` carries 216 model configs, of which 146 are video. Almost none of
them are appropriate to expose to a paying client: many are research variants,
many need weights nobody has downloaded, and the file stems (``ltx2_25_22B_
distilled_nvfp4``) are engine implementation detail that must stay free to
change. Meanwhile the nal-net hub keys its job queue on the ``model`` string a
client submits, so that string is a *contract* — once a worker advertises it,
changing it strands queued jobs.

So this module is the curated, stable surface: a small alias set we commit to,
each pinned to the engine ``model_type`` that currently implements it. It is the
exact counterpart of ``app/t2i/manager.py``'s ``_SPECS`` table for the image
path, and it is consumed the same way — ``GET /api/video/models`` publishes it,
``runtimes/wan2gp_runtime.py`` advertises the aliases to nal-net as worker
capabilities and resolves alias -> model_type at submit time.

Adding a model = one entry here. Nothing else in the worker changes.

On ``min_vram_gb``
-----------------
Wan2GP's whole premise is mmgp offloading: with enough system RAM almost
anything runs on almost any card, just slowly. So these numbers are NOT a
hardware fit test — they are the floor below which the job is slow enough that
taking it is worse for the marketplace than declining it and letting a bigger
worker have it. That is a policy call, and it is tunable per worker via
``NAL_NET_VRAM_HEADROOM_GB``.
"""

from __future__ import annotations

from dataclasses import dataclass

# Compute capability required for NVIDIA's NVFP4 4-bit format. Wan2GP gates it
# in `shared/qtypes/nvfp4.py` on `torch.cuda.get_device_capability() >= (10, 0)`
# — i.e. Blackwell (RTX 50-series / B-series) and newer. An NVFP4 checkpoint is
# therefore NOT a "runs on a small card" option: on anything older it does not
# run at all, despite being the smallest file.
NVFP4_MIN_COMPUTE_CAPABILITY = (10, 0)


@dataclass(frozen=True)
class VideoModelSpec:
    """One client-facing video model alias."""

    alias: str
    """Stable, client-facing name. This is what a client puts in the nal-net
    job's `model` field and what the worker advertises in `available_models`,
    so it is a wire contract — never rename one in place; add and deprecate."""

    model_type: str
    """Wan2GP `defaults/<stem>.json`. Free to change when upstream renames a
    checkpoint, as long as `alias` stays put."""

    label: str
    description: str

    weights_gb: float
    """Size of the quantised transformer this alias actually downloads (int8
    convrot where offered, GGUF/NVFP4 where that is the only build). Measured by
    HEAD against the upstream HuggingFace URLs on 2026-08-17 — the source of
    truth for `min_vram_gb` below and for the disk budget in
    `worker-models.curated.json`. Excludes the shared VAE / text encoder."""

    min_vram_gb: int
    """Advisory floor — see the module docstring. Used by the worker's VRAM
    preflight to decline (and re-queue) rather than accept a job it would run
    unusably slowly. Rule of thumb applied here: round `weights_gb` up to the
    next real card size, leaving room for activations."""

    supports_image_input: bool
    """Accepts a start frame (and usually an end frame) — i.e. i2v is possible.
    Mirrors `image_prompt_types_allowed` containing "S" in the upstream handler."""

    supports_audio_output: bool
    """Generates a synchronized soundtrack alongside the video."""

    default_fps: int
    max_duration_seconds: float
    """Ceiling this alias is willing to be asked for. Not an engine limit — a
    cost/queue-time guard, since nal-net prices video per output second."""

    requires_blackwell: bool = False
    """True for NVFP4 checkpoints (see NVFP4_MIN_COMPUTE_CAPABILITY)."""


# Declaration order is presentation order in `GET /api/video/models`.
# `t2v` and `i2v` MUST stay first and MUST keep their meaning: they are the
# generic aliases studioagent has submitted since before this table existed
# (see `src/pipeline/steps/s04b_video_generation.py`, `model_type or "t2v"`),
# and nal-net has queued jobs under those exact strings. They resolve to
# whatever we currently consider the sensible default.
#
# That default is now LTX-2.5, not LTX-2 (2026-09-06). It used to be
# `ltx2_distilled_gguf_q4_k_m` -- LTX-2 19B, a whole generation back -- and
# because `t2v`/`i2v` were the ONLY aliases whose weights were on disk, they
# were also the only video models this worker advertised. So the machine was
# serving the oldest checkpoint in the table and nothing else, which is the
# reverse of what the alias promises. LTX-2.5 is Lightricks' current release
# (August 2026); there is no LTX-3, in upstream Wan2GP or anywhere else.
#
# The alias is the wire contract and it is unchanged, so studioagent's queued
# `t2v` jobs keep working -- they just stop being served by last generation.
#
# No LTX-2 alias survives, in any spelling. `engine-model-files.json` therefore
# no longer carries `ltx2_distilled_gguf_q4_k_m` either, since nothing
# references it: the snapshot only enumerates model_types this catalog names.
# The 12.6 GB LTX-2 GGUF already on a worker's disk is now orphaned weight ->
# `scripts/reclaim_orphan_models.sh`.
#
# Every card class is covered by a 2.5 build: 24 GB by int8, 16 GB Blackwell by
# NVFP4, and 16 GB pre-Blackwell by `ltx2.5-int4` (AsymW4A8). That last one is
# why nothing has to fall back to LTX-2 -- see its entry below.
_SPECS: tuple[VideoModelSpec, ...] = (
    VideoModelSpec(
        alias="t2v",
        model_type="ltx2_25_22B_distilled",
        weights_gb=18.15,
        label="Text to Video (default)",
        description=(
            "LTX-2.5 22B distilled, int8. The current generation: synchronized "
            "audio, better prompt adherence, and the 8-step distilled workflow."
        ),
        min_vram_gb=24,
        supports_image_input=False,
        supports_audio_output=True,
        default_fps=24,
        max_duration_seconds=10.0,
    ),
    VideoModelSpec(
        alias="i2v",
        model_type="ltx2_25_22B_distilled",
        weights_gb=18.15,
        label="Image to Video (default)",
        description=(
            "Same checkpoint as `t2v`; the engine switches to image-conditioned "
            "generation when a start frame is supplied."
        ),
        min_vram_gb=24,
        supports_image_input=True,
        supports_audio_output=True,
        default_fps=24,
        max_duration_seconds=10.0,
    ),
    # --- WanGP 12.53 (2026-08-17) ----------------------------------------
    VideoModelSpec(
        alias="ltx2.5",
        model_type="ltx2_25_22B_distilled",
        weights_gb=18.15,
        label="LTX-2.5 Distilled 22B",
        description=(
            "Synchronized video AND soundtrack from one prompt, with optional "
            "start and end frames. 8-step distilled, native 1280x704. The "
            "current quality leader for open video."
        ),
        min_vram_gb=24,
        supports_image_input=True,
        supports_audio_output=True,
        default_fps=24,
        max_duration_seconds=10.0,
    ),
    VideoModelSpec(
        alias="ltx2.5-quality",
        model_type="ltx2_25_22B",
        weights_gb=18.15,
        label="LTX-2.5 Dev 22B",
        description=(
            "The Dev checkpoint of LTX-2.5 — prioritises prompt adherence over "
            "speed. Same 22B weights, non-distilled sampler."
        ),
        min_vram_gb=24,
        supports_image_input=True,
        supports_audio_output=True,
        default_fps=24,
        max_duration_seconds=10.0,
    ),
    VideoModelSpec(
        alias="ltx2.5-nvfp4",
        model_type="ltx2_25_22B_distilled_nvfp4",
        weights_gb=13.68,
        label="LTX-2.5 Distilled 22B (NVFP4)",
        # The SIZE saving here is unconditional; the SPEED saving is not, and on
        # this fleet it is currently not happening at all.
        #
        # Measured on the RTX 5060 Ti, 2026-09-06, engine log:
        #
        #     NVFP4: kernels unavailable; using fallback.
        #
        # `Wan2GP/shared/qtypes/nvfp4.py` takes its optimized path only from
        # `comfy_kitchen.backends.cuda` or `lightx2v_kernel.gemm`. Neither is
        # importable in the vendored engine env, and neither appears in the
        # engine's requirements, so a genuinely Blackwell card still runs the
        # dequantise fallback: the weights fit in 13.7 GB and the 4-bit maths
        # never happens.
        #
        # This is deliberately NOT walked back in `description`, which speaks
        # about the format and the card and stays true either way. Whether the
        # kernels are present is a property of an install, not of the model, and
        # saying otherwise in user-facing copy would be wrong on the first
        # machine that has them.
        # @todo install an NVFP4 kernel backend, or have the worker say plainly
        # that this alias is running unaccelerated
        description=(
            "LTX-2.5 in NVIDIA NVFP4 — 13.7 GB against the int8 build's 18.2. "
            "It requires a Blackwell GPU (compute capability 10.0+); on anything "
            "older the format is unsupported, not merely slow."
        ),
        min_vram_gb=16,
        supports_image_input=True,
        supports_audio_output=True,
        default_fps=24,
        max_duration_seconds=10.0,
        requires_blackwell=True,
    ),
    VideoModelSpec(
        alias="ltx2.5-int4",
        model_type="ltx2_25_22B_distilled_w4a8",
        weights_gb=14.35,
        label="LTX-2.5 Distilled 22B (INT4 W4A8)",
        description=(
            "LTX-2.5 in asymmetric W4A8 INT4 — 14.4 GB against the int8 "
            "build's 18.2, at a reported 80% of int8 quality. Unlike the NVFP4 "
            "build it needs no Blackwell GPU, so this is the 2.5-generation "
            "option for a 16 GB card the NVFP4 one cannot serve."
        ),
        min_vram_gb=16,
        supports_image_input=True,
        supports_audio_output=True,
        default_fps=24,
        max_duration_seconds=10.0,
    ),
    VideoModelSpec(
        alias="wan-animate2",
        model_type="animate2_distilled",
        weights_gb=15.86,
        label="Wan 2.2 Animate 2 14B Distilled",
        description=(
            "Character animation / motion transfer: drives a reference "
            "character with a control video. 10-step distilled."
        ),
        min_vram_gb=16,
        supports_image_input=True,
        supports_audio_output=False,
        default_fps=16,
        max_duration_seconds=8.0,
    ),
    VideoModelSpec(
        alias="minimax-h3",
        model_type="minimax_h3_ref2va_pruned",
        weights_gb=19.61,
        label="MiniMax H3 Ref2VA 20B (pruned)",
        description=(
            "Reference-image to video + audio. The pruned rank-8 build; the "
            "unpruned checkpoint is materially larger for a small quality gain."
        ),
        min_vram_gb=24,
        supports_image_input=True,
        supports_audio_output=True,
        default_fps=24,
        max_duration_seconds=8.0,
    ),
)


def nominal_vram_gb(vram_mb: float | int) -> int:
    """The card's marketed size in GB, which is what `min_vram_gb` speaks in.

    `min_vram_gb` is a card CLASS -- "this needs a 16 GB card" -- but nvidia-smi
    reports a 16 GB card as 16311 MiB, i.e. 15.93 GiB. Comparing the raw
    quotient made every card fail its own class: a 16 GB card declined every
    16 GB model and a 24 GB card declined LTX-2.5. Since 16 is the lowest floor
    in this table, that was *every* video job on *every* consumer GPU --
    accepted by no one, re-queued, and finally reaped by the hub watchdog.

    Rounding to the nearest GiB recovers the marketed size for every real card
    (16311 -> 16, 8192 -> 8, 24564 -> 24, 49140 -> 48).
    """
    return round((vram_mb or 0) / 1024)


BY_ALIAS: dict[str, VideoModelSpec] = {s.alias: s for s in _SPECS}

# Best-first order used by `model_manager` to decide which single video model a
# fresh worker is told to download. It cannot be derived from the table: the
# largest checkpoint that fits a card is `wan-animate2`, which is a specialist
# (it needs a control video) and useless as a general default, and the smallest
# is `ltx2.5-nvfp4`, which is the *better* model on the one class of card that
# can run it. So the ranking is a judgement call and lives here, next to the
# specs it ranks.
#
# `ltx2.5` before `ltx2.5-nvfp4`: on a card with the VRAM for it, the int8
# build beats the 4-bit one. `ltx2.5-quality` (Dev checkpoint) after both —
# prompt adherence over speed is the wrong trade for a worker paid per job.
# Specialist aliases are deliberately absent: nothing should download them
# until a client actually asks for one.
#
# `t2v` is no longer a distinct entry here. It used to sit last as the LTX-2
# fallback, and since it was also the alias every worker already had on disk,
# "last resort" and "what actually ran" were the same checkpoint. It now
# resolves to `ltx2_25_22B_distilled`, i.e. the same weights as `ltx2.5` —
# listing it again would just be a second name for the first line.
#
# `ltx2.5-int4` sits last of the 2.5 builds: it is the fallback for a card that
# can run neither the 24 GB int8 nor the Blackwell-only NVFP4, and on a card
# that CAN run one of those, a 4-bit build is not what you want. It is what
# keeps a 16 GB pre-Blackwell worker earning at all, which it could not do once
# LTX-2 was retired.
DEFAULT_DOWNLOAD_PREFERENCE: tuple[str, ...] = (
    "ltx2.5",
    "ltx2.5-nvfp4",
    "ltx2.5-quality",
    "ltx2.5-int4",
)


def all_specs() -> tuple[VideoModelSpec, ...]:
    """Every curated video alias, in presentation order."""
    return _SPECS


def aliases() -> list[str]:
    """Alias strings, in presentation order.

    This is exactly what the worker advertises to nal-net as `available_models`
    for the video runtime, so the hub only routes a video job to a worker that
    claims that specific model.
    """
    return [s.alias for s in _SPECS]


def resolve(alias: str) -> VideoModelSpec | None:
    """Look up a spec by alias. None when the alias is unknown."""
    return BY_ALIAS.get(alias)


def model_type_for(alias: str) -> str | None:
    """Engine `model_type` implementing `alias`, or None if unknown."""
    spec = BY_ALIAS.get(alias)
    return spec.model_type if spec else None
