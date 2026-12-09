"""Runtime registry — discovers, installs, and manages runtime plugins."""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from worker_agent.runtime_adapter import GPUInfo, RuntimeAdapter

logger = logging.getLogger("worker-agent.registry")

ROOT = Path(__file__).resolve().parent.parent

#: Model families an LLM runtime will happily serve and nobody can converse
#: with: speech, audio and embeddings.
#:
#: Matched as substrings of the lowercased model name, because that is the only
#: field that separates them. See `RuntimeRegistry.text_capabilities` for the
#: evidence -- Ollama reports `completion` for a text-to-speech model, and the
#: architecture of a fine-tune is the architecture it was fine-tuned from.
#:
#: Add to it. An entry costs one model's worth of chat traffic if it is wrong;
#: a missing entry costs a user a confident wrong answer.
NOT_FOR_CONVERSATION = (
    # speech and audio
    "orpheus",
    "whisper",
    "bark",
    "kokoro",
    "xtts",
    "parler",
    "styletts",
    "musicgen",
    "audiogen",
    "sesame",
    "csm-",
    "vall-e",
    "fish-speech",
    # embeddings and rerankers -- `capabilities` names these honestly where a
    # caller can see it, but this registry only ever gets the model's name
    "embed",
    "bge-",
    "gte-",
    "e5-",
    "rerank",
    "nomic-",
    "arctic-",
)

#: Escape hatch for both directions, comma-separated:
#:   NAL_NET_TEXT_MODELS=orpheus        -- yes it is, I know what I have
#: The list above is a heuristic, and a heuristic that an owner cannot
#: override is a heuristic that eventually costs somebody their own hardware.
TEXT_MODELS_ENV = "NAL_NET_TEXT_MODELS"


def speaks_rather_than_writes(name: str) -> bool:
    """Whether this model produces something other than a reply.

    Never raises and never guesses beyond the table: an unrecognised name is
    treated as text, which is the direction that keeps a legitimate model
    earning.
    """
    low = (name or "").strip().lower()
    if not low:
        return False
    forced = {
        n.strip().lower() for n in os.environ.get(TEXT_MODELS_ENV, "").split(",") if n.strip()
    }
    if low in forced or low.split(":")[0] in forced:
        return False
    return any(marker in low for marker in NOT_FOR_CONVERSATION)


@dataclass
class RuntimeInfo:
    """Metadata about a runtime plugin."""
    id: str                          # e.g. "wan2gp", "ollama", "ue_models"
    name: str                        # e.g. "Video Generation (Wan2GP)"
    description: str = ""
    category: str = "inference"      # inference, llm, 3d
    installed: bool = False
    enabled: bool = False
    adapter: RuntimeAdapter | None = None
    capabilities: list[str] = field(default_factory=list)
    gpu_info: GPUInfo | None = None
    # How to ask again whether this runtime is still there.
    #
    # For nine runtimes `enabled` above is a LIVE answer -- `check_service_health`
    # against a port somebody else is holding -- and a live answer read once at
    # startup goes stale. Carrying the same callable here is what lets
    # `worker_agent.liveness` re-ask the identical question later instead of
    # re-deriving it, which is how two spellings of one predicate drift apart.
    #
    # None means `enabled` was not a live answer (it ran in-process, or was
    # decided from files on disk), so there is nothing here to go stale.
    health: Callable[[], bool] | None = None


class RuntimeRegistry:
    """Manages all available runtime plugins."""

    def __init__(self):
        self._runtimes: dict[str, RuntimeInfo] = {}

    def register(self, info: RuntimeInfo) -> None:
        self._runtimes[info.id] = info
        logger.info("Registered runtime: %s (%s)", info.id, info.name)

    def get(self, runtime_id: str) -> RuntimeInfo | None:
        return self._runtimes.get(runtime_id)

    def all(self) -> list[RuntimeInfo]:
        return list(self._runtimes.values())

    def enabled(self) -> list[RuntimeInfo]:
        return [r for r in self._runtimes.values() if r.enabled and r.adapter]

    def all_capabilities(self) -> list[str]:
        """Combined capabilities from all enabled runtimes."""
        caps = []
        for r in self.enabled():
            caps.extend(r.capabilities)
        return caps

    def text_capabilities(self) -> list[str]:
        """The subset of `all_capabilities` that will hold a conversation.

        The flat list is two vocabularies at once -- `image_segment` and
        `inpaint` are capability names, `qwen3` is a model somebody pulled --
        and nothing in it says which is which. Nothing downstream can work it
        out either: the hub matches strings, and a client sorting the list
        alphabetically lands on an image model. The BRAIN phone did exactly
        that, asked for a model no machine serves, and waited out the 60-second
        dispatch timeout on every turn while this worker sat idle (measured
        2026-09-06).

        This registry is the only place that knows, because `category` is
        declared here per runtime and exactly one runtime declares `llm`. So it
        is the place that answers, and the answer travels: worker registration
        -> `workers.text_models` -> the group's `text_models`.

        Additive on purpose. The same names stay in `all_capabilities`, routing
        is untouched, and a hub that has never heard of the field simply
        ignores it.

        ## The runtime's category is necessary and not sufficient

        `category="llm"` is a property of the RUNTIME, and the LLM runtime is
        Ollama, which serves whatever its owner has pulled. That is not always
        something you can talk to.

        Found on the owner's own machine 07.09.2026, from the phone. Ollama
        held two models, `qwen3` and `orpheus` -- Orpheus-3B, which is a
        text-to-SPEECH model. Both were declared text models, the phone took
        the first one alphabetically, and a request for a 600-word essay about
        mountains came back as:

            brian: I'm not your doormat!

        A TTS sample line, in a chat bubble, with no error anywhere. The hub
        logged `Job 081a1566 queued (model=orpheus)` and then `ran on user
        87's own worker`, completed, earned=0.00. Every layer agreed it had
        succeeded. That is the worst shape a defect can take here: not a
        failure the user can see, but a confident wrong answer attributed to
        the assistant.

        ## Why the check is on the NAME

        Because nothing better exists locally. Ollama's own `/api/show`
        reports `capabilities: ['tools', 'completion']` for Orpheus and
        `['completion', 'tools', 'thinking']` for Qwen3 -- `completion` for
        both, since a speech model does generate tokens. `general.architecture`
        says `llama` for Orpheus, which is true and useless; it is a llama
        fine-tune. The only field that distinguishes them is
        `general.basename`: `Orpheus-3B-0.1-Ft`.

        So this matches names, and says so rather than pretending to be a
        capability check. `capabilities` containing `embedding` IS
        authoritative and is used where it can be -- but Ollama does not report
        it through the path this registry has, so the name list carries the
        embedding families too.

        The list will be incomplete; that is the nature of it. It fails in the
        safe direction on both sides: a text model wrongly listed here costs
        the owner one model's worth of chat traffic and is visible immediately,
        while a speech model wrongly absent produces the defect above. New
        entries go in as they are met.
        """
        caps = []
        for r in self.enabled():
            if r.category == "llm":
                caps.extend(c for c in r.capabilities if not speaks_rather_than_writes(c))
        return caps

    def find_runtime_for_model(self, model: str) -> RuntimeInfo | None:
        """Find which runtime handles a given model name."""
        for r in self.enabled():
            if model in r.capabilities:
                return r
        return None

    def first_gpu_info(self) -> GPUInfo:
        """GPU info from first enabled runtime (they share the same GPU)."""
        for r in self.enabled():
            if r.gpu_info and r.gpu_info.model != "Unknown":
                return r.gpu_info
        return GPUInfo()


def discover_runtimes(start_services: bool = False) -> RuntimeRegistry:
    """Discover and initialize all available runtimes.

    `start_services` is off by default and must stay that way. Discovery is
    read-only for every caller that only wants to know what this machine could
    do -- the panel, `launcher_ui`'s status screen, and the tests. Only
    `worker_agent.agent`, which is the process that will actually be handed
    jobs, passes True, and today only the ACE-Step runtime does anything with
    it (every other runtime here either runs in-process or attaches to a server
    somebody else started).
    """
    registry = RuntimeRegistry()

    # Wan2GP runtime (video generation)
    try:
        from runtimes.wan2gp_runtime import create_wan2gp_runtime
        info = create_wan2gp_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("Wan2GP runtime not available: %s", e)

    # Ollama runtime (LLM)
    try:
        from runtimes.ollama_runtime import create_ollama_runtime
        info = create_ollama_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("Ollama runtime not available: %s", e)

    # Prism-llama runtime (ternary Bonsai chat models)
    try:
        from runtimes.prism_runtime import create_prism_runtime
        info = create_prism_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("Prism runtime not available: %s", e)

    # UE Worlds runtime (3D generation)
    try:
        from runtimes.ue_worlds_runtime import create_ue_worlds_runtime
        info = create_ue_worlds_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("UE Worlds runtime not available: %s", e)

    # ACE-Step runtime (music)
    try:
        from runtimes.ace_step_runtime import create_ace_step_runtime
        info = create_ace_step_runtime(start_services=start_services)
        registry.register(info)
    except Exception as e:
        logger.debug("ACE-Step runtime not available: %s", e)

    # T2I runtime (text-to-image, runs inside the main wan2gp service)
    try:
        from runtimes.t2i_runtime import create_t2i_runtime
        info = create_t2i_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("T2I runtime not available: %s", e)

    # BitNet embeddings (CPU-only, so it never competes with a GPU job)
    try:
        from runtimes.bitnet_embed_runtime import create_bitnet_embed_runtime
        info = create_bitnet_embed_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("BitNet embedding runtime not available: %s", e)

    # Typed decisions, if a /v1/systemone server is running beside the worker.
    # Attached to, never started: see the module docstring.
    try:
        from runtimes.system_one_runtime import create_system_one_runtime
        info = create_system_one_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("System One runtime not available: %s", e)

    # ComfyUI, if the operator is running one. Unlike every other entry here we
    # do not install or start it -- it is someone else's server with someone
    # else's models, and we attach to it. See the module docstring.
    try:
        from runtimes.comfyui_runtime import create_comfyui_runtime
        info = create_comfyui_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("ComfyUI runtime not available: %s", e)

    # Pose-extract runtime (DWPose keypoints, runs inside the main wan2gp service)
    try:
        from runtimes.pose_runtime import create_pose_runtime
        info = create_pose_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("Pose runtime not available: %s", e)

    # Segment runtime (SAM 2 image segmentation, runs inside the main wan2gp service)
    try:
        from runtimes.segment_runtime import create_segment_runtime
        info = create_segment_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("Segment runtime not available: %s", e)

    # Inpaint runtime (SD-XL inpainting, runs inside the main wan2gp service)
    try:
        from runtimes.inpaint_runtime import create_inpaint_runtime
        info = create_inpaint_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("Inpaint runtime not available: %s", e)

    # Vision runtime (VLM face detection, runs inside the main wan2gp service)
    try:
        from runtimes.vision_runtime import create_vision_runtime
        info = create_vision_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("Vision runtime not available: %s", e)

    # Enhance runtime (Real-ESRGAN single-image upscale, runs inside the main wan2gp service)
    try:
        from runtimes.enhance_runtime import create_enhance_runtime
        info = create_enhance_runtime()
        registry.register(info)
    except Exception as e:
        logger.debug("Enhance runtime not available: %s", e)

    return registry
