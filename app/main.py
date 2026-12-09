"""NAL Wan2GP Service -- FastAPI application entry point.

Wraps the Wan2GP video generation engine for headless HTTP access.
Provides async job management via SmartQueue (model-affinity scheduling),
WanGPSession (official API), scene folder organization, and video file serving.
"""

from __future__ import annotations

import os as _os

# Newer GPUs (e.g. Blackwell / RTX 50-series) + mmgp layer-offload + PyTorch's
# `expandable_segments` allocator (which maps GPU memory with cuMemMap virtual
# addressing) double-map a segment when a module like the gemma3 text encoder is
# moved to the GPU -> CUDA error "resource already mapped", which crashes the
# whole engine mid-generation (seen on LTX-2 video; image models happened to
# dodge the offload path). The classic caching allocator (no cuMemMap) avoids
# the double-map. Must be set BEFORE torch initialises CUDA, i.e. before the
# engine import below. setdefault so an operator can still override per host.
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import depth as depth_api
from app.api import (
    enhance,
    generate,
    health,
    inpaint,
    models_groups,
    models_status,
    segment,
    vision,
    vram,
)
from app.api import gs as gs_api
from app.api import label_part_seg as label_part_seg_api
from app.api import label_rich_vision as label_rich_vision_api
from app.api import label_scene_graph as label_scene_graph_api
from app.api import label_v1 as label_v1_api
from app.api import layers as layers_api
from app.api import novel_view as novel_view_api
from app.api import pose as pose_api
from app.api import t2i as t2i_api
from app.config import settings
from app.engine.bootstrap import init_wgp
from app.enhance.manager import EnhanceManager
from app.gs.lgm_manager import LGMManager
from app.inpaint.pipeline import InpaintPipelineManager
from app.middleware.auth import AuthMiddleware
from app.photo3d.depth_manager import DepthManager
from app.pose.manager import PoseManager
from app.qwen_layered.manager import QwenLayeredManager
from app.seethrough.manager import SeeThroughManager
from app.segment.manager import SegmentManager
from app.services.job_manager import JobManager
from app.services.model_registry import ModelRegistry
from app.services.output_manager import OutputManager
from app.services.path_validator import register_allowed_root
from app.services.redis_client import close_redis, init_redis
from app.services.smart_queue import SmartQueue
from app.services.wangp_session import close_session, init_wangp_session
from app.t2i.manager import T2IManager
from app.vision.manager import VisionModelManager

try:
    from nal_sdk_base import setup_logging

    logger = setup_logging(settings, logger_name=__name__)
except ImportError:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialize engine on startup, clean up on shutdown."""
    logger.info("=== NAL Wan2GP Service starting ===")
    logger.info(
        "Config: wan2gp_path=%s  gpu=%s  profile=%d  attention=%s",
        settings.wan2gp_path,
        settings.gpu,
        settings.profile,
        settings.attention,
    )

    # Guard: fail fast if auth is enabled but the signing key is still the
    # development default. An operator must set NAL_WAN2GP_JWT_SIGN_KEY in
    # production so that issued tokens cannot be forged with the known key.
    _DEV_KEY = "dev-jws-sign-key-minimum-32-bytes-long"
    if settings.auth_enabled and settings.jwt_sign_key == _DEV_KEY:
        raise RuntimeError(
            "NAL_WAN2GP_JWT_SIGN_KEY must be changed from the default dev value "
            "when auth is enabled. Set NAL_WAN2GP_JWT_SIGN_KEY to a secret "
            "random string of at least 32 characters."
        )

    # Connect to Redis (graceful fallback to in-memory if unavailable)
    await init_redis(settings.redis_url)

    # Initialize the Wan2GP engine (imports wgp.py with gradio stub)
    # Still needed for model registry + backward compat
    wgp_module = init_wgp(
        wan2gp_path=settings.wan2gp_path,
        gpu=settings.gpu,
        profile=settings.profile,
        attention=settings.attention,
    )

    # Initialize WanGPSession (official API for generation)
    await init_wangp_session()

    # Load model registry from Wan2GP defaults
    model_registry = ModelRegistry()
    defaults_dir = Path(settings.wan2gp_path) / "defaults"
    count = model_registry.load(defaults_dir)
    logger.info("Model registry: %d models loaded from %s", count, defaults_dir)

    # Create output manager
    output_manager = OutputManager(output_dir=settings.output_dir)

    # Register allowed roots for video path validation
    register_allowed_root(output_manager.root)
    wan2gp_output = Path(settings.wan2gp_path).resolve() / "outputs"
    register_allowed_root(wan2gp_output)

    # Initialize vision model manager (lazy -- models load on first request)
    vision_manager = VisionModelManager(
        device=settings.gpu,
        models_to_load=settings.vision_models,
        cache_dir=settings.vision_cache_dir or None,
        stub_mode=settings.vision_stub_mode,
    )

    # Initialize inpaint pipeline manager (lazy -- model loads on first request)
    inpaint_manager = InpaintPipelineManager(
        device=settings.gpu,
        model_id=settings.inpaint_model,
        cache_dir=settings.inpaint_cache_dir,
        stub_mode=settings.inpaint_stub_mode,
    )

    # Initialize T2I manager (lazy -- routes alias -> Wan2GP model_type via WanGPSession)
    t2i_manager = T2IManager(
        device=settings.gpu,
        cache_dir=settings.t2i_cache_dir,
        stub_mode=settings.t2i_stub_mode,
        default_alias=settings.t2i_default_model,
    )

    # Initialize enhance manager (lazy -- models load on first request)
    enhance_manager = EnhanceManager(
        device=settings.gpu,
        cache_dir=settings.enhance_cache_dir,
        stub_mode=settings.enhance_stub_mode,
    )

    # Initialize segment manager (lazy -- SAM 2 loads on first request)
    segment_manager = SegmentManager(
        device=settings.gpu,
        cache_dir=settings.segment_cache_dir,
        stub_mode=settings.segment_stub_mode,
    )

    # Initialize depth manager (lazy -- DepthAnythingV2 loads on first request)
    depth_manager = DepthManager(
        device=settings.gpu,
        wan2gp_path=settings.wan2gp_path,
        variant=settings.depth_variant,
        stub_mode=settings.depth_stub_mode,
    )

    # Initialize LGM manager for Tier 3 Gaussian Splatting (lazy + stub by default)
    lgm_manager = LGMManager(
        device=settings.gpu,
        wan2gp_path=settings.wan2gp_path,
        stub_mode=settings.gs_stub_mode,
    )

    # Initialize pose manager (lazy -- DWPose loads on first request)
    pose_manager = PoseManager(
        device=settings.gpu,
        stub_mode=settings.pose_stub_mode,
    )

    # Initialize seethrough manager (lazy -- layer decomposition loads on first request)
    seethrough_manager = SeeThroughManager(
        device=settings.gpu,
        seethrough_path=settings.seethrough_path,
        stub_mode=settings.seethrough_stub_mode,
    )

    # Initialize qwen_layered manager (lazy -- 20B model loads on first qwen_layered request)
    qwen_layered_manager = QwenLayeredManager(
        device=settings.gpu,
        ckpt_dir=getattr(settings, "qwen_layered_ckpt_dir", "ckpts"),
        stub_mode=getattr(settings, "qwen_layered_stub_mode", True),
        base_model_type="qwen_image_layered_20B",
        dtype=getattr(settings, "qwen_layered_dtype", "bfloat16"),
    )

    # Create unified SmartQueue (replaces GPUTaskQueue)
    smart_queue = SmartQueue()
    smart_queue.start(
        managers={
            "enhance": enhance_manager,
            "segment": segment_manager,
            "vision": vision_manager,
            "inpaint": inpaint_manager,
            "t2i": t2i_manager,
            "depth": depth_manager,
            "gs": lgm_manager,
            "pose": pose_manager,
            "seethrough": seethrough_manager,
            "qwen_layered": qwen_layered_manager,
            "generation": None,  # Generation managed via WanGPSession
        }
    )

    # Create job manager (uses SmartQueue for scheduling)
    job_manager = JobManager(
        output_manager=output_manager,
        smart_queue=smart_queue,
        wan2gp_path=settings.wan2gp_path,
        encryption_enabled=settings.encryption_enabled,
        auth_enabled=settings.auth_enabled,
    )

    # Store in app state for route access
    app.state.wgp_module = wgp_module
    app.state.output_manager = output_manager
    app.state.job_manager = job_manager
    app.state.model_registry = model_registry
    app.state.vision_manager = vision_manager
    app.state.inpaint_manager = inpaint_manager
    app.state.t2i_manager = t2i_manager
    app.state.enhance_manager = enhance_manager
    app.state.segment_manager = segment_manager
    app.state.depth_manager = depth_manager
    app.state.lgm_manager = lgm_manager
    app.state.pose_manager = pose_manager
    app.state.seethrough_manager = seethrough_manager
    app.state.qwen_layered_manager = qwen_layered_manager
    app.state.smart_queue = smart_queue

    logger.info("=== NAL Wan2GP Service ready on port %d ===", settings.port)
    logger.info("Vision models configured: %s", settings.vision_models)
    logger.info(
        "Inpaint model configured: %s (stub=%s)", settings.inpaint_model, settings.inpaint_stub_mode
    )
    logger.info(
        "T2I module configured: default=%s (stub=%s)",
        settings.t2i_default_model,
        settings.t2i_stub_mode,
    )
    logger.info("Enhance module configured (stub=%s)", settings.enhance_stub_mode)
    logger.info("Segment module configured (stub=%s)", settings.segment_stub_mode)
    logger.info(
        "Depth module configured: %s (stub=%s)", settings.depth_variant, settings.depth_stub_mode
    )
    logger.info("GS module configured (stub=%s)", settings.gs_stub_mode)
    logger.info("Pose module configured (stub=%s)", settings.pose_stub_mode)
    logger.info("Seethrough module configured (stub=%s)", settings.seethrough_stub_mode)

    yield

    # Shutdown
    logger.info("=== NAL Wan2GP Service shutting down ===")
    await smart_queue.stop()
    await close_session()
    await close_redis()
    logger.info("=== NAL Wan2GP Service stopped ===")


app = FastAPI(
    title="NAL Wan2GP Service",
    description="Video generation via Wan2GP engine",
    version="0.2.0",
    lifespan=lifespan,
)

# CORS middleware -- allow_credentials must be False when allow_origins=["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# JWT authentication middleware (disabled by default)
app.add_middleware(
    AuthMiddleware,
    enabled=settings.auth_enabled,
    trust_proxy_user_header=settings.trust_proxy_user_header,
)

# Include routers
app.include_router(health.router)
app.include_router(
    models_status.router
)  # Must be before generate.router to avoid /api/models/{model_type} catching "status"
app.include_router(models_groups.router)
app.include_router(generate.router, prefix="/api")
app.include_router(vision.router, prefix="/api")
app.include_router(inpaint.router, prefix="/api/inpaint", tags=["inpaint"])
app.include_router(t2i_api.router, prefix="/api/t2i", tags=["t2i"])
app.include_router(enhance.router, prefix="/api", tags=["enhance"])
app.include_router(segment.router, prefix="/api/segment", tags=["segment"])
app.include_router(depth_api.router, prefix="/api/depth", tags=["depth"])
app.include_router(novel_view_api.router, prefix="/api/novel-view", tags=["novel-view"])
app.include_router(gs_api.router, prefix="/api/gs", tags=["gs"])
app.include_router(pose_api.router, prefix="/api/pose", tags=["pose"])
app.include_router(layers_api.router, prefix="/api/layers", tags=["layers"])
app.include_router(label_v1_api.router)
app.include_router(label_rich_vision_api.router)
app.include_router(label_part_seg_api.router)
app.include_router(label_scene_graph_api.router)
app.include_router(vram.router)

# Telemetry (structured logging, metrics, health checks)
try:
    from nal_sdk_base.telemetry import setup_telemetry

    setup_telemetry(app, "wan2gp", settings)
except ImportError:
    logging.getLogger(__name__).debug("nal-sdk-base not installed — telemetry disabled")
