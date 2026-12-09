from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Wan2GP service configuration.

    All settings can be overridden via environment variables
    with the NAL_WAN2GP_ prefix.
    """

    wan2gp_path: str = "../../thirdparty/Wan2GP"
    # cuda:0, not cuda:1. The old default was the second card in the machine
    # this service grew up on, so every single-GPU box -- i.e. every worker
    # anyone installs -- pointed the engine at a device that does not exist.
    # Multi-GPU hosts pick their card with NAL_WAN2GP_GPU (see .env.example);
    # cuda:0 is the only device that is there whenever CUDA is.
    gpu: str = "cuda:0"
    profile: int = 4  # mmgp memory profile: 4 = LowRAM_LowVRAM
    attention: str = "sdpa"
    output_dir: str = "output"
    host: str = "0.0.0.0"
    port: int = 8150

    # Vision module settings
    vision_models: str = "molmo2-4b,videomind-2b,florence2"  # comma-separated model IDs to load
    vision_cache_dir: str = ".hf_cache"  # HuggingFace cache dir relative to service root
    vision_stub_mode: bool = False  # Skip real model downloads for testing

    # Inpainting module settings
    inpaint_model: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    inpaint_cache_dir: str = ".hf_cache"  # HuggingFace cache dir (shared with vision)
    inpaint_stub_mode: bool = False  # Skip real model downloads for testing

    # T2I module settings (z-image, qwen-image-edit, flux-schnell, hidream)
    t2i_cache_dir: str | None = None  # Pass-through to manager (defaults to Wan2GP cache layout)
    t2i_stub_mode: bool = False  # Return a solid PNG without GPU work
    t2i_default_model: str = "z-image-turbo"

    # Enhancement module settings (RIFE + Real-ESRGAN)
    enhance_cache_dir: str = ".hf_cache"  # Cache dir for enhancement models
    enhance_stub_mode: bool = False  # Skip real model downloads for testing

    # Segmentation module settings (SAM 2)
    segment_cache_dir: str = ".hf_cache"  # HuggingFace cache dir (shared with vision)
    segment_stub_mode: bool = False  # Skip real model downloads for testing

    # Depth estimation module settings (DepthAnythingV2)
    depth_variant: str = "vitl"  # vits (fast) / vitb / vitl (balanced, default) / vitg (quality)
    depth_stub_mode: bool = False  # Skip real model load for testing (returns radial gradient)

    # Novel view synthesis (Photo3D Tier 2) settings
    novel_view_model_type: str = "qwen_image_edit_plus_20B_nunchaku_r128_int4"
    # LoRA file expected at Wan2GP/loras/qwen/{filename}. Download from
    # https://huggingface.co/dx8152/Qwen-Edit-2509-Multiple-angles

    # Pose estimation module settings (DWPose)
    pose_stub_mode: bool = True  # Skip real model load for testing (returns realistic mock keypoints)

    # Layer decomposition module settings (SeeThroughManager)
    seethrough_stub_mode: bool = True  # Skip real model load for testing (returns mock layers)
    seethrough_path: str = "../../thirdparty/see-through"  # Path to see-through repo

    # Gaussian Splatting (Photo3D Tier 3) settings.
    #
    # VERIFIED WORKING with: LGM weights at Wan2GP/ckpts/lgm/model_fp16.safetensors,
    # LGM repo at Wan2GP/thirdparty/LGM, MVDream auto-downloaded (~4GB HF cache),
    # kiui + roma + plyfile + tyro installed. diff_gaussian_rasterization and
    # xformers are stubbed (torch SDPA fallback) — no CUDA compile required.
    #
    # MULTI-GPU NOTE: MVDreamPipeline does not cleanly respect .to(device) on
    # multi-GPU systems. Launch the service with CUDA_VISIBLE_DEVICES=<idx> to
    # pin it to a single GPU (e.g. `CUDA_VISIBLE_DEVICES=1 uvicorn ...`).
    # Set NAL_WAN2GP_GPU=cuda:0 to match (mapped via the visible devices).
    #
    # Stub mode returns a minimal 1-gaussian .ply for frontend smoke-testing
    # without running the full LGM + MVDream pipeline.
    gs_stub_mode: bool = True

    # Encryption
    encryption_enabled: bool = False

    # Authentication
    # Defaults to True so production deployments are secure out of the box.
    # Set NAL_WAN2GP_AUTH_ENABLED=false only in local development / tests.
    auth_enabled: bool = True

    # Whether `X-User-ID` is believed when it arrives from off-box.
    #
    # The header is how Kong tells this service who the caller is, and the
    # middleware trusts it with no further check -- there is nothing in it to
    # verify. That is correct behind Kong and nowhere else: this service binds
    # 0.0.0.0, so wherever the port is reachable, so is anyone's identity. A
    # single `curl -H "X-User-ID: 1"` submits GPU jobs, lists jobs and cancels
    # other people's, with no credential at all.
    #
    # True keeps the deployment that has always worked (behind Kong, which
    # strips and re-injects the header) working unchanged. False is for
    # everything that is NOT behind a gateway -- above all the worker anyone
    # installs, which runs this engine on a laptop that shares a network with
    # strangers. With it off, an off-box caller must present a JWT signed with
    # `jwt_sign_key`, which is what `runtimes/common.py::engine_auth_headers`
    # already sends; a caller on the machine itself is still taken at its word,
    # since it could read the key off disk regardless.
    trust_proxy_user_header: bool = True
    jwt_sign_key: str = "dev-jws-sign-key-minimum-32-bytes-long"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    model_config = {
        "env_prefix": "NAL_WAN2GP_",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
