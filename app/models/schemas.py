from __future__ import annotations

import enum
from datetime import datetime, timezone

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Request payload for video generation."""

    prompt: str
    negative_prompt: str = ""
    model_type: str = "ltx2_distilled_gguf_q4_k_m"
    # scene_id and output_filename are used to construct filesystem paths;
    # the patterns below prevent path-traversal via dotdot sequences.
    scene_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_\-]{1,64}$")
    image_start: str | None = None  # base64, URL, or file path
    image_end: str | None = None  # optional last frame (base64, URL, or file path)
    resolution: str = "832x480"
    video_length: int = 81
    fps: int = 16
    seed: int = -1
    num_inference_steps: int = 8
    guidance_scale: float = 1.0
    extra_params: dict | None = None
    output_filename: str | None = Field(None, pattern=r"^[A-Za-z0-9_\-\.]{1,128}$")


class JobStatus(str, enum.Enum):
    pending = "pending"
    loading_model = "loading_model"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class VideoOutput(BaseModel):
    """Describes a single generated video file."""

    filename: str
    url: str
    scene_url: str | None = None
    take_number: int | None = None


class JobResponse(BaseModel):
    """Status response for a generation job."""

    id: str
    status: JobStatus
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    progress_text: str = ""
    # Denoising step counters, when the pipeline reports them. The NAL NET
    # worker has always POSTed these on to the hub -- `worker_agent/agent.py`
    # reads `step` and `total_steps` off this response -- but nothing ever put
    # them here, so every video job showed a bar that sat at 0% and then jumped
    # to 100%. On a 26-minute render that is indistinguishable from a hang, and
    # it is the reason people kill jobs that were working.
    step: int | None = None
    total_steps: int | None = None
    output_type: str = "video"
    videos: list[VideoOutput] = Field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    model_type: str = "ltx2_distilled_gguf_q4_k_m"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# Model registry schemas
# ---------------------------------------------------------------------------


class ModelConstraints(BaseModel):
    """Hardware and generation constraints for a model configuration."""

    default_resolution: str | None = None
    available_resolutions: list[str] | None = None
    default_video_length: int | None = None
    min_video_length: int | None = None
    max_video_length: int | None = None
    frame_step: int = 4
    default_num_inference_steps: int | None = None
    default_guidance_scale: float | None = None
    default_flow_shift: float | None = None
    supports_image_input: bool = False
    image_only: bool = False


class ModelInfo(BaseModel):
    """Full model metadata from a Wan2GP defaults JSON config."""

    model_type: str
    name: str
    description: str = ""
    family: str = ""
    category: str = "video"
    architecture: str = ""
    group: str | None = None
    constraints: ModelConstraints = Field(default_factory=ModelConstraints)
    visible: bool = True
    config_filename: str = ""


class ModelsResponse(BaseModel):
    """Response for the models listing endpoint."""

    models: list[ModelInfo]
    families: list[str]
    total: int


# ---------------------------------------------------------------------------
# Vision analysis schemas
# ---------------------------------------------------------------------------


class VisionRequest(BaseModel):
    """Request payload for vision analysis."""

    model_id: str = Field(default="molmo2-4b", description="Vision model ID")
    video_path: str = Field(..., description="Path to video file on disk")
    query: str = Field(..., description="Analysis query/prompt")
    params: dict | None = Field(default=None, description="Model-specific params")


class ImageClassifyRequest(BaseModel):
    """Request payload for single-image classification with taxonomy constraints."""

    image: str = Field(..., description="Base64-encoded PNG/JPEG (raw, no data: URI)")
    model_id: str = Field(default="florence2", description="Vision model ID")
    taxonomy_tags: list[str] = Field(
        default_factory=list,
        description="Constrained tag vocabulary (e.g. ['Tree', 'Chair', 'Barrel']). "
        "Empty = open classification.",
    )
    taxonomy_materials: list[str] = Field(
        default_factory=list,
        description="Material tags (e.g. ['Wood', 'Stone', 'Metal']). Empty = skip.",
    )
    taxonomy_functions: list[str] = Field(
        default_factory=list,
        description="Function tags (e.g. ['Destructible', 'Container']). Empty = skip.",
    )
    query: str = Field(
        default="",
        description="Additional context/query (appended to classification prompt)",
    )
    max_tokens: int = Field(default=1024, ge=64, le=4096)


class ImageClassifyResult(BaseModel):
    """Classification result from a single model."""

    model_id: str
    matched_categories: list[str] = Field(default_factory=list)
    matched_materials: list[str] = Field(default_factory=list)
    matched_functions: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    caption: str = ""
    raw_output: str = ""
    detections: list[dict] = Field(default_factory=list)
    processing_time: float = 0.0


class ImageClassifyResponse(BaseModel):
    """Response for image classification."""

    results: list[ImageClassifyResult] = Field(default_factory=list)
    total_processing_time: float = 0.0


class BenchmarkRequest(BaseModel):
    """Request to run all models on the same image for comparison."""

    image: str = Field(..., description="Base64-encoded PNG/JPEG")
    taxonomy_tags: list[str] = Field(default_factory=list)
    taxonomy_materials: list[str] = Field(default_factory=list)
    taxonomy_functions: list[str] = Field(default_factory=list)
    query: str = Field(default="")
    model_ids: list[str] = Field(
        default_factory=list,
        description="Models to test. Empty = all loaded models.",
    )


class BenchmarkResponse(BaseModel):
    """Comparative benchmark results across models."""

    results: list[ImageClassifyResult] = Field(default_factory=list)
    total_processing_time: float = 0.0
    image_width: int = 0
    image_height: int = 0


class VisionBatchTask(BaseModel):
    """Single task in a vision batch request."""

    model_id: str = Field(default="molmo2-4b")
    video_path: str
    query: str
    params: dict | None = None


class VisionBatchRequest(BaseModel):
    """Batch vision analysis request."""

    tasks: list[VisionBatchTask] = Field(..., min_length=1)


class VisionResponse(BaseModel):
    """Vision analysis result."""

    model_id: str
    result: dict = Field(default_factory=dict)
    processing_time: float = 0.0


# ---------------------------------------------------------------------------
# Segmentation schemas
# ---------------------------------------------------------------------------


class SegmentPrompt(BaseModel):
    """A single segmentation prompt (point or bounding box)."""

    type: str  # "point" or "box"
    coords: list[float]  # [x, y] for point, [x1, y1, x2, y2] for box
    label: int = 1  # 1=foreground, 0=background (for points)


class SegmentImageRequest(BaseModel):
    """Request payload for single-image segmentation."""

    image: str  # base64-encoded PNG/JPEG
    prompts: list[SegmentPrompt]


class SegmentVideoRequest(BaseModel):
    """Request payload for video object tracking/segmentation."""

    video_path: str
    prompts: list[SegmentPrompt]
    # output_dir is intentionally not exposed over HTTP to prevent callers
    # from writing mask frames to arbitrary filesystem paths. The segment
    # manager generates an internal output directory automatically.


class SegmentResponse(BaseModel):
    """Segmentation result (image or video)."""

    masks: list[str] = Field(default_factory=list)  # base64 PNGs
    scores: list[float] = Field(default_factory=list)
    mask_dir: str = ""
    num_frames: int = 0
    processing_time: float = 0.0


# ---------------------------------------------------------------------------
# Enhancement schemas
# ---------------------------------------------------------------------------


class InterpolateRequest(BaseModel):
    """Request payload for RIFE frame interpolation."""

    video_path: str
    target_fps: int = Field(default=30, ge=1, le=120)
    output_filename: str | None = None


class UpscaleRequest(BaseModel):
    """Request payload for Real-ESRGAN video upscaling."""

    video_path: str
    scale_factor: int = Field(default=2, ge=1, le=4)
    output_filename: str | None = None


class EnhanceResponse(BaseModel):
    """Response for enhancement operations."""

    status: str
    output_path: str = ""
    output_url: str = ""
    processing_time: float = 0.0
    details: dict = Field(default_factory=dict)


class ImageUpscaleRequest(BaseModel):
    """Request payload for Real-ESRGAN single-image upscaling.

    Same base64-in/base64-out shape as inpaint/segment's single-image
    endpoints (no server-side file path, unlike UpscaleRequest above which
    is video-only) so callers that already have image bytes (not a path on
    the wan2gp host) can use it directly.
    """

    image: str  # base64-encoded PNG/JPEG (raw, no data: URI prefix)
    scale_factor: int = Field(default=2, ge=1, le=4)


class ImageUpscaleResponse(BaseModel):
    """Response with the upscaled image and both resolutions.

    original_width/height + width/height (post-upscale) are returned
    explicitly so a caller can compute output megapixels for billing without
    re-decoding the returned image.
    """

    image: str  # base64-encoded PNG
    original_width: int
    original_height: int
    width: int
    height: int
    scale_factor: int
    processing_time: float
    model: str = "realesrgan"


# ---------------------------------------------------------------------------
# Pose estimation schemas
# ---------------------------------------------------------------------------


class PoseKeypoint(BaseModel):
    """A single COCO-17 body keypoint."""

    name: str = Field(..., description="Keypoint name (e.g. 'nose', 'left_shoulder')")
    x: float = Field(..., description="X coordinate in pixels")
    y: float = Field(..., description="Y coordinate in pixels")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Detection confidence")


class PoseExtractRequest(BaseModel):
    """Request payload for pose extraction."""

    image: str = Field(..., description="Base64-encoded PNG/JPEG (raw, no data: URI prefix)")


class PoseExtractResponse(BaseModel):
    """Response with extracted pose keypoints."""

    keypoints: list[dict] = Field(default_factory=list, description="COCO-17 keypoints")
    width: int = Field(..., description="Input image width")
    height: int = Field(..., description="Input image height")
    processing_time: float = Field(0.0, description="Processing time in seconds")
    model: str = Field("dwpose", description="Model used for extraction")


class PoseGenerateRequest(BaseModel):
    """Request payload for pose-guided image generation."""

    image: str = Field(..., description="Base64-encoded PNG/JPEG (raw, no data: URI prefix)")
    pose_keypoints: list[dict] = Field(
        ...,
        description="List of keypoint dicts with name, x, y, confidence",
    )
    mask: str | None = Field(
        None,
        description="Base64-encoded mask (white = region to inpaint). None = full image.",
    )
    prompt: str = Field("", description="Text prompt for generation")
    strength: float = Field(
        0.75, ge=0.0, le=1.0, description="How strongly pose guides generation"
    )
    ip_adapter_ref: str | None = Field(
        None,
        description="Base64-encoded reference image for IP-Adapter (optional, reserved)",
    )


class PoseGenerateResponse(BaseModel):
    """Response with pose-guided generated image."""

    image: str = Field(..., description="Base64-encoded PNG result")
    seed: int = Field(..., description="Random seed used")
    duration_ms: float = Field(0.0, description="Processing time in milliseconds")


# ---------------------------------------------------------------------------
# Layer decomposition schemas
# ---------------------------------------------------------------------------


class LayerInfo(BaseModel):
    """A single decomposed layer."""

    id: str = Field(..., description="Unique layer identifier")
    label: str = Field("", description="Semantic label for the layer")
    mask_base64: str = Field("", description="Base64-encoded grayscale mask PNG")
    rgba_base64: str = Field("", description="Base64-encoded RGBA layer PNG")
    bbox: list[float] = Field(
        default_factory=list,
        description="Normalized bounding box [x1, y1, x2, y2] in 0-1 range",
    )
    z_order: int = Field(0, description="Depth ordering (0 = farthest back)")


class LayerDecomposeRequest(BaseModel):
    """Request payload for layer decomposition."""

    image: str = Field(..., description="Base64-encoded PNG/JPEG (raw, no data: URI prefix)")
    strategy: str = Field(
        "auto",
        description="Decomposition strategy: 'auto', 'seethrough', 'sam2', 'qwen_layered'",
    )
    # Optional fields used by qwen_layered strategy. Other strategies ignore them.
    num_layers: int = Field(6, ge=1, le=12, description="Number of layers (qwen_layered)")
    guidance_scale: float = Field(4.0, ge=0.0, le=20.0, description="CFG guidance (qwen_layered)")
    num_inference_steps: int = Field(50, ge=1, le=200, description="Diffusion steps (qwen_layered)")
    seed: int | None = Field(None, description="Random seed; None = random (qwen_layered)")
    prompt: str = Field("", description="Optional generation prompt (qwen_layered)")


class LayerDecomposeResponse(BaseModel):
    """Response with decomposed layers."""

    layers: list[dict] = Field(default_factory=list, description="List of layer dicts")
    processing_time: float = Field(0.0, description="Processing time in seconds")
    strategy_used: str = Field("", description="Strategy that was actually used")
    model_id: str = Field("", description="Identifier of the model that produced the layers")
