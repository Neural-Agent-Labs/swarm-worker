"""LGM (Large Gaussian Model) manager — single-image to 3D Gaussians.

Pipeline:
  1. rembg strips background from input image
  2. kiui.op.recenter re-crops the subject with padding
  3. MVDreamPipeline (ashawkey/imagedream-ipmv-diffusers) generates 4 views
  4. LGM.forward_gaussians runs the UNet to produce [N, 14] gaussians
  5. Custom save_ply writes INRIA-compatible .ply (matches 3DGS format,
     readable by Spark, SuperSplat, gsplat viewers)

Paper: https://arxiv.org/abs/2402.05054
Weights: https://huggingface.co/ashawkey/LGM (model_fp16.safetensors ~1.9GB)
Repo: https://github.com/3DTopia/LGM

NOTE: LGM's core.gs imports diff_gaussian_rasterization at module level to
power its render method. We don't render server-side (Spark does the rendering
in the browser), so we inject a stub module to satisfy the import without
requiring the CUDA rasterizer.

First call to generate_splat() downloads imagedream-ipmv-diffusers (~5GB) from
HuggingFace via diffusers auto-download.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Stub diff_gaussian_rasterization — we never render server-side
# ---------------------------------------------------------------------------

def _install_dgr_stub() -> None:
    """Inject a stub diff_gaussian_rasterization module into sys.modules.

    LGM's core.gs imports this at module level, but we only call
    forward_gaussians() and save_ply(), never render(). The stub ensures
    imports succeed without requiring the real CUDA rasterizer.
    """
    if "diff_gaussian_rasterization" in sys.modules:
        return

    class _StubSettings:  # noqa: D401
        def __init__(self, *args, **kwargs):
            pass

    class _StubRasterizer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "diff_gaussian_rasterization is stubbed — server-side rendering "
                "is not supported. Use Spark on the frontend instead."
            )

    stub = types.ModuleType("diff_gaussian_rasterization")
    stub.GaussianRasterizationSettings = _StubSettings
    stub.GaussianRasterizer = _StubRasterizer
    sys.modules["diff_gaussian_rasterization"] = stub
    logger.debug("Installed diff_gaussian_rasterization stub")


def _install_xformers_stub() -> None:
    """Inject an xformers stub that redirects memory_efficient_attention to torch SDPA.

    MVDream's mv_unet.py imports xformers.ops.memory_efficient_attention at
    module level. Real xformers is hard to install on PyTorch 2.10+cu130
    (Blackwell GPUs). Since torch 2.x ships efficient SDPA kernels, we can
    forward the call with identical semantics.
    """
    if "xformers" in sys.modules:
        return

    import torch.nn.functional as F

    def memory_efficient_attention(q, k, v, attn_bias=None, op=None, scale=None, p=0.0):
        # xformers signature: (B*H, L, D) tensors; returns (B*H, L, D)
        # torch SDPA accepts arbitrary leading dims — direct forward works.
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=p, scale=scale
        )

    import importlib.machinery

    ops_mod = types.ModuleType("xformers.ops")
    ops_mod.memory_efficient_attention = memory_efficient_attention
    # Provide the op attribute used by MVDream (self.attention_op); None → default
    ops_mod.MemoryEfficientAttentionFlashAttentionOp = None
    ops_mod.MemoryEfficientAttentionCutlassOp = None
    ops_mod.__spec__ = importlib.machinery.ModuleSpec("xformers.ops", loader=None)

    root = types.ModuleType("xformers")
    root.ops = ops_mod
    root.__version__ = "0.0.0-stub"
    root.__spec__ = importlib.machinery.ModuleSpec("xformers", loader=None)
    root.__path__ = []  # mark as a package

    sys.modules["xformers"] = root
    sys.modules["xformers.ops"] = ops_mod
    logger.debug("Installed xformers stub (torch SDPA forwarder)")


def _ensure_lgm_on_path(wan2gp_path: Path) -> None:
    """Add Wan2GP/thirdparty/LGM to sys.path so 'from core.models import LGM' works."""
    lgm_dir = wan2gp_path / "thirdparty" / "LGM"
    if not lgm_dir.exists():
        raise FileNotFoundError(
            f"LGM repo not found at {lgm_dir}. "
            f"Clone with: git clone https://github.com/3DTopia/LGM {lgm_dir}"
        )
    if str(lgm_dir) not in sys.path:
        sys.path.insert(0, str(lgm_dir))
    # Disable xformers (LGM falls back to torch SDPA)
    os.environ.setdefault("XFORMERS_DISABLED", "1")


# ---------------------------------------------------------------------------
# LGMManager
# ---------------------------------------------------------------------------

class LGMManager:
    """Lifecycle manager for LGM single-image-to-3DGS inference."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        device: str,
        wan2gp_path: str,
        stub_mode: bool = False,
        mv_model_id: str = "ashawkey/imagedream-ipmv-diffusers",
    ) -> None:
        self._device = device
        self._wan2gp_path = Path(wan2gp_path).resolve()
        self._stub_mode = stub_mode
        self._mv_model_id = mv_model_id
        self._model = None  # LGM
        self._mv_pipe = None  # MVDreamPipeline
        self._bg_remover = None  # rembg session
        self._rays_embeddings = None  # precomputed ray features
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_id(self) -> str:
        return "lgm_big"

    def _checkpoint_path(self) -> Path:
        return self._wan2gp_path / "ckpts" / "lgm" / "model_fp16.safetensors"

    async def ensure_loaded(self) -> None:
        """Load LGM + MVDream + rembg (idempotent, blocking)."""
        if self._loaded:
            return
        if self._stub_mode:
            self._loaded = True
            logger.info("LGM loaded in STUB mode (returns demo .splat)")
            return

        ckpt = self._checkpoint_path()
        if not ckpt.exists():
            raise FileNotFoundError(
                f"LGM weights not found at {ckpt}. "
                f"Download from https://huggingface.co/ashawkey/LGM"
            )

        _install_dgr_stub()
        _install_xformers_stub()
        _ensure_lgm_on_path(self._wan2gp_path)

        import rembg
        import torch
        from core.models import LGM  # type: ignore[import-untyped]
        from core.options import Options  # type: ignore[import-untyped]
        from mvdream.pipeline_mvdream import MVDreamPipeline  # type: ignore[import-untyped]
        from safetensors.torch import load_file

        # 'big' config — matches the released fp16 checkpoint
        opt = Options(
            input_size=256,
            up_channels=(1024, 1024, 512, 256, 128),
            up_attention=(True, True, True, False, False),
            splat_size=128,
            output_size=512,
            batch_size=8,
            num_views=8,
            gradient_accumulation_steps=1,
            mixed_precision="bf16",
        )

        logger.info("Loading LGM weights from %s", ckpt)
        model = LGM(opt)
        state_dict = load_file(str(ckpt), device="cpu")
        model.load_state_dict(state_dict, strict=False)
        model = model.half().to(self._device).eval()

        self._rays_embeddings = model.prepare_default_rays(self._device)
        self._model = model

        logger.info("Loading MVDream pipeline %s (first run may download ~5GB)", self._mv_model_id)
        self._mv_pipe = MVDreamPipeline.from_pretrained(
            self._mv_model_id,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to(self._device)

        self._bg_remover = rembg.new_session()

        self._loaded = True
        logger.info("LGM fully loaded on %s", self._device)

    async def unload(self) -> None:
        """Release GPU memory."""
        for attr in ("_model", "_mv_pipe"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.cpu()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._bg_remover = None
        self._rays_embeddings = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        self._loaded = False
        logger.info("LGM unloaded")

    # -------------------------------------------------------------------
    # Inference
    # -------------------------------------------------------------------

    def generate_splat(
        self,
        image: Image.Image,
        output_path: Path,
        *,
        guidance_scale: float = 5.0,
        num_inference_steps: int = 30,
        elevation: float = 0.0,
    ) -> dict:
        """Run LGM on a single image and write a .ply file.

        Args:
            image: Source RGB PIL image.
            output_path: Where to write the .ply.
            guidance_scale: CFG for MVDream 4-view generation.
            num_inference_steps: Diffusion steps for multi-view generator.
            elevation: Camera elevation for the 4 generated views.

        Returns:
            Dict with keys: splat_path, num_gaussians, processing_time, model.
        """
        t0 = time.monotonic()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if self._stub_mode:
            _write_stub_ply(output_path)
            return {
                "splat_path": str(output_path),
                "num_gaussians": 1,
                "processing_time": time.monotonic() - t0,
                "model": self.model_id,
                "stub": True,
            }

        if not self._loaded or self._model is None:
            raise RuntimeError("LGMManager.generate_splat called before ensure_loaded()")

        import rembg
        import torch
        import torch.nn.functional as F
        import torchvision.transforms.functional as TF
        from kiui.op import recenter  # type: ignore[import-untyped]

        # Step 1: background removal
        input_uint8 = np.array(image.convert("RGB"))  # [H, W, 3] uint8
        carved = rembg.remove(input_uint8, session=self._bg_remover)  # [H, W, 4]
        mask = carved[..., -1] > 0
        centered = recenter(carved, mask, border_ratio=0.2)

        # Step 2: composite onto white bg
        arr = centered.astype(np.float32) / 255.0
        if arr.shape[-1] == 4:
            arr = arr[..., :3] * arr[..., 3:4] + (1 - arr[..., 3:4])

        # Step 3: 4 multi-view generation
        mv_images = self._mv_pipe(
            "",
            arr,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            elevation=elevation,
        )
        # pipe returns 4 views; LGM expects [front, back, left, right] order mapping
        mv_images = np.stack(
            [mv_images[1], mv_images[2], mv_images[3], mv_images[0]], axis=0
        )  # [4, 256, 256, 3]

        # Step 4: prepare tensor batch + rays, feed to LGM
        mv_tensor = torch.from_numpy(mv_images).permute(0, 3, 1, 2).float().to(self._device)
        mv_tensor = F.interpolate(
            mv_tensor, size=(256, 256), mode="bilinear", align_corners=False
        )
        mv_tensor = TF.normalize(mv_tensor, self.IMAGENET_MEAN, self.IMAGENET_STD)
        mv_tensor = torch.cat([mv_tensor, self._rays_embeddings], dim=1).unsqueeze(0)

        # Model is fp16 throughout — no autocast needed (and autocast caused
        # cuDNN issues on PyTorch 2.10+cu130 / Blackwell GPUs during testing)
        mv_tensor = mv_tensor.half()
        with torch.no_grad():
            gaussians = self._model.forward_gaussians(mv_tensor)

        # Step 5: write .ply
        num_gauss = _save_gaussians_ply(gaussians, output_path)

        return {
            "splat_path": str(output_path),
            "num_gaussians": num_gauss,
            "processing_time": time.monotonic() - t0,
            "model": self.model_id,
            "stub": False,
        }


# ---------------------------------------------------------------------------
# PLY writers
# ---------------------------------------------------------------------------

def _save_gaussians_ply(gaussians, output_path: Path, opacity_threshold: float = 0.005) -> int:
    """Write LGM gaussians tensor to an INRIA-compatible .ply file.

    Gaussians layout: [1, N, 14] = xyz(3) + opacity(1) + scale(3) + rot(4) + rgb(3).
    Output PLY matches the 3DGS format that Spark/SuperSplat/gsplat consume.

    Returns the number of gaussians after opacity pruning.
    """
    import torch
    from plyfile import PlyData, PlyElement

    assert gaussians.shape[0] == 1, "only batch size 1 supported"

    means3D = gaussians[0, :, 0:3].contiguous().float()
    opacity = gaussians[0, :, 3:4].contiguous().float()
    scales = gaussians[0, :, 4:7].contiguous().float()
    rotations = gaussians[0, :, 7:11].contiguous().float()
    shs = gaussians[0, :, 11:].unsqueeze(1).contiguous().float()  # [N, 1, 3] SH DC only

    # Prune low-opacity gaussians
    keep = opacity.squeeze(-1) >= opacity_threshold
    means3D = means3D[keep]
    opacity = opacity[keep]
    scales = scales[keep]
    rotations = rotations[keep]
    shs = shs[keep]

    # Invert activations for INRIA compatibility (expects pre-sigmoid/pre-exp values)
    opacity = _inverse_sigmoid(opacity)
    scales = torch.log(scales + 1e-8)
    shs = (shs - 0.5) / 0.28209479177387814  # de-normalize SH DC

    xyzs = means3D.detach().cpu().numpy()
    f_dc = shs.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    opacities = opacity.detach().cpu().numpy()
    scales_np = scales.detach().cpu().numpy()
    rots_np = rotations.detach().cpu().numpy()

    field_names = ["x", "y", "z"]
    field_names += [f"f_dc_{i}" for i in range(f_dc.shape[1])]
    field_names += ["opacity"]
    field_names += [f"scale_{i}" for i in range(scales_np.shape[1])]
    field_names += [f"rot_{i}" for i in range(rots_np.shape[1])]

    dtype_full = [(name, "f4") for name in field_names]
    elements = np.empty(xyzs.shape[0], dtype=dtype_full)
    attributes = np.concatenate((xyzs, f_dc, opacities, scales_np, rots_np), axis=1)
    elements[:] = list(map(tuple, attributes))

    el = PlyElement.describe(elements, "vertex")
    PlyData([el]).write(str(output_path))
    return int(xyzs.shape[0])


def _inverse_sigmoid(x):
    import torch
    return torch.log(x / (1.0 - x) + 1e-8)


def _write_stub_ply(path: Path) -> None:
    """Write a minimal 1-gaussian PLY (binary) for frontend smoke-testing.

    Format matches INRIA 3DGS: x,y,z + nx,ny,nz + f_dc_0..2 (SH DC) +
    opacity + scale_0..2 + rot_0..3.
    """
    import struct

    fields = [
        ("x", "f"), ("y", "f"), ("z", "f"),
        ("nx", "f"), ("ny", "f"), ("nz", "f"),
        ("f_dc_0", "f"), ("f_dc_1", "f"), ("f_dc_2", "f"),
        ("opacity", "f"),
        ("scale_0", "f"), ("scale_1", "f"), ("scale_2", "f"),
        ("rot_0", "f"), ("rot_1", "f"), ("rot_2", "f"), ("rot_3", "f"),
    ]
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        "element vertex 1",
    ]
    header_lines.extend(f"property float {name}" for name, _ in fields)
    header_lines.append("end_header\n")
    header = "\n".join(header_lines).encode("ascii")

    values = [
        0.0, 0.0, 0.0,
        0.0, 0.0, 1.0,
        0.5, 0.5, 0.5,
        -2.0,
        -4.0, -4.0, -4.0,
        1.0, 0.0, 0.0, 0.0,
    ]
    fmt = "<" + "".join(f for _, f in fields)
    payload = struct.pack(fmt, *values)

    with open(path, "wb") as f:
        f.write(header)
        f.write(payload)
