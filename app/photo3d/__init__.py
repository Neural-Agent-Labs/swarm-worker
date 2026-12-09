"""Photo3D module — depth estimation + novel view synthesis for single images.

Backend for the @nal/shared/photo3d shared frontend component used by
MovieStudio and Comic Editor.

Endpoints:
  POST /api/depth/estimate  -- DepthAnythingV2 depth map for a single image
  POST /api/novel-view      -- Qwen-Image-Edit + Multiple-Angles LoRA novel view
"""
