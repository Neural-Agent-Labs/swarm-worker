"""Gaussian Splatting (GS) module — Tier 3 of Photo3D pipeline.

Backend for the GS novel-view/flythrough feature used by @nal/shared/photo3d
GSplatViewer component. Unlike Tier 2 (Qwen per-frame), GS trains a reusable
3D scene once, then renders unlimited novel views in real-time on the client.

Supported modes:
  single-image: LGM (Large Gaussian Model) hallucinates multi-view → GS (~5-30s)
  multi-image:  InstantSplat from 3-10 photos (~30s, stub)
  video:        4DGS from video frames (~5min, stub)

Output: .ply / .splat file served via OutputManager.
"""
