"""Enhance module — RIFE frame interpolation + Real-ESRGAN upscaling.

Uses the same GPU and engine_lock as Wan2GP generation.
Models are loaded lazily on first request, unloaded before generation.
"""
