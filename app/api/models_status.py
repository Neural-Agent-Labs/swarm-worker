"""API endpoint reporting which model weights are downloaded."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


class ModelStatus(BaseModel):
    downloaded: bool


class ModelsStatusResponse(BaseModel):
    models: dict[str, ModelStatus]


def check_model_downloaded(urls: list[str], ckpts_dir: Path) -> bool:
    """True when EVERY checkpoint named in the model config is on disk.

    This used to look at `urls[0]` alone, so a config listing a bf16 and an
    int8 build reported "downloaded" as soon as either one arrived.

    Read the name literally: it answers "are the files this config names
    present", NOT "can this model run". A config is not a complete manifest.
    Measured on a fresh install, generating with `ltx2_25_22B_distilled_nvfp4`
    additionally fetched its video VAE, audio VAE, vocoder, both upscalers and
    a 2.31 GB text-embedding projection, none of which appear in its `URLs`.
    Do not use this answer to decide a worker is ready to take a job.
    """
    if not urls:
        return False
    names = [u.split("|", 1)[0].rsplit("/", 1)[-1] for u in urls]
    if not all(names):
        return False
    return all((ckpts_dir / name).is_file() for name in names)


@router.get("/api/models/status", response_model=ModelsStatusResponse)
async def get_models_status(request: Request) -> ModelsStatusResponse:
    """Return download status for every registered model."""
    registry = request.app.state.model_registry
    wan2gp_path = Path(settings.wan2gp_path).resolve()
    ckpts_dir = wan2gp_path / "ckpts"
    defaults_dir = wan2gp_path / "defaults"

    status: dict[str, ModelStatus] = {}

    for model_info in registry.get_all_models():
        model_type = model_info.model_type
        config_filename = model_info.config_filename

        urls: list[str] = []
        if config_filename:
            config_path = defaults_dir / config_filename
            try:
                raw = json.loads(config_path.read_text(encoding="utf-8"))
                model_section = raw.get("model", {})
                raw_urls = model_section.get("URLs", [])
                if isinstance(raw_urls, str):
                    urls = [raw_urls]
                elif isinstance(raw_urls, list):
                    urls = [u for u in raw_urls if isinstance(u, str)]
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Could not read config for %s: %s", model_type, exc)

        downloaded = check_model_downloaded(urls, ckpts_dir)
        status[model_type] = ModelStatus(downloaded=downloaded)

    return ModelsStatusResponse(models=status)
