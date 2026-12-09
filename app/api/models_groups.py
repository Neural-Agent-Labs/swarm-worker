"""API endpoint serving model_groups.yaml manifest."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel

from app.config import settings
from app.services.groups_loader import load_groups

logger = logging.getLogger(__name__)

router = APIRouter()


class ModelGroupsResponse(BaseModel):
    groups: list[dict]


_cached_groups: list[dict] | None = None


def _get_groups() -> list[dict]:
    global _cached_groups
    if _cached_groups is None:
        yaml_path = Path(settings.wan2gp_path).resolve() / "defaults" / "model_groups.yaml"
        _cached_groups = load_groups(yaml_path)
        logger.info("Loaded %d model groups from %s", len(_cached_groups), yaml_path)
    return _cached_groups


@router.get("/api/models/groups", response_model=ModelGroupsResponse)
async def get_models_groups() -> ModelGroupsResponse:
    """Return the model groups manifest."""
    return ModelGroupsResponse(groups=_get_groups())
