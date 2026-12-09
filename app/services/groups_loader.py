"""Load and query model groups from YAML manifest."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_groups(yaml_path: Path) -> list[dict[str, Any]]:
    """Load model groups from YAML manifest. Returns empty list on failure."""
    if not yaml_path.exists():
        logger.warning("Model groups manifest not found: %s", yaml_path)
        return []
    try:
        with yaml_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("groups", [])
    except Exception:
        logger.exception("Failed to load model groups from %s", yaml_path)
        return []


def resolve_config(group: dict[str, Any], selection: dict[str, str]) -> str | None:
    """Resolve a dimension selection to a config name.

    Args:
        group: The group dict from loaded YAML.
        selection: Map of dimension_id -> option value (either option.id or option.config).

    Returns:
        The config name (JSON stem) or None if no match.
    """
    combinations = group.get("combinations")
    if combinations:
        for combo in combinations:
            when = combo.get("when", {})
            if all(selection.get(k) == v for k, v in when.items()):
                return combo.get("config")
        return None

    dimensions = group.get("dimensions", [])
    if len(dimensions) != 1:
        return None
    dim = dimensions[0]
    dim_id = dim["id"]
    selected = selection.get(dim_id)
    if selected is None:
        return None
    for option in dim.get("options", []):
        if option.get("config") == selected:
            return selected
    return None


def get_all_configs_in_group(group: dict[str, Any]) -> set[str]:
    """Return all config names referenced anywhere in a group."""
    configs: set[str] = set()
    for dim in group.get("dimensions", []):
        for option in dim.get("options", []):
            cfg = option.get("config")
            if cfg:
                configs.add(cfg)
    for combo in group.get("combinations", []):
        cfg = combo.get("config")
        if cfg:
            configs.add(cfg)
    return configs
