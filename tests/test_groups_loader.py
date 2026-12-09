"""Tests for model groups YAML loader."""

from __future__ import annotations

from pathlib import Path


def test_load_single_dimension_group(tmp_path):
    from app.services.groups_loader import load_groups, resolve_config

    yaml_path = tmp_path / "groups.yaml"
    yaml_path.write_text("""
groups:
  - id: test_group
    name: "Test Group"
    family: test
    dimensions:
      - id: quant
        name: "Quantization"
        type: single_choice
        options:
          - config: model_fp16
            label: "FP16"
            vram_gb: 16
          - config: model_q4
            label: "Q4"
            vram_gb: 6
""")

    groups = load_groups(yaml_path)
    assert len(groups) == 1
    assert groups[0]["id"] == "test_group"
    assert resolve_config(groups[0], {"quant": "model_fp16"}) == "model_fp16"
    assert resolve_config(groups[0], {"quant": "model_q4"}) == "model_q4"


def test_load_multi_dimension_group_with_combinations(tmp_path):
    from app.services.groups_loader import load_groups, resolve_config

    yaml_path = tmp_path / "groups.yaml"
    yaml_path.write_text("""
groups:
  - id: multi
    name: "Multi"
    family: test
    dimensions:
      - id: size
        name: "Size"
        type: single_choice
        options:
          - id: small
            label: "Small"
          - id: large
            label: "Large"
      - id: speed
        name: "Speed"
        type: single_choice
        options:
          - id: slow
            label: "Slow"
          - id: fast
            label: "Fast"
    combinations:
      - when: { size: small, speed: slow }
        config: model_small_slow
      - when: { size: small, speed: fast }
        config: model_small_fast
      - when: { size: large, speed: slow }
        config: model_large_slow
      - when: { size: large, speed: fast }
        config: model_large_fast
""")

    groups = load_groups(yaml_path)
    group = groups[0]
    assert resolve_config(group, {"size": "small", "speed": "slow"}) == "model_small_slow"
    assert resolve_config(group, {"size": "large", "speed": "fast"}) == "model_large_fast"


def test_resolve_config_no_match_returns_none(tmp_path):
    from app.services.groups_loader import load_groups, resolve_config

    yaml_path = tmp_path / "groups.yaml"
    yaml_path.write_text("""
groups:
  - id: g
    name: "G"
    family: test
    dimensions:
      - id: d
        name: "D"
        type: single_choice
        options:
          - id: a
            label: "A"
    combinations:
      - when: { d: a }
        config: model_a
""")

    groups = load_groups(yaml_path)
    assert resolve_config(groups[0], {"d": "b"}) is None


def test_load_missing_file_returns_empty():
    from app.services.groups_loader import load_groups
    groups = load_groups(Path("/nonexistent/path.yaml"))
    assert groups == []


def test_get_configs_in_group(tmp_path):
    from app.services.groups_loader import get_all_configs_in_group, load_groups

    yaml_path = tmp_path / "groups.yaml"
    yaml_path.write_text("""
groups:
  - id: g
    name: "G"
    family: test
    dimensions:
      - id: d
        name: "D"
        type: single_choice
        options:
          - config: direct_config
            label: "Direct"
    combinations:
      - when: { d: x }
        config: combo_config
""")

    groups = load_groups(yaml_path)
    configs = get_all_configs_in_group(groups[0])
    assert "direct_config" in configs
    assert "combo_config" in configs
