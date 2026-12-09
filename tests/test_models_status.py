"""Tests for /api/models/status endpoint."""

from __future__ import annotations

from pathlib import Path


def test_check_model_downloaded_with_existing_file(tmp_path):
    """If a ckpt file exists, model should report downloaded=True."""
    from app.api.models_status import check_model_downloaded

    ckpts = tmp_path / "ckpts"
    ckpts.mkdir()
    (ckpts / "test-model.safetensors").write_bytes(b"fake")

    urls = ["https://example.com/test-model.safetensors"]
    assert check_model_downloaded(urls, ckpts) is True


def test_check_model_downloaded_with_missing_file(tmp_path):
    """If no ckpt file exists, model should report downloaded=False."""
    from app.api.models_status import check_model_downloaded

    ckpts = tmp_path / "ckpts"
    ckpts.mkdir()

    urls = ["https://example.com/missing.safetensors"]
    assert check_model_downloaded(urls, ckpts) is False


def test_check_model_downloaded_empty_urls():
    """If model has no URLs, should report downloaded=False."""
    from app.api.models_status import check_model_downloaded

    assert check_model_downloaded([], Path("/tmp")) is False


def test_check_model_downloaded_gguf(tmp_path):
    """GGUF files should also be detected."""
    from app.api.models_status import check_model_downloaded

    ckpts = tmp_path / "ckpts"
    ckpts.mkdir()
    (ckpts / "ltx-2-19b-distilled_Q4_K_M.gguf").write_bytes(b"fake")

    urls = ["https://huggingface.co/Kijai/LTXV2_comfy/resolve/main/diffusion_models/ltx-2-19b-distilled_Q4_K_M.gguf"]
    assert check_model_downloaded(urls, ckpts) is True


def test_every_named_checkpoint_must_be_present(tmp_path):
    """One of two builds on disk is not "downloaded".

    A model config commonly lists a bf16 and an int8 build of the same weights.
    Checking only the first meant the answer flipped to true as soon as either
    arrived — and the panel and the worker both read this to decide whether a
    model is usable.
    """
    from app.api.models_status import check_model_downloaded

    urls = [
        "https://example.invalid/repo/resolve/main/model_bf16.safetensors",
        "https://example.invalid/repo/resolve/main/model_int8.safetensors",
    ]
    (tmp_path / "model_bf16.safetensors").write_bytes(b"x")
    assert check_model_downloaded(urls, tmp_path) is False

    (tmp_path / "model_int8.safetensors").write_bytes(b"x")
    assert check_model_downloaded(urls, tmp_path) is True


def test_alternate_path_suffix_is_stripped_from_the_name(tmp_path):
    """Wan2GP writes `url|subdir` to place a file somewhere other than ckpts/;
    the pipe and everything after it is not part of the filename."""
    from app.api.models_status import check_model_downloaded

    (tmp_path / "lora.safetensors").write_bytes(b"x")
    assert check_model_downloaded(
        ["https://example.invalid/x/resolve/main/lora.safetensors|%lora_dir"], tmp_path
    ) is True


def test_no_urls_is_not_downloaded(tmp_path):
    from app.api.models_status import check_model_downloaded

    assert check_model_downloaded([], tmp_path) is False
