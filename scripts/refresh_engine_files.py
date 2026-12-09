"""Regenerate `engine-model-files.json` — the complete file list per model_type.

Why this exists
---------------
`Wan2GP/defaults/<model_type>.json` names the transformer and, sometimes, a VAE.
It does NOT name the text encoder: every family handler declares that in
`query_model_def` as `text_encoder_URLs` + `text_encoder_folder`, and `wgp.py`
only resolves it at load time. Reading the defaults file alone therefore
under-counts LTX-2 by a 13.2 GB gemma-3-12b encoder, and z-image by a ~9 GB
Qwen3 one — which is exactly how a worker came to advertise `t2v`, win a job,
and spend three hours downloading inside it.

The only place the full list exists is `wgp.download_models`. This script boots
the engine the same way the service does (`app/engine/bootstrap.init_wgp`) and
walks the same properties in the same order, but resolves each URL to a path
instead of fetching it. The result is committed as `engine-model-files.json` so
`model_manager` can answer "are this alias's weights on disk?" without torch,
without a GPU, and without the engine running.

Each entry carries a `sources` map of sha256 hashes over the engine files it was
derived from. A revendor that changes a handler or a defaults file changes those
hashes, `model_manager._snapshot_is_fresh` returns False, and the affected alias
stops being advertised until this script is run again. Stale beats wrong.

Read-only with respect to `Wan2GP/`: nothing here downloads, moves or deletes.
(`wgp.get_lora_dir` will `mkdir` an empty loras folder — the engine does that on
every start anyway.)

Usage (the engine needs its own vendored interpreter; the system Python has no
torch)::

    set PYTHONPATH=<repo root>
    set NAL_WAN2GP_WAN2GP_PATH=<repo root>/Wan2GP
    Wan2GP/env/python.exe scripts/refresh_engine_files.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENGINE_DIR = Path(os.environ.get("NAL_WAN2GP_WAN2GP_PATH") or (ROOT / "Wan2GP")).resolve()
SNAPSHOT_FILE = ROOT / "engine-model-files.json"

# `download_models` reads the quantised build out of a multi-build `URLs` list
# using the server's own quantisation settings. Those are module globals in
# wgp.py, read here rather than hard-coded so a config change is visible in the
# regenerated snapshot instead of silently diverging from what the engine loads.
_SHARED_KEY = "__shared__"

# String-valued properties are model_type references, not URLs
# (`get_model_recursive_prop`). Following them is what makes the `sources`
# fingerprint cover the inherited definitions too — `ltx2_distilled_gguf_q4_k_m`
# gets all of its files from `ltx2_distilled`, so a change there must invalidate
# it.
_INHERITABLE_PROPS = (
    "URLs",
    "URLs2",
    "preload_URLs",
    "VAE_URLs",
    "loras",
    "text_encoder_URLs",
    "modules",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path: str) -> str:
    """`path` as a forward-slash path relative to the engine root.

    `model_manager` joins these onto `Wan2GP/`, and a snapshot committed on
    Windows has to read on Linux, so the separator is normalised here rather
    than at every consumer.
    """
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            candidate = candidate.relative_to(ENGINE_DIR)
        except ValueError:
            # Outside the engine tree (an operator-configured checkpoints path).
            # Keep it absolute; the consumer will simply never find it, which is
            # the honest answer for a path we cannot reason about.
            return candidate.as_posix()
    return candidate.as_posix()


def _curated_model_types() -> list[str]:
    """Every model_type the worker advertises, video and image.

    Sourced from the same two tables the runtimes advertise from, so a family
    added to the catalog without a snapshot entry fails the guard test instead
    of quietly reintroducing the cold-download.
    """
    from app.services import video_models
    from app.t2i import manager as t2i_manager

    types: list[str] = []
    for spec in video_models.all_specs():
        if spec.model_type not in types:
            types.append(spec.model_type)
    for spec in t2i_manager._SPECS:
        for candidate in (spec.model_type, spec.controlnet_model_type):
            if candidate and candidate not in types:
                types.append(candidate)
    return types


def _up_front_shared_defs(wgp) -> list[dict[str, Any]] | None:
    """The download definitions the engine fetches before ANY generation.

    WanGP <= 12.53: `download_models` opened with
    `process_files_def(**query_core_shared_model_files())` and the matanyone
    definition, unconditionally, so those files belonged to every model and
    were recorded under `__shared__`.

    WanGP 21.01 removed that block: preprocessors are "optional assets ...
    never a generation prerequisite" (`shared/utils/optional_assets.py`) and
    each one is fetched by the feature that uses it. There is nothing the
    engine fetches up front any more, so there is no `__shared__` group to
    record -- None, and `model_manager` then offers no shared entry, which is
    the true answer rather than a list of files no generation waits for.
    """
    if not hasattr(wgp, "query_core_shared_model_files"):
        return None
    return [
        wgp.query_core_shared_model_files(),
        wgp.query_matanyone_download_def(wgp.server_config),
    ]


def _boot_engine():
    """Import wgp with the headless gradio stub, exactly as the service does."""
    from app.engine.bootstrap import init_wgp

    return init_wgp(
        str(ENGINE_DIR),
        gpu=os.environ.get("NAL_WAN2GP_GPU", "cuda:0"),
        profile=int(os.environ.get("NAL_WAN2GP_PROFILE", "4")),
        attention=os.environ.get("NAL_WAN2GP_ATTENTION", "sdpa"),
    )


def _file_entry(path: str, url: str, kind: str = "file",
                any_of: list[str] | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"path": _rel(path), "url": url, "kind": kind}
    alternates = [_rel(p) for p in (any_of or [])]
    alternates = [p for p in alternates if p != entry["path"]]
    if alternates:
        entry["any_of"] = alternates
    return entry


def _as_url_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [value]
    return [v for v in value if isinstance(v, str)]


def _resolve_urls(wgp, model_type: str, prop: str) -> list[str]:
    """`prop` for `model_type` with model_type references followed."""
    seen: set[str] = set()
    current = model_type
    while current and current not in seen:
        seen.add(current)
        model_def = wgp.get_model_def(current) or {}
        value = model_def.get(prop)
        if isinstance(value, str) and not value.startswith("http"):
            current = value
            continue
        return _as_url_list(value)
    return []


def _referenced_model_types(wgp, model_type: str) -> list[str]:
    """`model_type` plus every model_type its properties inherit from."""
    order: list[str] = []
    pending = [model_type]
    while pending:
        current = pending.pop(0)
        if not current or current in order:
            continue
        order.append(current)
        model_def = wgp.get_model_def(current)
        if not isinstance(model_def, dict):
            continue
        for prop in _INHERITABLE_PROPS:
            value = model_def.get(prop)
            if isinstance(value, str) and not value.startswith("http"):
                pending.append(value)
    return order


def _handler_sources(wgp, model_type: str) -> list[Path]:
    """The handler module implementing `model_type`, and its `infos.py`.

    Both carry file lists: `query_model_def` declares the text encoder, and the
    `infos` module is where several families keep the per-architecture spec that
    `query_model_files` indexes into.
    """
    try:
        base = wgp.get_base_model_type(model_type)
        handler = wgp.model_types_handlers[base]
    except Exception:
        return []
    module = sys.modules.get(getattr(handler, "__module__", "") or "")
    source = getattr(module, "__file__", None)
    if not source:
        return []
    handler_path = Path(source).resolve()
    found = [handler_path]
    infos = handler_path.parent / "infos.py"
    if infos.is_file():
        found.append(infos)
    return found


def _sources_for(wgp, model_type: str) -> dict[str, str]:
    paths: list[Path] = []
    for referenced in _referenced_model_types(wgp, model_type):
        candidate = ENGINE_DIR / "defaults" / f"{referenced}.json"
        if candidate.is_file():
            paths.append(candidate)
    paths.extend(_handler_sources(wgp, model_type))

    sources: dict[str, str] = {}
    for path in paths:
        key = _rel(str(path))
        if key not in sources:
            sources[key] = _sha256(path)
    return dict(sorted(sources.items()))


def _download_def_entries(download_defs: Any) -> list[dict[str, Any]]:
    """Flatten a handler/shared download definition into path entries.

    Mirrors `shared/utils/download.process_files_def`: a source folder with an
    empty file list is a whole-repo snapshot (a directory), anything else is a
    file at `ckpts/<target>/<source>/<name>`.
    """
    from shared.utils import files_locator as fl
    from shared.utils.download import _download_relpath
    from shared.utils.hf import build_hf_url

    if not download_defs:
        return []
    if isinstance(download_defs, dict):
        download_defs = [download_defs]

    entries: list[dict[str, Any]] = []
    for download_def in download_defs:
        if not isinstance(download_def, dict):
            continue
        repo_id = download_def.get("repoId") or ""
        source_folders = download_def.get("sourceFolderList") or []
        file_lists = download_def.get("fileList") or []
        target_folders = download_def.get("targetFolderList")
        if target_folders is None:
            target_folders = [None] * len(source_folders)
        # `strict=False` because `process_files_def` zips these three the same
        # way: a handler is free to hand back a shorter `fileList`, and the
        # engine simply stops at the shortest.
        for source_folder, file_list, target_folder in zip(
            source_folders, file_lists, target_folders, strict=False
        ):
            if not file_list:
                # A whole-folder entry is fetched by the engine itself
                # (`snapshot_download` with `allow_patterns`), never by the
                # panel; the URL is here to identify the source, not to be
                # handed to `model_manager.download_file`.
                folder = _download_relpath(source_folder, "", target_folder).rstrip("\\/")
                if folder:
                    entries.append(
                        _file_entry(fl.get_download_location(folder),
                                    build_hf_url(repo_id, source_folder), kind="dir")
                    )
                continue
            for filename in file_list:
                if not filename:
                    continue
                rel_path = _download_relpath(source_folder, filename, target_folder)
                # `hf_hub_download` resolves to `main`; spell that out so the
                # panel's plain-urllib downloader can fetch the same bytes
                # without huggingface_hub installed.
                entries.append(
                    _file_entry(fl.get_download_location(rel_path),
                                build_hf_url(repo_id, source_folder, filename))
                )
    return entries


def _model_files(wgp, model_type: str) -> list[dict[str, Any]]:
    """Every file `download_models` would fetch for `model_type`.

    Walks the same properties in the same order as `wgp.download_models`, minus
    the fetching. The one ordering difference is that the text encoder is
    appended here rather than being resolved separately at load time
    (`wgp.py:4037`) — it is the same file either way, and the point of this list
    is completeness, not sequence.
    """
    from shared.utils import files_locator as fl

    model_def = wgp.get_model_def(model_type)
    if not isinstance(model_def, dict):
        raise KeyError(f"unknown model_type {model_type!r}")

    try:
        lora_dir = wgp.get_lora_dir(model_type)
    except Exception:
        lora_dir = None

    entries: list[dict[str, Any]] = []

    # The transformer. A model_type commonly ships bf16 *and* int8/nvfp4/GGUF
    # builds of one checkpoint; the engine picks by `transformer_quantization`,
    # so that is the path we require — and the rest go in `any_of`, because a
    # user who set a different quantisation has an equally loadable file.
    transformer_urls = _resolve_urls(wgp, model_type, "URLs")
    chosen = wgp.get_model_filename(
        model_type,
        quantization=wgp.transformer_quantization,
        dtype_policy=wgp.transformer_dtype_policy,
        model_def=model_def,
    )
    if chosen:
        entries.append(
            _file_entry(
                fl.get_download_location(chosen, lora_dir=lora_dir),
                chosen,
                any_of=[fl.get_download_location(u, lora_dir=lora_dir)
                        for u in transformer_urls],
            )
        )

    # `preload_URLs` is inherited through model_type references; `VAE_URLs` is
    # not (`wgp.download_models` passes recursive=False for it). Following a
    # non-http string anyway is harmless — a VAE_URLs that is a bare name would
    # make the engine raise, so there is no case where the two disagree.
    for prop in ("preload_URLs", "VAE_URLs"):
        for url in _resolve_urls(wgp, model_type, prop):
            entries.append(_file_entry(fl.get_download_location(url, lora_dir=lora_dir), url))

    for url in _resolve_urls(wgp, model_type, "loras"):
        entries.append(_file_entry(wgp.get_lora_local_path(lora_dir, url), url))

    # The text encoder — the whole reason this script exists. Declared by the
    # handler in `query_model_def`, never in `defaults/<model_type>.json`, and
    # placed under its own `text_encoder_folder` rather than flat in `ckpts/`.
    text_encoder_urls = _resolve_urls(wgp, model_type, "text_encoder_URLs")
    text_encoder_folder = model_def.get("text_encoder_folder") or None
    text_encoder_filename = ""
    if text_encoder_urls:
        text_encoder_filename = wgp.get_model_filename(
            model_type=model_type,
            quantization=wgp.text_encoder_quantization,
            dtype_policy=wgp.transformer_dtype_policy,
            URLs=text_encoder_urls,
        )
    else:
        # A handful of families name the encoder from a handler method instead.
        try:
            handler = wgp.model_types_handlers[wgp.get_base_model_type(model_type)]
            get_name = getattr(handler, "get_text_encoder_filename", None)
            if get_name is not None:
                text_encoder_filename = get_name(wgp.text_encoder_quantization) or ""
        except Exception:
            text_encoder_filename = ""
    if text_encoder_filename:
        entries.append(
            _file_entry(
                fl.get_download_location(text_encoder_filename, force_path=text_encoder_folder),
                text_encoder_filename,
                any_of=[
                    fl.get_download_location(u, force_path=text_encoder_folder)
                    for u in text_encoder_urls
                ],
            )
        )

    # Everything the family handler fetches on its own account: VAEs,
    # upscalers, connectors, tokenizers. `query_model_files` is the only
    # declaration of these; the defaults file names none of them.
    try:
        base = wgp.get_base_model_type(model_type)
        handler = wgp.model_types_handlers[base]
        query = getattr(handler, "query_model_files", None)
        if query is not None:
            entries.extend(
                _download_def_entries(
                    query(lambda name: [os.path.basename(str(name))] if name else [],
                          base, model_def)
                )
            )
    except Exception as exc:  # noqa: BLE001 - report, do not half-write a snapshot
        raise RuntimeError(f"{model_type}: query_model_files failed: {exc}") from exc

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        if entry["path"] in seen:
            continue
        seen.add(entry["path"])
        deduped.append(entry)
    return deduped


def external_groups() -> dict[str, Any]:
    """Groups in the committed snapshot that this script did not produce.

    Everything else here is enumerated out of the booted engine, so a rebuild
    that started from an empty dict would drop anything the engine does not know
    about -- today the BitNet embedding weights, which come straight from
    HuggingFace and have no `model_type` in Wan2GP at all. The symptom would be
    a model that silently stops being fetchable one revendor later, with no
    error anywhere, so they are carried forward instead.

    `origin: external` is what marks them. A group without it is ours to
    regenerate; a group with it is not.
    """
    try:
        committed = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        name: entry
        for name, entry in (committed.get("models") or {}).items()
        if isinstance(entry, dict) and entry.get("origin") == "external"
    }


# Every name `query_core_shared_model_files` can pick for the depth checkpoint
# (wgp.py:3548-3549). Which one it picks depends on
# `server_config["depth_anything_v2_variant"]`, so it describes the machine that
# ran this script rather than the engine.
_DEPTH_VARIANTS = (
    "depth_anything_v2_vitl.pth",
    "depth_anything_v2_vitb.pth",
    "depth_anything_v3_metric_large_bf16.safetensors",
)


def _widen_depth_variant(entries: list[dict[str, Any]]) -> None:
    """Let any of the three depth checkpoints satisfy the depth entry.

    Nothing else in the shared list is configurable, and this one is, so a
    snapshot taken on a machine set to `vitl` names a file that a machine set
    to `vitb` will never have -- while that machine holds the file its engine
    actually wants and is perfectly able to generate.

    Left alone, that reads as a missing required model: the panel asks for a
    download the worker does not need and already has the answer to. `any_of`
    is the mechanism that already exists for "the same thing under another
    name" (`_entry_is_present`), which is exactly what these are.

    The recorded name is deliberately NOT repeated in its own `any_of`. That
    list means *alternates to* `path`, in two places at once: `_entry_is_present`
    only consults it when `path` is absent, and `mirror_models_to_r2.wanted_files`
    subtracts it, so a self-referencing entry would quietly drop the depth
    checkpoint out of the R2 mirror.
    """
    for entry in entries:
        name = entry["path"].rsplit("/", 1)[-1]
        if name in _DEPTH_VARIANTS:
            prefix = entry["path"][: -len(name)]
            entry["any_of"] = [prefix + alt for alt in _DEPTH_VARIANTS if alt != name]


def build_snapshot() -> dict[str, Any]:
    """Boot the engine and enumerate every curated model_type."""
    wgp = _boot_engine()

    previous_cwd = os.getcwd()
    # `files_locator` resolves `ckpts` and `%lora_dir` relative to the process
    # cwd; the engine runs from its own root, so we do too while enumerating.
    os.chdir(ENGINE_DIR)
    try:
        models: dict[str, Any] = {}
        for model_type in _curated_model_types():
            models[model_type] = {
                "files": _model_files(wgp, model_type),
                "sources": _sources_for(wgp, model_type),
            }
        shared_defs = _up_front_shared_defs(wgp)
        if shared_defs is not None:
            # Both of these, because `download_models` (WanGP <= 12.53) fetches
            # both in the same unconditional opening block before it looks at
            # which model was asked for. Recording only the first left
            # matanyone for the engine to fetch through its own non-resuming
            # downloader, which is the path this snapshot exists to keep it off.
            #
            # The matanyone definition reads `server_config`, so what lands
            # here is the variant THIS machine is configured for.
            shared = _download_def_entries(shared_defs)
            deduped: list[dict[str, Any]] = []
            seen: set[str] = set()
            for entry in shared:
                if entry["path"] in seen:
                    continue
                seen.add(entry["path"])
                deduped.append(entry)

            _widen_depth_variant(deduped)

            # Both files, so that editing either definition marks the group stale.
            assets_rel = "preprocessing/matanyone/utils/model_assets.py"
            models[_SHARED_KEY] = {
                "files": deduped,
                "sources": {
                    "wgp.py": _sha256(ENGINE_DIR / "wgp.py"),
                    assets_rel: _sha256(ENGINE_DIR / assets_rel),
                },
            }
        models.update(external_groups())
    finally:
        os.chdir(previous_cwd)

    return {"engine_version": getattr(wgp, "WanGP_version", ""), "models": models}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default=str(SNAPSHOT_FILE),
        help="where to write the snapshot (default: engine-model-files.json at the repo root)",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="regenerate and diff against the committed snapshot; write nothing",
    )
    args = parser.parse_args()

    snapshot = build_snapshot()
    rendered = json.dumps(snapshot, indent=2, sort_keys=True) + "\n"

    out = Path(args.out)
    if args.check:
        current = out.read_text(encoding="utf-8") if out.is_file() else ""
        if current == rendered:
            print(f"{out.name} is up to date ({len(snapshot['models'])} entries)")
            return 0
        print(f"{out.name} is STALE — re-run without --check", file=sys.stderr)
        return 1

    out.write_text(rendered, encoding="utf-8")
    total = sum(len(e["files"]) for e in snapshot["models"].values())
    print(f"wrote {out} — {len(snapshot['models'])} entries, {total} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
