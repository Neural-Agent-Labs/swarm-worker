# NAL Re-Vendor Patches Log — Wan2GP

Records every change made to **upstream (tracked) `Wan2GP/` files** to make NAL's
headless engine (`app/`) boot and generate on a freshly re-vendored Wan2GP. The
next re-vendor re-applies anything listed here.

> **Why this file lives in `docs/` and not in `Wan2GP/`.**
> It used to sit at `Wan2GP/NAL_REVENDOR_PATCHES.md` — inside a tree that is
> gitignored by this repo and untracked by the nested upstream clone. So the one
> document telling a future re-vendor what to re-apply existed on exactly one
> disk, in neither repository, and would have been lost with the checkout. It is
> tracked here now; `Wan2GP/NAL_REVENDOR_PATCHES.md` is a stub pointing at it.

## Re-pin after every re-vendor

```
python scripts/pin_engine.py --write     # then commit engine-pin.json + engine-overlay/
python scripts/pin_engine.py             # what CI runs
```

`engine-pin.json` records the **upstream commit the tree was merged from** —
`git merge-base HEAD origin/main`, not `HEAD`. `HEAD` is our own merge commit
and is on no remote; the nested clone has never been pushed, so nothing outside
this disk can fetch it.

`engine-overlay/` holds every file the vendored tree has that upstream does
not, byte for byte, hashed in the pin. Until 2026-08-26 that was
`defaults/model_groups.yaml` — 348 lines of ours — living only inside the
gitignored directory, in a clone with no remote. It would have gone with the
checkout and neither repository would have noticed. After a re-vendor, copy the
overlay back in before re-pinning.

Read `git diff origin/main HEAD` with care: on this checkout it reports 204
files and 28,772 deletions, because upstream has moved on since the merge.
Against the merge's actual parent it is one added file. The pin uses the
merge base for exactly this reason.

## v21.01 (2026-12-09)

**Upstream `Wan2GP/` files patched: NONE.** (Four re-vendors running.)

270 upstream commits merged (`f4f59b39`, rollback `rollback/v12.53-4c97081`).
The tree differs from `origin/main` by our two overlay files only.

What changed for a re-vendor:

- **The gradio stub is no longer the primary path.** 21.01 patches gradio
  internals at import; the engine now imports the *real* gradio from
  `Wan2GP/env` (`_gradio_for_the_engine` in `app/engine/bootstrap.py`). The stub
  is a fallback and gained `__mro_entries__`, absorbed class assignments, a
  catch-all `gradio.themes` and string `__name__`/`__annotations__` for
  `functools.wraps`.
- **mmgp is bundled** (`Wan2GP/mmgp`, 5.0.0) and `target_mmgp_version` is gone,
  so the old `exit()`-on-mismatch trap no longer exists. Do not
  `pip install mmgp` into the env; the engine root wins on `sys.path` anyway.
- **No up-front shared preprocessor group.** `download_models` stopped
  fetching pose/depth/flow/... before every generation;
  `scripts/refresh_engine_files.py` records no `__shared__` entry for such a tree.
- **Line endings.** The nested clone has `core.autocrlf=true`, so the overlay
  files sit on disk as CRLF and the pin hashes those bytes; `engine-overlay/**`
  is `-text`, so the committed copies are CRLF too. Re-pin from a tree whose
  overlay files are checked out the same way.
- LTX-2.5 needs ~2 GB of new int8 connectors plus a 12.6 MB scene embedding;
  see the report.

Full report: `docs/REVENDOR_2026-12-09-v21.01.md`.

## v12.53 (2026-08-17)

**Upstream `Wan2GP/` files patched: NONE.** (Three re-vendors running.)

47 upstream commits merged (`0f5e42b`, rollback `rollback/v12.3456-f1efdf8`).
The vendored tree differs from `origin/main` by exactly one added file —
`defaults/model_groups.yaml`, which is ours. The gradio stub held with zero
changes again.

Full report: `docs/REVENDOR_2026-08-17-v12.53.md`.

Two things to watch that are *not* upstream patches:

- `target_mmgp_version` moved `3.7.10` → **`3.7.12`**, and `wgp.py:172` calls
  `exit()` on mismatch (a `SystemExit`, which bootstrap's `except Exception`
  does not catch). The installed mmgp is 3.7.6, so this is now **two** bumps
  behind. Run `python launcher.py update` before expecting the engine to start.
- **NVFP4 is Blackwell-only.** `shared/qtypes/nvfp4.py` gates on
  `torch.cuda.get_device_capability() >= (10, 0)`. The NVFP4 checkpoint is the
  smallest file in the release and the least portable — do not read "smaller
  weights" as "runs on a smaller card". `Wan2GPAdapter.capabilities()` drops the
  `ltx2.5-nvfp4` alias on non-Blackwell hosts for this reason.
- **The engine's downloader cannot resume, and a lost job takes the download
  with it.** `shared/utils/download.py:229` builds
  `temp_dir_path = os.path.join(tgt, f"_temp{time.time()}")` — a *new*
  directory per call. `hf_hub_download`'s resume state (the `.incomplete` file
  under `.cache/huggingface/download/`) lives inside it, so no second attempt
  can ever find the first one's bytes: every retry starts at zero. And the
  `shutil.rmtree` on the last line has no `try`/`finally` around it, so the
  directory leaks when the fetch raises and is discarded when the job that
  triggered it goes away.

  Measured on 26.08.2026 fetching LTX-2's 13.2 GB gemma-3-12b text encoder:
  3h04m for the first attempt, 36 min for the second, and **nothing on disk at
  the end of either**. Between them they left 11 GB of orphaned `_temp*` on a
  volume that was already at 99%.

  We do not patch it (three re-vendors with zero upstream patches, and this
  tree is gitignored, so the patch would have to be re-applied by hand every
  time). We route around it instead: once a model's real file list is known
  (`engine-model-files.json`), the encoder is fetched by *our* downloader,
  `model_manager.download_file`, which writes `<name>.part` and renames — so it
  resumes, and the engine then finds the file already present and never enters
  this path. If that snapshot ever goes stale for a family, this is the cost of
  the miss, and it is measured in hours rather than minutes.

## v12.3456 (2026-07-30)

**Upstream `Wan2GP/` files patched: NONE.** (Two versions running.)

48 upstream commits merged; the vendored tree differed from `origin/main` by
exactly one added file — `defaults/model_groups.yaml`, ours.

The generic gradio stub from v12.26 held with **zero** changes. Upstream added a
whole new Pixi-based custom component (`shared/gradio/wangp_image_editor/`) plus
`shared/resolutions.py` and `shared/utils/gguf_mapping.py`; all 22 UI modules
`wgp.py` imports were verified to import clean under the stub. The
`_GradioStubFinder` on `sys.meta_path` is what makes this hold — keep it.

Two things to watch that are *not* upstream patches:

- `target_mmgp_version` moved `3.7.6` → `3.7.10`; see the v12.53 note above.
- `wgp.py:69` imports `shared/attention.py`, which calls
  `torch.cuda.get_device_capability()` at module level. On a host without a
  working CUDA driver this **segfaults** (exit 139) rather than raising — so a
  headless import can only be verified on a GPU host. Use
  `python -X faulthandler` to see where a 139 actually died. This is upstream
  behaviour, not something to patch.

Full report: `docs/REVENDOR_2026-07-30-v12.3456.md`.

## v12.26 (2026-06-23)

**Upstream `Wan2GP/` files patched: NONE.**

All fixes required to boot headless on v12.26 were made on the NAL side in
`app/engine/bootstrap.py`, so nothing here needs to be re-applied on top of the
vendored tree. Details are kept only so the next re-vendor knows *why* no
upstream edit was needed and what to watch for.

### What broke on v12.26 and where the fix lives (all NAL-side)

`wgp.py` (v12.26) imports several `shared/gradio/*` UI modules at module-import
time. NAL runs the engine **headless** with a fake `gradio` module injected into
`sys.modules` (see `app/engine/bootstrap.py`). v12.26's UI modules exercised the
gradio stub in three new ways that the old stub did not handle:

1. **`shared/gradio/video_preview.py`** runs `install()` at import, which reads
   and assigns class attributes like `gr.Video._format_video`. The stub class
   `_GrCallable` previously only handled *instance* attribute access, so a
   *class*-level read raised `AttributeError: type object '_GrCallable' has no
   attribute '_format_video'`.
   **Fix (NAL-side):** added metaclass `_GrMeta` whose `__getattr__` returns a
   no-op stub, so class-level reads on stub classes are absorbed.

2. **`shared/gradio/hierarchy_selector/hierarchy_selector.py`** does
   `class HierarchySelector(FormComponent)` where `FormComponent` came from
   `from gradio.components.base import ...`. The stub returned *instances*, and
   a class cannot subclass an instance → `TypeError: __mro_entries__ must return
   a tuple`.
   **Fix (NAL-side):** stub submodule `__getattr__` and `_StubModule.__getattr__`
   now return the `_GrCallable` **class** (a real, subclassable `type`) instead
   of an instance. Calling it (`FormComponent(...)`) still yields an instance.

3. **`shared/gradio/local_file_picker.py`** (and `finetune_editor.py`) import
   gradio internals not in the hand-maintained stub submodule list, e.g.
   `gradio.component_meta`, `gradio.components.base.server` →
   `ModuleNotFoundError: No module named 'gradio.component_meta'`.
   **Fix (NAL-side):** added a `sys.meta_path` finder `_GradioStubFinder` that
   synthesizes a catch-all stub module for **any** not-yet-loaded `gradio.*` /
   `gradio_*` submodule. This makes the stub future-proof against new UI-only
   gradio imports added by future Wan2GP versions.

## Re-vendor guidance

- If a future Wan2GP version fails to import headless with a gradio-related
  `AttributeError` / `TypeError: __mro_entries__` / `ModuleNotFoundError:
  gradio.*`, the fix almost certainly belongs in `app/engine/bootstrap.py` (the
  gradio stub), **not** in upstream files.
- Only edit a tracked `Wan2GP/` file as a last resort, keep it minimal +
  defensive (wrap UI-only code in `try/except`), and record it in this file.
- After merging upstream, re-run the model classification before anything else:
  `ModelRegistry.load()` warns by name when a new architecture lands in
  `family="other"`. That warning is the cheapest signal that the tables in
  `app/services/model_registry.py` need extending.
- New video models also need an entry in `app/services/video_models.py` (alias →
  `model_type` + VRAM floor) and in `worker-models.curated.json`, or clients
  cannot reach them and workers will not download them.
