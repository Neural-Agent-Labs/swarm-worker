"""Bootstrap module for headless Wan2GP engine initialization.

The key challenge: wgp.py imports ``gradio`` at module level.
We inject a comprehensive stub module into ``sys.modules`` before
importing wgp so that all gradio references resolve to harmless
no-ops.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import logging
import os
import re
import sys
import threading
import types
from pathlib import Path

logger = logging.getLogger(__name__)

_engine_lock = threading.Lock()
_wgp_module: types.ModuleType | None = None
_original_cwd: str | None = None


# ---------------------------------------------------------------------------
# Gradio Stub
# ---------------------------------------------------------------------------

class _GrMeta(type):
    """Metaclass so class-level attribute access on stub classes is a no-op.

    wgp.py (v12.26) imports ``shared/gradio/video_preview.py`` which at module
    import time runs ``install()`` -> ``gr.Video._format_video`` (and assigns
    patched methods back onto ``gr.Video`` etc.). With the lazy gradio stub
    ``gr.Video`` is the ``_GrCallable`` *class*; class-level attribute reads
    bypass instance ``__getattr__``. This metaclass makes any missing
    class attribute resolve to a no-op stub and silently absorbs assignments,
    so the headless UI-only video-preview monkeypatch is harmless.
    """

    def __getattr__(cls, name: str):
        return _GrCallable()

    def __setattr__(cls, name: str, value) -> None:
        # Every stubbed gradio name (`gr.Tabs`, `gr.Button`, ...) is this one
        # shared class, so an upstream monkeypatch such as WanGP 21.01's
        # `gr.Tabs.__init__ = ...` (shared/utils/plugins.py) would otherwise
        # rewrite the constructor of *every* stub at once. Absorb assignments
        # onto the shared class; subclasses upstream defines keep normal
        # class attributes.
        if cls.__dict__.get("_gr_shared_stub", False):
            return
        type.__setattr__(cls, name, value)

    def __delattr__(cls, name: str) -> None:
        if cls.__dict__.get("_gr_shared_stub", False):
            return
        type.__delattr__(cls, name)


class _GrCallable(metaclass=_GrMeta):
    """A universal no-op callable that returns itself on every operation.

    It can be instantiated, called, subscribed, iterated, used as a
    context manager, and attribute-accessed -- all silently returning
    another ``_GrCallable`` or a sensible default.
    """

    _gr_shared_stub = True  # read by _GrMeta.__setattr__; subclasses do not inherit it via __dict__

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _GrCallable()

    def __getattr__(self, name: str):
        # `functools.wraps(stub)` copies these and insists on strings
        # (WanGP 21.01 `gradio_queue_wakeup_patch`: `@wraps(routes.App.create_app)`).
        if name in ("__name__", "__qualname__"):
            return "GradioStub"
        if name == "__annotations__":
            return {}
        if name == "__type_params__":
            return ()
        return _GrCallable()

    def __mro_entries__(self, bases):
        # An instance used as a base class (WanGP 21.01:
        # `class X(Mixin, ranged_response.RangedFileResponse)`, where the
        # second name resolves through `_GrMeta` to an instance) stands in
        # for the stub class. Without this, the catch-all `__getattr__`
        # answers `__mro_entries__` with a stub instead of a tuple and the
        # engine dies at import.
        return (_GrCallable,)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def __iter__(self):
        return iter([])

    def __bool__(self):
        return False

    def __repr__(self):
        return "<GradioStub>"

    def __str__(self):
        return ""

    def __len__(self):
        return 0


class _StubModule(types.ModuleType):
    """Module subclass with catch-all __getattr__ returning _GrCallable.

    Returns the ``_GrCallable`` *class* (not an instance) so that gradio
    symbols pulled from this module can be used both as callables
    (``gr.Button(...)``) and as base classes
    (``class X(FormComponent): ...``) -- v12.26 components subclass
    ``gradio.components.base.FormComponent`` at import time.
    """
    def __getattr__(self, name: str):
        return _GrCallable


class _GradioStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Synthesize any ``gradio.*`` (or gradio extension) submodule on demand.

    v12.26's ``shared/gradio/*`` UI modules import a long, evolving set of
    gradio internals at module load time (``gradio.component_meta``,
    ``gradio.components.base.server``, ``gradio.events``, ...). Rather than
    hand-enumerate every one, this finder returns a catch-all ``_StubModule``
    for any not-yet-loaded gradio submodule, so headless wgp import never
    fails on a missing UI-only gradio internal.
    """

    _PREFIXES = ("gradio.", "gradio_")

    def find_spec(self, fullname, path=None, target=None):
        if fullname in sys.modules:
            return None
        if not fullname.startswith(self._PREFIXES):
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def create_module(self, spec):
        mod = _StubModule(spec.name)
        mod.__path__ = []  # treat as package so submodule imports recurse here
        mod.__file__ = os.path.abspath(__file__)
        mod.__spec__ = spec
        return mod

    def exec_module(self, module):
        # Nothing to execute -- attributes resolve lazily via __getattr__.
        pass


_stub_finder_installed = False


def _install_gradio_stub_finder() -> None:
    """Register the gradio stub meta-path finder (idempotent)."""
    global _stub_finder_installed
    if _stub_finder_installed:
        return
    sys.meta_path.append(_GradioStubFinder())
    _stub_finder_installed = True


def _build_gradio_stub() -> types.ModuleType:
    """Build a fake ``gradio`` package that satisfies all wgp.py imports."""
    _install_gradio_stub_finder()
    gr = _StubModule("gradio")
    gr.__path__ = []  # make it look like a package
    gr.__version__ = "4.0.0"
    # Give a valid __file__ so torch's inspect.getfile() doesn't crash
    _stub_file = os.path.abspath(__file__)
    gr.__file__ = _stub_file
    gr.__spec__ = importlib.machinery.ModuleSpec("gradio", None, origin=_stub_file)

    # Common classes / functions that wgp.py references at import time
    _names = [
        "Blocks", "Row", "Column", "Tab", "Tabs", "Button", "Textbox",
        "Number", "Slider", "Checkbox", "Dropdown", "Image", "Video",
        "Audio", "File", "HTML", "Markdown", "State", "update", "Progress",
        "Gallery", "Accordion", "Group", "Box", "Radio", "Label",
        "ColorPicker", "HighlightedText", "JSON", "Dataset", "Dataframe",
        "Plot", "Model3D", "BarPlot", "LinePlot", "ScatterPlot",
        "ChatInterface", "ChatMessage", "Error", "Warning", "Info",
        "LoginButton", "LogoutButton", "DownloadButton", "UploadButton",
        "ClearButton", "DuplicateButton", "Chatbot", "Code",
        "FileExplorer", "MultimodalTextbox", "ImageEditor",
        "AnnotatedImage", "Timer",
    ]
    for name in _names:
        setattr(gr, name, _GrCallable)

    # Functions that return a value directly
    gr.update = lambda **kwargs: kwargs
    gr.skip = lambda: None
    gr.no_reload = lambda fn: fn  # decorator passthrough
    gr.on = _GrCallable()
    gr.mount_gradio_app = _GrCallable()
    gr.close_all = _GrCallable()
    gr.set_static_paths = _GrCallable()

    # Themes
    # Catch-all like every other stub module: WanGP 21.01 reads
    # `gr.themes.colors.Color` at import, a name the fixed list below never had.
    themes_mod = _StubModule("gradio.themes")
    themes_mod.__path__ = []
    themes_mod.__file__ = _stub_file
    themes_mod.__spec__ = importlib.machinery.ModuleSpec("gradio.themes", None, origin=_stub_file)
    themes_mod.Base = _GrCallable
    themes_mod.Default = _GrCallable
    themes_mod.Soft = _GrCallable
    themes_mod.Glass = _GrCallable
    themes_mod.Monochrome = _GrCallable
    themes_mod.Citrus = _GrCallable
    themes_mod.Ocean = _GrCallable
    gr.themes = themes_mod

    # Themes sub-modules (gradio.themes.utils, gradio.themes.utils.sizes, etc.)
    themes_utils = types.ModuleType("gradio.themes.utils")
    themes_utils.__path__ = []
    themes_utils.__file__ = _stub_file
    themes_utils.__spec__ = importlib.machinery.ModuleSpec("gradio.themes.utils", None, origin=_stub_file)
    themes_utils.__class__ = type("utils", (types.ModuleType,), {
        "__getattr__": lambda self, n: _GrCallable
    })
    themes_mod.utils = themes_utils

    themes_utils_sizes = types.ModuleType("gradio.themes.utils.sizes")
    themes_utils_sizes.__path__ = []
    themes_utils_sizes.__file__ = _stub_file
    themes_utils_sizes.__spec__ = importlib.machinery.ModuleSpec("gradio.themes.utils.sizes", None, origin=_stub_file)
    themes_utils_sizes.__class__ = type("sizes", (types.ModuleType,), {
        "__getattr__": lambda self, n: _GrCallable
    })
    themes_utils_sizes.Size = _GrCallable
    themes_utils.sizes = themes_utils_sizes

    # Submodules that might be imported (flat + nested)
    _sub_names = [
        "utils", "components", "routes", "blocks", "events",
        "processing_utils", "data_classes", "flagging",
        "helpers", "networking", "queueing", "strings",
        # Nested sub-modules needed by gradio custom components
        "components.base", "components.slider", "components.button",
        "components.textbox", "components.image", "components.video",
        "components.audio", "components.file", "components.gallery",
        "components.dropdown", "components.checkbox", "components.number",
    ]
    _stub_modules = {}  # track for parent→child linking
    for sub_name in _sub_names:
        full_name = f"gradio.{sub_name}"
        sub = types.ModuleType(full_name)
        sub.__path__ = []
        sub.__file__ = _stub_file
        sub.__spec__ = importlib.machinery.ModuleSpec(full_name, None, origin=_stub_file)
        sub.__dict__.setdefault("__all__", [])
        # Provide catch-all getattr: any attribute returns a no-op stub
        leaf = sub_name.rsplit(".", 1)[-1]
        sub.__class__ = type(leaf, (types.ModuleType,), {
            "__getattr__": lambda self, n: _GrCallable
        })
        sys.modules[full_name] = sub
        _stub_modules[sub_name] = sub

    # Link parent → child attributes (so gr.components.Component works)
    for sub_name, sub_mod in _stub_modules.items():
        parts = sub_name.split(".")
        if len(parts) == 1:
            # Top-level: set as attribute of gr
            setattr(gr, parts[0], sub_mod)
        elif len(parts) == 2:
            # Nested: set as attribute of parent sub-module
            parent = _stub_modules.get(parts[0])
            if parent:
                setattr(parent, parts[1], sub_mod)

    # Stub gradio_rangeslider (custom component that depends on gradio)
    for ext_name in ["gradio_rangeslider", "gradio_modal"]:
        ext = types.ModuleType(ext_name)
        ext.__path__ = []
        ext.__file__ = _stub_file
        ext.__spec__ = importlib.machinery.ModuleSpec(ext_name, None, origin=_stub_file)
        ext.RangeSlider = _GrCallable
        ext.Modal = _GrCallable
        ext.__class__ = type(ext_name, (types.ModuleType,), {
            "__getattr__": lambda self, n: _GrCallable
        })
        sys.modules[ext_name] = ext

    return gr


def _install_gradio_stub() -> None:
    gr_stub = _build_gradio_stub()
    sys.modules["gradio"] = gr_stub
    # Also register submodule references — wgp.py imports deeply
    sys.modules["gradio.themes"] = gr_stub.themes
    sys.modules["gradio.themes.utils"] = gr_stub.themes.utils
    sys.modules["gradio.themes.utils.sizes"] = gr_stub.themes.utils.sizes
    sys.modules["gradio.themes.utils.sizes.Size"] = gr_stub.themes.utils.sizes.Size


def _import_real_gradio() -> types.ModuleType:
    return importlib.import_module("gradio")


def _gradio_for_the_engine() -> str:
    """Make `import gradio` resolve before wgp.py runs; return "real" or "stub".

    The real package when this interpreter has it: that is upstream's own
    headless path (`shared/api.py`), and from WanGP 21.01 on `wgp.py` installs
    patches into gradio *internals* at import (`routes.App.create_app`,
    `routes.BUILD_PATH_LIB`, `gr.Tabs.__init__`, ...) that a no-op stub can
    only chase one re-vendor at a time. The stub stays for interpreters
    without gradio, and `NAL_WAN2GP_GRADIO_STUB=1` forces it.
    """
    existing = sys.modules.get("gradio")
    if existing is not None:
        return "stub" if isinstance(existing, _StubModule) else "real"

    if os.environ.get("NAL_WAN2GP_GRADIO_STUB", "").strip() != "1":
        try:
            _import_real_gradio()
            return "real"
        except Exception:  # noqa: BLE001 - any failure to import means: use the stub
            logger.warning("real gradio is not importable here; using the headless stub", exc_info=True)
            for k in [k for k in sys.modules if k == "gradio" or k.startswith("gradio.")]:
                del sys.modules[k]

    _install_gradio_stub()
    return "stub"


# ---------------------------------------------------------------------------
# Engine Initialization
# ---------------------------------------------------------------------------

def init_wgp(
    wan2gp_path: str,
    gpu: str,
    profile: int,
    attention: str,
) -> types.ModuleType:
    """Import and initialize wgp.py for headless (non-Gradio) use.

    This function is idempotent -- subsequent calls return the cached module.

    Args:
        wan2gp_path: Filesystem path to the Wan2GP repository root.
        gpu: CUDA device string, e.g. ``"cuda:1"``.
        profile: MMGP memory profile integer (e.g. 4 for LowRAM_LowVRAM).
        attention: Attention backend name, e.g. ``"sdpa"``.

    Returns:
        The imported ``wgp`` module.
    """
    global _wgp_module, _original_cwd

    if _wgp_module is not None:
        return _wgp_module

    with _engine_lock:
        # Double-check after acquiring lock
        if _wgp_module is not None:
            return _wgp_module

        resolved = str(Path(wan2gp_path).resolve())
        if not Path(resolved, "wgp.py").exists():
            raise FileNotFoundError(
                f"wgp.py not found at {resolved}/wgp.py. "
                f"Check NAL_WAN2GP_WAN2GP_PATH setting."
            )

        logger.info("Initializing Wan2GP engine from %s", resolved)
        logger.info("GPU=%s  profile=%d  attention=%s", gpu, profile, attention)

        # Check the one dependency the engine kills the process over, before it
        # gets the chance. See `_assert_mmgp_matches`.
        _assert_mmgp_matches(resolved)

        # Step 1: gradio BEFORE import — the real one when this interpreter
        # has it, the stub otherwise. See `_gradio_for_the_engine`.
        gradio_kind = _gradio_for_the_engine()
        logger.info("gradio for the engine: %s", gradio_kind)

        # Step 2: Patch sys.argv for wgp.py argparse
        original_argv = sys.argv[:]
        sys.argv = [
            "wgp.py",
            "--gpu", gpu,
            "--profile", str(profile),
        ]

        # Step 3: Change to Wan2GP directory (relative path dependencies)
        _original_cwd = os.getcwd()
        os.chdir(resolved)

        # Step 4: Add Wan2GP to sys.path
        if resolved not in sys.path:
            sys.path.insert(0, resolved)

        try:
            # Step 5: Import wgp
            if "wgp" in sys.modules:
                # Force reimport if previously partially loaded
                del sys.modules["wgp"]
            wgp = importlib.import_module("wgp")

            # Inject a stub 'app' into wgp namespace so plugin_manager
            # references (e.g. wgp.py:8080) don't raise NameError.
            # Use a plain object WITHOUT plugin_manager so hasattr checks
            # return False and plugin hooks are safely skipped.
            if not hasattr(wgp, "app"):
                wgp.app = type("_AppStub", (), {})()

            _wgp_module = wgp
            logger.info("Wan2GP engine imported successfully")
        except SystemExit as exc:
            # `wgp.py` calls bare `exit()` at module level when a dependency
            # version does not match (wgp.py:174). That raises SystemExit,
            # which derives from BaseException and NOT from Exception -- so the
            # handler below never ran, `logger.exception` never fired, and the
            # only trace of a dead engine was a bare `print` on the engine's
            # stdout. From the service side it looked like the import simply
            # stopped, with nothing in the log to say why.
            #
            # `_assert_mmgp_matches` above should have caught the known cause
            # already and said something useful. Reaching here means the engine
            # exited for some OTHER reason, so say that plainly rather than
            # letting it leave silently.
            logger.error(
                "Wan2GP called exit(%s) while being imported. The engine ends the "
                "process on some dependency and argument problems instead of "
                "raising; its own message was printed to this process's stdout "
                "and is not in this log. Check the output above.",
                exc.code,
            )
            raise
        except Exception:
            logger.exception("Failed to import wgp.py")
            raise
        finally:
            # Step 6: Restore original cwd and argv
            os.chdir(_original_cwd)
            sys.argv = original_argv

        return _wgp_module


def _assert_mmgp_matches(wan2gp_path: str) -> None:
    """Fail with the two version numbers before wgp.py kills the process.

    `wgp.py` pins `mmgp` to an exact version and, on any mismatch, prints one
    line and calls bare `exit()`. Two things make that hard to diagnose from
    here: the exit is a `SystemExit`, which no `except Exception` catches, and
    the message goes to stdout rather than to the log. The service dies during
    startup with nothing recorded.

    It is a live trap rather than a theoretical one. The engine runs on its own
    vendored interpreter (`Wan2GP/env/python.exe`), which is built for the
    engine and not for the service wrapped around it, so its package versions
    drift independently of anything in our lockfiles. An engine upgrade that
    bumps the pin breaks startup on every machine that has not also upgraded
    mmgp, and the symptom is silence.

    Best-effort by design: if the pin cannot be read, or mmgp cannot be
    queried, this says nothing and lets the import proceed. A diagnostic must
    not become a new way to fail to start.
    """
    try:
        source = Path(wan2gp_path, "wgp.py").read_text(encoding="utf-8", errors="replace")
        match = re.search(r'^target_mmgp_version\s*=\s*["\']([^"\']+)["\']', source, re.M)
        if match is None:
            return
        wanted = match.group(1)
        installed = importlib.metadata.version("mmgp")
    except Exception:  # noqa: BLE001 - a failed check must never block startup
        logger.debug("could not pre-check the mmgp version", exc_info=True)
        return

    if installed == wanted:
        return

    raise RuntimeError(
        f"Wan2GP requires mmgp=={wanted} but this interpreter has {installed}. "
        f"The engine would print one line and call exit() on this, which is a "
        f"SystemExit that leaves nothing in the log. Install it into the "
        f"interpreter running the ENGINE, which is not necessarily this one: "
        f"Wan2GP/env/python.exe -m pip install mmgp=={wanted}"
    )


def ensure_wgp_path(wan2gp_path: str) -> str:
    """Add WanGP to sys.path and inject gradio stub.

    Lighter than init_wgp() — does NOT import wgp.py or set CLI args.
    Used by WanGPSession which imports shared/api.py separately.

    Returns:
        The resolved absolute path to the WanGP directory.
    """
    resolved = str(Path(wan2gp_path).resolve())

    if resolved not in sys.path:
        sys.path.insert(0, resolved)
        logger.info("Added WanGP to sys.path: %s", resolved)

    _gradio_for_the_engine()

    return resolved


def get_wgp() -> types.ModuleType:
    """Return the cached wgp module.  Raises if not yet initialized."""
    if _wgp_module is None:
        raise RuntimeError(
            "Wan2GP engine not initialized. Call init_wgp() first."
        )
    return _wgp_module


def create_state() -> dict:
    """Return a fresh Wan2GP state structure for task processing."""
    return {
        "gen": {
            "queue": [],
            "in_progress": False,
            "file_list": [],
            "file_settings_list": [],
            "audio_file_list": [],
            "audio_file_settings_list": [],
            "selected": 0,
            "audio_selected": 0,
            "prompt_no": 0,
            "prompts_max": 0,
            "repeat_no": 0,
            "total_generation": 1,
            "window_no": 0,
            "total_windows": 0,
            "progress_status": "",
            "process_status": "process:main",
        },
        "loras": [],
    }


def get_engine_lock() -> threading.Lock:
    """Return the global engine lock for GPU-exclusive access."""
    return _engine_lock
