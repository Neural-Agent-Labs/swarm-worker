"""The engine imports the real gradio when its interpreter has one.

Up to WanGP 12.53 a no-op gradio stub was enough to import `wgp.py`
headlessly. 21.01 installs a chain of gradio *internals* patches at module
level (`gradio_engine_patch` -> `gradio_queue_wakeup_patch` ->
`gradio_frontend_patch`, ...): `@wraps(routes.App.create_app)`,
`Path(routes.BUILD_PATH_LIB) / name`, assignments onto `gr.Tabs.__init__`.
Each re-vendor turned the stub into whack-a-mole, and every miss is the
engine failing to start on every worker.

Upstream's own headless entry point (`shared/api.py`, which we call through
`WanGPSession`) runs on the real gradio, and the engine's interpreter ships it
(`requirements.txt`: gradio==5.29.0). So: real gradio when importable, the
stub only where it is not. `NAL_WAN2GP_GRADIO_STUB=1` forces the stub.
"""

from __future__ import annotations

import importlib.util
import sys

import pytest

from app.engine import bootstrap


@pytest.fixture
def clean_gradio(monkeypatch):
    saved = {k: v for k, v in sys.modules.items() if k == "gradio" or k.startswith(("gradio.", "gradio_"))}
    for k in saved:
        del sys.modules[k]
    monkeypatch.delenv("NAL_WAN2GP_GRADIO_STUB", raising=False)
    yield
    for k in [k for k in sys.modules if k == "gradio" or k.startswith(("gradio.", "gradio_"))]:
        del sys.modules[k]
    sys.modules.update(saved)


def test_without_gradio_the_engine_gets_the_stub(clean_gradio, monkeypatch):
    monkeypatch.setattr(bootstrap, "_import_real_gradio", lambda: (_ for _ in ()).throw(ImportError("no gradio")))

    assert bootstrap._gradio_for_the_engine() == "stub"
    assert isinstance(sys.modules["gradio"], bootstrap._StubModule)
    assert "gradio.themes.utils.sizes" in sys.modules


def test_the_stub_can_be_forced(clean_gradio, monkeypatch):
    monkeypatch.setenv("NAL_WAN2GP_GRADIO_STUB", "1")
    called = []
    monkeypatch.setattr(bootstrap, "_import_real_gradio", lambda: called.append(1))

    assert bootstrap._gradio_for_the_engine() == "stub"
    assert called == [], "a forced stub must not even try the real import"


def test_with_gradio_the_engine_gets_the_real_one(clean_gradio, monkeypatch):
    real = object()

    def fake_import():
        sys.modules["gradio"] = real  # what a real `import gradio` leaves behind
        return real

    monkeypatch.setattr(bootstrap, "_import_real_gradio", fake_import)

    assert bootstrap._gradio_for_the_engine() == "real"
    assert sys.modules["gradio"] is real


def test_an_already_imported_gradio_is_kept(clean_gradio, monkeypatch):
    sentinel = object()
    sys.modules["gradio"] = sentinel
    monkeypatch.setattr(bootstrap, "_import_real_gradio", lambda: pytest.fail("must not re-import"))

    assert bootstrap._gradio_for_the_engine() == "real"
    assert sys.modules["gradio"] is sentinel


def test_both_entry_points_go_through_the_one_decision():
    """`init_wgp` and `ensure_wgp_path` (WanGPSession) used to each inject the
    stub on their own; two copies of the decision drift."""
    import inspect

    for fn in (bootstrap.init_wgp, bootstrap.ensure_wgp_path):
        src = inspect.getsource(fn)
        assert "_gradio_for_the_engine()" in src, fn.__name__
        assert "_build_gradio_stub()" not in src, fn.__name__


@pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="real gradio not installed here")
def test_the_real_import_is_the_real_package(clean_gradio):
    gr = bootstrap._import_real_gradio()
    assert not isinstance(gr, bootstrap._StubModule)
    assert hasattr(gr, "__version__") and isinstance(gr.__version__, str)
