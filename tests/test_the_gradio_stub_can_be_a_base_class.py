"""A gradio name reached two attributes deep must still work as a base class.

WanGP 21.01 added `shared/gradio/gradio_media_response_patch.py`, imported by
`wgp.py` at module level:

    from gradio import ranged_response
    class _RangedFileResponse(DisconnectAwareResponse, ranged_response.RangedFileResponse): ...

Under the headless stub `ranged_response` is the `_GrCallable` *class*, and a
missing class attribute resolves through `_GrMeta.__getattr__` to an
*instance*. Python asks a non-type base for `__mro_entries__`, the instance's
catch-all `__getattr__` answered with another stub instead of a tuple, and the
engine died at import with `TypeError: __mro_entries__ must return a tuple` —
every job on every worker, before the service finished starting.

Exercised against the real stub, not a copy: no torch, no engine tree needed.
"""

from __future__ import annotations

import sys

import pytest

from app.engine import bootstrap


@pytest.fixture
def gradio_stub():
    saved = {k: v for k, v in sys.modules.items() if k == "gradio" or k.startswith(("gradio.", "gradio_"))}
    gr = bootstrap._build_gradio_stub()
    sys.modules["gradio"] = gr
    try:
        yield gr
    finally:
        for k in [k for k in sys.modules if k == "gradio" or k.startswith(("gradio.", "gradio_"))]:
            del sys.modules[k]
        sys.modules.update(saved)


class _RealMixin:
    async def __call__(self, scope, receive, send):  # the shape of DisconnectAwareResponse
        return "mixin"


def test_a_name_two_attributes_deep_can_be_subclassed(gradio_stub):
    from gradio import ranged_response

    class _RangedFileResponse(_RealMixin, ranged_response.RangedFileResponse):
        chunk_size = 256 * 1024

    assert _RangedFileResponse.chunk_size == 256 * 1024
    # The real half of the class keeps working; the stub half stays inert.
    assert _RealMixin in _RangedFileResponse.__mro__
    assert _RangedFileResponse() is not None


def test_a_stub_instance_used_alone_as_a_base_still_builds_a_class(gradio_stub):
    base = gradio_stub.anything.Deeper  # an instance, not a class

    class Child(base):
        pass

    assert isinstance(Child, type)


def test_the_stub_class_itself_is_not_routed_through_mro_entries(gradio_stub):
    """A type is never asked for `__mro_entries__`; subclassing the class
    directly must keep the class as the base, not some substitute."""

    class Direct(bootstrap._GrCallable):
        pass

    assert Direct.__mro__[1] is bootstrap._GrCallable


def test_a_patch_assigned_onto_a_stub_name_does_not_rewrite_every_stub(gradio_stub):
    """WanGP 21.01 `shared/utils/plugins.py` does, at import:

        _tabs_init = gr.Tabs.__init__
        gr.Tabs.__init__ = _select_media_generator_by_former_id   # (self, *, selected=None, **kw)

    Every gradio name in the stub is the one shared `_GrCallable` class, so
    that assignment replaced the constructor of *all* of them, and the next
    `@server` decorator (`_GrCallable(fn)`) died with "takes 1 positional
    argument but 2 were given"."""

    def keyword_only_init(self, *, selected=None, **kwargs):
        pass

    gradio_stub.Tabs.__init__ = keyword_only_init

    from gradio.components.base import server

    @server
    def decorated():
        return 1

    assert gradio_stub.Button("label") is not None


def test_a_subclass_upstream_defines_still_takes_assignments(gradio_stub):
    class Mine(gradio_stub.FileExplorer):
        pass

    Mine.flag = 7
    assert Mine.flag == 7


def test_a_theme_name_the_stub_never_listed_still_resolves(gradio_stub):
    """WanGP 21.01 `shared/gradio/ui_studio.py`:
    `AZURE = gr.themes.colors.Color(name='azure', ...)` at import. `gradio.themes`
    was a plain module with a fixed list of names, so any theme attribute
    outside that list was an AttributeError at engine start."""
    color = gradio_stub.themes.colors.Color(name="azure", c50="#f1f7fc")
    assert color is not None
    assert gradio_stub.themes.Soft is not None  # the listed names still work


def test_a_stub_function_can_be_wrapped(gradio_stub):
    """WanGP 21.01 `gradio_queue_wakeup_patch.install()` does
    `@wraps(original_create_app)` on a gradio function — a stub instance here.
    `functools.wraps` copies `__name__`, and the catch-all handed it another
    stub instead of a string: `TypeError: __name__ must be set to a string
    object` at engine start."""
    import functools

    original = gradio_stub.routes.App.create_app

    @functools.wraps(original)
    def patched(*args, **kwargs):
        return original(*args, **kwargs)

    assert isinstance(patched.__name__, str)
    assert patched.__wrapped__ is original
