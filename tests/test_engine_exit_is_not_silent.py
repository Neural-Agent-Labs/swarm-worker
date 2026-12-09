"""A dying engine has to leave a reason behind.

`wgp.py` ends the process rather than raising when its `mmgp` pin does not
match: it prints one line and calls bare `exit()` (wgp.py:174). Two properties
of that combine badly.

`exit()` raises `SystemExit`, which derives from `BaseException` and **not**
from `Exception` — so `bootstrap`'s `except Exception` around the import never
caught it and `logger.exception("Failed to import wgp.py")` never ran. And the
engine's own message goes to stdout, not to the log. The result was a service
that died during startup with nothing whatsoever in its log to say why.

The trap is live rather than theoretical: the engine runs on its own vendored
interpreter (`Wan2GP/env/python.exe`), built for the engine and not for the
service around it, so its package versions drift independently of our
lockfiles. An engine upgrade that bumps the pin breaks startup everywhere that
has not also upgraded mmgp — and the symptom is silence.

So there are two guards, and they are for different things. The pre-flight
check names the known cause with both version numbers before the engine can
exit. The `SystemExit` handler catches every *other* reason the engine might
end the process, and says so instead of letting it leave quietly.
"""

from __future__ import annotations

import re

import pytest

from app.engine import bootstrap

# ------------------------------------------------------------ the pre-flight


def test_a_matching_version_is_allowed_through(tmp_path, monkeypatch):
    (tmp_path / "wgp.py").write_text('target_mmgp_version = "3.7.12"\n', encoding="utf-8")
    monkeypatch.setattr(bootstrap.importlib.metadata, "version", lambda _: "3.7.12")
    bootstrap._assert_mmgp_matches(str(tmp_path))  # must not raise


def test_a_mismatch_raises_and_names_both_versions(tmp_path, monkeypatch):
    """Both numbers, or the message is no better than the one that was lost."""
    (tmp_path / "wgp.py").write_text('target_mmgp_version = "3.7.12"\n', encoding="utf-8")
    monkeypatch.setattr(bootstrap.importlib.metadata, "version", lambda _: "3.7.6")

    with pytest.raises(RuntimeError) as caught:
        bootstrap._assert_mmgp_matches(str(tmp_path))

    message = str(caught.value)
    assert "3.7.12" in message
    assert "3.7.6" in message
    # The interpreter that needs the install is not the one running the tests,
    # and saying "pip install" without that qualification sends people to the
    # wrong environment.
    assert "Wan2GP/env/python.exe" in message


def test_an_unreadable_pin_does_not_block_startup(tmp_path, monkeypatch):
    """A diagnostic must never become a new way to fail to start."""
    (tmp_path / "wgp.py").write_text("# no pin here at all\n", encoding="utf-8")
    monkeypatch.setattr(bootstrap.importlib.metadata, "version", lambda _: "3.7.6")
    bootstrap._assert_mmgp_matches(str(tmp_path))


def test_an_absent_wgp_does_not_block_startup(tmp_path):
    bootstrap._assert_mmgp_matches(str(tmp_path / "nowhere"))


def test_an_uninstallable_mmgp_does_not_block_startup(tmp_path, monkeypatch):
    """`version()` raises `PackageNotFoundError` when mmgp is absent. That is
    the engine's problem to report, not a reason for us to refuse to try."""

    def _boom(_):
        raise bootstrap.importlib.metadata.PackageNotFoundError("mmgp")

    (tmp_path / "wgp.py").write_text('target_mmgp_version = "3.7.12"\n', encoding="utf-8")
    monkeypatch.setattr(bootstrap.importlib.metadata, "version", _boom)
    bootstrap._assert_mmgp_matches(str(tmp_path))


# --------------------------------------------------- it matches the real file


def test_the_pin_is_readable_from_the_engine_actually_vendored_here():
    """The guard is worthless if its regex does not match the real file, and
    the real file is not in git — it is a vendored tree that moves under us.
    Skipped rather than failed where the engine is not checked out."""
    from pathlib import Path

    wgp = Path(bootstrap.__file__).resolve().parents[2] / "Wan2GP" / "wgp.py"
    if not wgp.is_file():
        pytest.skip("the Wan2GP engine is not vendored in this checkout")

    source = wgp.read_text(encoding="utf-8", errors="replace")
    if "target_mmgp_version" not in source:
        # WanGP 21.01 bundles mmgp and pins nothing. The regex cannot miss a
        # pin that is not there; it could only miss one written differently,
        # which the substring check above would still have caught.
        assert (wgp.parent / "mmgp" / "__init__.py").is_file()
        return
    found = re.search(r'^target_mmgp_version\s*=\s*["\']([^"\']+)["\']', source, re.M)
    assert found is not None, "wgp.py no longer declares target_mmgp_version as expected"
    assert re.fullmatch(r"[\d.]+", found.group(1))


def test_the_engine_still_ends_the_process_on_a_mismatch():
    """The reason this guard exists. If upstream ever replaces `exit()` with a
    raise, the pre-flight becomes redundant and this test says so."""
    from pathlib import Path

    wgp = Path(bootstrap.__file__).resolve().parents[2] / "Wan2GP" / "wgp.py"
    if not wgp.is_file():
        pytest.skip("the Wan2GP engine is not vendored in this checkout")

    source = wgp.read_text(encoding="utf-8", errors="replace")
    if "target_mmgp_version" not in source:
        # WanGP 21.01: mmgp ships inside the tree (`Wan2GP/mmgp`) and the exact
        # pin with its `exit()` is gone, so there is no mismatch left to die
        # on. The pre-flight must then say nothing at all.
        assert (wgp.parent / "mmgp" / "__init__.py").is_file(), (
            "no mmgp pin and no bundled mmgp — where does the engine get it from now?"
        )
        assert bootstrap._assert_mmgp_matches(str(wgp.parent)) is None
        return

    lines = source.splitlines()
    window = "\n".join(lines[165:180])
    assert "target_mmgp_version" in window
    assert "exit()" in window, "upstream may have stopped killing the process — recheck the guard"


# ------------------------------------------------------- the SystemExit catch


def test_bootstrap_catches_systemexit_around_the_import():
    """`except Exception` does not catch `SystemExit`; this is the whole bug.
    Asserted against the source because reaching the real import needs torch,
    a GPU and a 13 GB checkout that CI does not have."""
    import inspect

    source = inspect.getsource(bootstrap.init_wgp)
    assert "except SystemExit" in source
    # And it must come first — `except Exception` ahead of it would be dead code
    # for this case and the silence would be back.
    assert source.index("except SystemExit") < source.index("except Exception")
