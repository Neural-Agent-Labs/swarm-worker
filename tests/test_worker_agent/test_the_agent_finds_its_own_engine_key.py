"""The agent has to be able to authenticate to its own engine.

The engine authenticates every non-health route, and the worker agent on the
same machine is just another caller: it signs a short-lived HS256 token with
this install's `jwt_sign_key`. `launcher.py start-earn` puts that key in the
environment of both children it spawns, so for a launcher-started worker the
environment was the whole story — and `engine_auth_headers` read only there.

An agent started any other way has no key in its environment: by hand while
debugging, from a service manager, or a second `python -m worker_agent` after
the launcher exited. It then sent NO `Authorization` header at all, and every
call into the engine came back:

    HTTPStatusError: Client error '401 Unauthorized' for url
    'http://localhost:8050/api/inpaint/fill'

Measured live 07.09.2026: an `inpaint` job reached the right card in under a
second and died on this. The error names the engine, so it reads as an engine
fault — and the engine was fine. The key was in a file two directories away,
which the agent knows the path of.

Controls: a reader that prefers the file over the environment, one that accepts
a truncated file, one that signs with the wrong key, and one that raises rather
than reporting "no key" each fail a test here.
"""

from __future__ import annotations

import ast
import inspect
import re

import jwt
import pytest

from runtimes import common

KEY = "a-real-per-install-key-that-is-long-enough-to-pass"
OTHER = "a-different-key-of-perfectly-adequate-length-here"


@pytest.fixture
def install(tmp_path, monkeypatch):
    """An install directory with no key anywhere until a test puts one there."""
    monkeypatch.setattr(common, "SERVICE_KEY_FILE", tmp_path / "service_key")
    monkeypatch.delenv("NAL_WAN2GP_JWT_SIGN_KEY", raising=False)
    monkeypatch.setenv("NAL_NET_USER_ID", "87")
    return tmp_path / "service_key"


def test_the_environment_is_still_the_first_answer(install, monkeypatch):
    install.write_text(OTHER, encoding="utf-8")
    monkeypatch.setenv("NAL_WAN2GP_JWT_SIGN_KEY", KEY)
    assert common.engine_sign_key() == KEY, "the launcher's own value must still win"


def test_an_agent_started_without_the_launcher_finds_the_key_on_disk(install):
    install.write_text(KEY, encoding="utf-8")
    assert common.engine_sign_key() == KEY


def test_a_blank_environment_value_falls_through_to_the_file(install, monkeypatch):
    # An empty or whitespace override is somebody clearing a variable, not
    # somebody declaring this install has no key.
    install.write_text(KEY, encoding="utf-8")
    monkeypatch.setenv("NAL_WAN2GP_JWT_SIGN_KEY", "   ")
    assert common.engine_sign_key() == KEY


def test_surrounding_whitespace_is_not_part_of_the_key(install):
    # The launcher writes it with no newline; an editor or a `echo >` will add
    # one, and a key with a trailing newline signs tokens the engine rejects.
    install.write_text(f"  {KEY}\n", encoding="utf-8")
    assert common.engine_sign_key() == KEY


def test_a_truncated_file_is_not_a_key(install):
    # `launcher.service_sign_key` would refuse this and mint a new one. A reader
    # that accepts it signs with half a secret and 401s, which is worse than
    # reporting no key: it looks like the key is wrong rather than absent.
    install.write_text("too-short", encoding="utf-8")
    assert common.engine_sign_key() == ""


def test_no_file_at_all_is_reported_rather_than_raised(install):
    assert not install.exists()
    assert common.engine_sign_key() == ""


def test_the_floor_is_the_same_number_the_writer_uses():
    """Two copies of one rule, so they are pinned against each other.

    If the launcher raised its floor and this reader did not, the reader would
    hand out a key the writer considers unusable.
    """
    import launcher

    written = inspect.getsource(launcher.service_sign_key)
    floors = {int(n) for n in re.findall(r"len\(existing\)\s*>=\s*(\d+)", written)}
    assert floors == {common._MIN_KEY_LENGTH}


def test_the_reader_looks_where_the_writer_writes():
    """The other half of that pairing: same number, same path."""
    import launcher

    assert common.SERVICE_KEY_FILE == launcher.SERVICE_KEY_FILE


# ── what the engine actually receives ────────────────────────────────────


def test_the_header_is_a_token_the_engine_can_verify(install):
    install.write_text(KEY, encoding="utf-8")
    headers = common.engine_auth_headers()
    assert set(headers) == {"Authorization"}
    scheme, _, token = headers["Authorization"].partition(" ")
    assert scheme == "Bearer"
    # Decoded the way `app/middleware/auth.py` decodes it. Asserting the header
    # merely exists would pass on a token signed with anything at all.
    payload = jwt.decode(token, KEY, algorithms=["HS256"])
    assert payload["user_id"] == "87"
    assert payload["sub"] == "87"
    assert payload["exp"] > payload["iat"]


def test_a_token_signed_with_another_key_is_not_accepted(install):
    install.write_text(KEY, encoding="utf-8")
    token = common.engine_auth_headers()["Authorization"].split(" ", 1)[1]
    with pytest.raises(jwt.InvalidSignatureError):
        jwt.decode(token, OTHER, algorithms=["HS256"])


def test_with_no_key_anywhere_the_request_goes_out_exactly_as_before(install, caplog):
    with caplog.at_level("WARNING"):
        assert common.engine_auth_headers() == {}
    # The path is in the message on purpose: the symptom is a 401 that names
    # the engine, and this is the line that says where to look instead.
    assert str(install) in caplog.text


def test_the_signing_path_has_one_reader_of_the_environment():
    """Parsed, not grepped: the docstrings name the variable several times.

    A second `os.environ.get("NAL_WAN2GP_JWT_SIGN_KEY")` anywhere in this
    module would be a second answer to "what is our key", and only one of them
    would have the disk fallback.
    """
    tree = ast.parse(inspect.getsource(common))
    reads = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and any(
            isinstance(a, ast.Constant) and a.value == "NAL_WAN2GP_JWT_SIGN_KEY"
            for a in node.args
        )
    ]
    assert len(reads) == 1
