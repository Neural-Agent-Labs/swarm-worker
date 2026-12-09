"""What we are allowed to ship, and whether the package says so.

The worker redistributes somebody else's engine. Its licence names a
compliance path -- keep the in-tree notices, put the standard texts in a
LICENSES directory -- and asks for credit when an output made with it is sold.
For every build up to now the package did the first half by accident and the
other two not at all.

These are not tests of behaviour; they are tests of the things that go wrong
quietly and are unfixable after the fact, because a package is already on
somebody's disk by the time anyone notices.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


# -- what the repository says about itself ---------------------------------


def test_the_repository_states_a_licence():
    """Source with no LICENSE is all-rights-reserved by default, which is
    fine as a decision and terrible as an accident: readers cannot tell which
    one it was."""
    assert (ROOT / "LICENSE").exists()


def test_our_code_is_apache_and_the_notice_does_not_claim_the_engine():
    """Decided 09.12.2026: NAL's own code is Apache-2.0. The scope -- what that
    licence does NOT cover -- lives in NOTICE, which Apache 4(d) makes every
    redistributor carry along."""
    assert "Apache License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Wan2GP" in notice and "WanGP Community License" in notice


def test_the_notices_name_the_paid_access_constraint():
    """The one clause that constrains the product rather than the packaging.
    If this line ever disappears it should be because it was settled, and a
    failing test is a cheap way to force that conversation."""
    text = (ROOT / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
    assert "reseller" in text.lower()
    assert "hosted" in text.lower()


def test_model_weights_are_called_out_as_separately_licensed():
    """They are downloaded after the package ships, several restrict
    commercial use, and nothing in the download path checks."""
    text = (ROOT / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
    assert "weights" in text.lower()


# -- what the build assembles ----------------------------------------------


@pytest.fixture(scope="module")
def build_script() -> str:
    return (ROOT / "scripts" / "build-portable.ps1").read_text(
        encoding="utf-8", errors="replace"
    )


def test_the_build_copies_the_engine_licence(build_script):
    assert "WANGP-COMMUNITY-2.0.txt" in build_script


def test_a_missing_engine_licence_fails_the_build(build_script):
    """Warning and continuing would mean shipping the bundle with the licence
    removed -- the one packaging mistake that cannot be corrected later."""
    idx = build_script.index("WANGP-COMMUNITY-2.0.txt")
    window = build_script[max(0, idx - 900) : idx]
    assert "throw" in window


def test_the_package_readme_credits_the_engine(build_script):
    assert "WanGP" in build_script and "LICENSES" in build_script


# -- what the user actually sees -------------------------------------------


def test_the_panel_credits_the_engine():
    """The licence asks for credit, and a credit nobody sees is not one. The
    panel is the only surface a packaged user ever opens."""
    html = (ROOT / "worker_gui" / "static" / "index.html").read_text(encoding="utf-8")
    assert "WanGP" in html


def test_the_credit_is_reachable_not_just_present():
    html = (ROOT / "worker_gui" / "static" / "index.html").read_text(encoding="utf-8")
    assert '/licenses' in html


@pytest.mark.asyncio
async def test_the_panel_serves_the_notices():
    from worker_gui.server import app

    async with httpx.AsyncClient(
        # Loopback, because the app now refuses anything else -- a panel
        # answering a request that names another host is the DNS-rebinding
        # hole tests/test_worker_agent/test_panel_local_only.py pins shut.
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765"
    ) as c:
        r = await c.get("/licenses")
    assert r.status_code == 200
    assert "text/plain" in r.headers["content-type"]
    # In a checkout there is no LICENSES/ -- it is assembled at package time --
    # so this falls back to the repository notices rather than 404ing on the
    # machine where they are being edited.
    assert "WanGP" in r.text
